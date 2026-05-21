"""
主模拟器模块（支持多层地质模型）
==================================

核心功能：
1. 支持多层非均质地质模型
2. 岩层界面穿透/转向物理判定
3. 多层嵌套HDF5数据输出
4. 每 N 步自动 Flush + 内存监控
"""

import gc
import numpy as np
from typing import Optional, Dict, Tuple
from pathlib import Path

from .materials import RockProperties
from .solver import FDDiffusionSolver, StressSolver, CoupledSolver, MAX_MEMORY_BYTES
from .fracture_tracker import FractureTracker, FractureTip
from .io_handler import HDF5Writer, TimeStepData
from .geology import GeologicModel


class FractureSimulator:
    """
    水力压裂裂缝扩展模拟器主类（支持多层地质模型）

    Parameters
    ----------
    nx, ny : int
        网格数
    dx, dy : float
        网格间距
    rock : RockProperties
        均质模型的岩石属性（地质模型存在时作为默认值）
    output_file : str
        HDF5输出文件名
    geologic_model : GeologicModel, optional
        多层地质模型，若提供则启用非均质模拟
    flush_interval : int
        HDF5自动Flush间隔，默认50
    enable_memory_monitor : bool
        是否启用内存监控
    """

    def __init__(self, nx: int, ny: int, dx: float, dy: float,
                 rock: Optional[RockProperties] = None,
                 output_file: str = "fracture_results.h5",
                 geologic_model: Optional[GeologicModel] = None,
                 flush_interval: int = 50,
                 enable_memory_monitor: bool = True):
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.rock = rock
        self.geologic_model = geologic_model
        self.output_file = output_file
        self.flush_interval = flush_interval
        self.enable_memory_monitor = enable_memory_monitor

        if self.geologic_model is not None and self.rock is None:
            self.rock = self.geologic_model.get_rock_properties(
                (self.ny * self.dy) / 2.0
            )
        elif self.rock is None:
            self.rock = RockProperties(young_modulus=30e9, poisson_ratio=0.25)

        self.x_grid, self.y_grid = np.meshgrid(
            np.arange(nx) * dx,
            np.arange(ny) * dy
        )

        self.diffusion_solver = FDDiffusionSolver(nx, ny, dx, dy, self.rock)
        self.stress_solver = StressSolver(nx, ny, dx, dy, self.rock)
        self.coupled_solver = CoupledSolver(self.diffusion_solver, self.stress_solver)
        self.fracture_tracker = FractureTracker(
            nx, ny, dx, dy,
            fracture_toughness=self.rock.fracture_toughness,
            tensile_strength=self.rock.tensile_strength,
            geologic_model=self.geologic_model
        )

        self.pressure = None
        self.displacement = None
        self.sigma_xx = None
        self.sigma_yy = None
        self.sigma_xy = None

        self.time = 0.0
        self.time_step = 0
        self.dt = 0.1
        self.min_dt = 0.01
        self.max_dt = 5.0

        self.writer: Optional[HDF5Writer] = None
        self._is_initialized = False

        self._steps_since_flush = 0
        self._peak_memory_bytes = 0

    def initialize(self, initial_pressure: float = 1.0e5,
                   injection_well: Optional[Tuple[int, int]] = None,
                   initial_fracture: Optional[Dict] = None):
        """
        初始化模拟

        Parameters
        ----------
        initial_pressure : float
            初始孔隙压力
        injection_well : Tuple[int, int], optional
            注水井网格坐标，若地质模型存在则从模型读取
        initial_fracture : Dict, optional
            初始裂缝配置
        """
        self.pressure = np.full((self.ny, self.nx), initial_pressure)
        self.displacement = np.zeros((self.ny, self.nx, 2))

        if self.geologic_model is not None and self.geologic_model.wells:
            well = self.geologic_model.wells[0]
            j = int(well.x / self.dx)
            i = int(well.y / self.dy)
            i = np.clip(i, 0, self.ny - 1)
            j = np.clip(j, 0, self.nx - 1)
            self.injection_well = (i, j)
            self.injection_rate = well.rate
        elif injection_well is None:
            self.injection_well = (self.ny // 2, self.nx // 2)
        else:
            self.injection_well = injection_well

        if initial_fracture is None:
            i, j = self.injection_well
            initial_fracture = {
                "x_start": j * self.dx,
                "y_start": i * self.dy,
                "direction": 0.0,
                "length": 2.0 * self.dx
            }

        self.fracture_tracker.initialize_fracture(
            x_start=initial_fracture["x_start"],
            y_start=initial_fracture["y_start"],
            direction=initial_fracture["direction"],
            initial_length=initial_fracture["length"]
        )

        self._update_stress_field()

        self.writer = HDF5Writer(
            self.output_file, self.nx, self.ny, self.dx, self.dy,
            geologic_model=self.geologic_model
        )
        self.writer.open()

        self.writer.write_material_properties({
            "young_modulus": self.rock.young_modulus,
            "poisson_ratio": self.rock.poisson_ratio,
            "density": self.rock.density,
            "tensile_strength": self.rock.tensile_strength,
            "fracture_toughness": self.rock.fracture_toughness,
            "permeability": self.rock.permeability,
            "porosity": self.rock.porosity,
            "fluid_viscosity": self.rock.fluid_viscosity
        })

        self.writer.write_simulation_config({
            "nx": self.nx,
            "ny": self.ny,
            "dx": self.dx,
            "dy": self.dy,
            "initial_pressure": initial_pressure,
            "injection_well_i": self.injection_well[0],
            "injection_well_j": self.injection_well[1],
            "flush_interval": self.flush_interval,
            "memory_limit_gb": MAX_MEMORY_BYTES / (1024 ** 3),
            "has_geologic_model": self.geologic_model is not None
        })

        self._is_initialized = True
        self._steps_since_flush = 0

    def set_injection_rate(self, rate: float):
        self.injection_rate = rate

    def _build_source_term(self) -> np.ndarray:
        source = np.zeros((self.ny, self.nx))
        if hasattr(self, 'injection_rate') and hasattr(self, 'injection_well'):
            i, j = self.injection_well
            well_volume = self.dx * self.dy * 10.0
            source[i, j] = self.injection_rate / well_volume
        return source

    def _update_stress_field(self):
        if self.sigma_xx is not None:
            del self.sigma_xx, self.sigma_yy, self.sigma_xy
            gc.collect()

        self.sigma_xx, self.sigma_yy, self.sigma_xy = self.stress_solver.compute_stress(
            self.displacement, self.pressure
        )

    def _adapt_time_step(self):
        max_p = np.max(self.pressure)
        if max_p > 5.0e7:
            self.dt = max(self.min_dt, self.dt * 0.5)
        elif max_p < 1.0e7:
            self.dt = min(self.max_dt, self.dt * 1.1)

    def _check_memory(self) -> float:
        if not self.enable_memory_monitor:
            return 0.0

        try:
            import psutil
            import os
            process = psutil.Process(os.getpid())
            mem_mb = process.memory_info().rss / (1024 * 1024)
            self._peak_memory_bytes = max(self._peak_memory_bytes,
                                          process.memory_info().rss)
            return mem_mb
        except ImportError:
            return self._estimate_memory_mb()

    def _estimate_memory_mb(self) -> float:
        n = self.nx * self.ny
        dense_fields = 6
        sparse_overhead_factor = 0.1
        total_bytes = dense_fields * n * 8 * (1 + sparse_overhead_factor)
        return total_bytes / (1024 * 1024)

    def _force_gc(self):
        gc.collect()
        if self.enable_memory_monitor:
            gc.collect()

    def flush_hdf5(self):
        if self.writer is not None:
            self.writer.flush()
            self._steps_since_flush = 0

    def step(self, dt: Optional[float] = None) -> bool:
        if not self._is_initialized:
            raise RuntimeError("Simulator not initialized. Call initialize() first.")

        if dt is not None:
            self.dt = dt

        source_term = self._build_source_term()

        self.pressure, self.displacement = self.coupled_solver.solve(
            self.pressure, self.displacement,
            self.dt, source_term,
            self.fracture_tracker.fracture_mask
        )

        self._update_stress_field()

        propagated = self.fracture_tracker.propagate_fracture(
            self.sigma_xx, self.sigma_yy, self.sigma_xy,
            self.pressure, self.dt, self.time_step
        )

        self.time += self.dt
        self.time_step += 1
        self._steps_since_flush += 1

        self._adapt_time_step()

        if self._steps_since_flush >= self.flush_interval:
            self.flush_hdf5()
            self._force_gc()

        self._check_memory()

        del source_term
        gc.collect()

        return propagated

    def save_current_state(self):
        """保存当前状态（包含多层嵌套数据）"""
        if self.writer is None:
            raise RuntimeError("HDF5 writer not initialized")

        fracture_coords = self.fracture_tracker.get_fracture_coordinates()
        coords_array = np.column_stack(fracture_coords) if len(fracture_coords[0]) > 0 else np.zeros((0, 2))

        segments_by_layer = None
        if self.geologic_model is not None:
            segments_dict = self.fracture_tracker.get_segments_by_layer()
            segments_by_layer = {}
            for lid, segs in segments_dict.items():
                seg_array = np.array([[
                    s.x1, s.y1, s.x2, s.y2, s.width, s.length, s.time_step,
                    s.layer_id, 1 if s.crossing_interface else 0,
                    0 if s.interface_result == "" else
                    1 if s.interface_result == "penetrate" else
                    2 if s.interface_result == "deflect" else 3
                ] for s in segs])
                segments_by_layer[lid] = seg_array

        interface_events = self.fracture_tracker.get_interface_events_data()

        tip_data = None
        if self.fracture_tracker.fracture_tips:
            tip_data = np.array([[
                tip.x, tip.y, tip.direction, tip.velocity,
                tip.layer_id, 1 if tip.is_active else 0
            ] for tip in self.fracture_tracker.fracture_tips])

        data = TimeStepData(
            time_step=self.time_step,
            time=self.time,
            pressure=self.pressure,
            sigma_xx=self.sigma_xx,
            sigma_yy=self.sigma_yy,
            sigma_xy=self.sigma_xy,
            displacement=self.displacement,
            fracture_coords=coords_array,
            fracture_segments=self.fracture_tracker.get_segment_data(),
            fracture_mask=self.fracture_tracker.fracture_mask,
            interface_events=interface_events,
            fracture_tips=tip_data,
            segments_by_layer=segments_by_layer
        )

        self.writer.write_time_step(data)
        self._steps_since_flush += 1

        if self._steps_since_flush >= self.flush_interval:
            self.flush_hdf5()

    def run(self, n_steps: int, save_interval: int = 1,
            progress_callback=None):
        for step in range(n_steps):
            propagated = self.step()

            if step % save_interval == 0:
                self.save_current_state()

            if progress_callback is not None:
                mem_mb = self._check_memory() if self.enable_memory_monitor else 0.0
                fracture_length = self.fracture_tracker.get_total_fracture_length()
                num_tips = sum(1 for t in self.fracture_tracker.fracture_tips if t.is_active)
                progress_callback(step + 1, n_steps, fracture_length, mem_mb, num_tips)

    def get_memory_stats(self) -> Dict:
        return {
            "current_mb": self._check_memory(),
            "peak_mb": self._peak_memory_bytes / (1024 * 1024),
            "limit_gb": MAX_MEMORY_BYTES / (1024 ** 3),
            "steps_since_flush": self._steps_since_flush
        }

    def finalize(self):
        if self.writer is not None:
            total_length = self.fracture_tracker.get_total_fracture_length()
            num_segments = len(self.fracture_tracker.fracture_segments)
            num_events = len(self.fracture_tracker.interface_events)

            layer_stats = {}
            if self.geologic_model is not None:
                segs_by_layer = self.fracture_tracker.get_segments_by_layer()
                for lid, segs in segs_by_layer.items():
                    layer_stats[f"layer_{lid}_length"] = sum(s.length for s in segs)
                    layer_stats[f"layer_{lid}_segments"] = len(segs)

            summary = {
                "total_simulation_time": self.time,
                "total_time_steps": self.time_step,
                "total_fracture_length": total_length,
                "num_fracture_segments": num_segments,
                "num_interface_events": num_events,
                "peak_memory_mb": self._peak_memory_bytes / (1024 * 1024),
            }
            summary.update(layer_stats)

            try:
                self.writer.write_summary(summary)
            except Exception as e:
                print(f"Warning: Could not write summary: {e}")

            try:
                self.writer.create_virtual_dataset([
                    "pressure", "sigma_xx", "sigma_yy", "sigma_xy"
                ])
            except Exception as e:
                print(f"Warning: Could not create virtual datasets: {e}")

            try:
                self.writer.flush()
            except Exception:
                pass

            self.writer.close()
            self.writer = None

        self._force_gc()

    def clear_all_memory(self):
        if hasattr(self, 'diffusion_solver'):
            self.diffusion_solver.clear_memory()
        if hasattr(self, 'stress_solver'):
            self.stress_solver.clear_memory()
        if hasattr(self, 'coupled_solver'):
            self.coupled_solver.clear_memory()

        for attr in ['pressure', 'displacement', 'sigma_xx', 'sigma_yy', 'sigma_xy']:
            if getattr(self, attr) is not None:
                setattr(self, attr, None)

        gc.collect()

    def __del__(self):
        try:
            if hasattr(self, 'writer') and self.writer is not None:
                self.finalize()
        except Exception:
            pass
