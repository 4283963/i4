"""
HDF5数据导出模块（支持多层嵌套结构）
====================================

将模拟结果以多层嵌套HDF5格式导出：
/
├── grid/                         网格信息
├── geologic_model/               地质模型（多层结构）
│   ├── layers/                   各岩层数据（嵌套Dataset）
│   │   ├── layer_0/              第0层
│   │   │   ├── properties        岩石属性
│   │   │   └── interface         界面属性
│   │   └── layer_1/...
│   ├── faults/                   断层数据
│   └── wells/                    注水井数据
├── time_steps/                   时间步数据
│   ├── step_000000/
│   │   ├── fields/               场数据
│   │   ├── fractures/            裂缝数据
│   │   │   ├── all_segments      所有裂缝段
│   │   │   ├── by_layer/         按层分组的裂缝段
│   │   │   │   ├── layer_0
│   │   │   │   └── layer_1/...
│   │   │   └── interface_events  界面事件
│   │   └── tips/                 裂缝尖端
│   └── step_000001/...
├── virtual_datasets/             虚拟数据集（可选）
└── summary/                      模拟摘要
"""

import h5py
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass, field

from .geology import GeologicModel, GeologicLayer, Fault, InjectionWell


@dataclass
class TimeStepData:
    """
    单个时间步的数据结构（扩展版）
    """
    time_step: int
    time: float
    pressure: np.ndarray
    sigma_xx: np.ndarray
    sigma_yy: np.ndarray
    sigma_xy: np.ndarray
    displacement: np.ndarray
    fracture_coords: np.ndarray
    fracture_segments: np.ndarray
    fracture_mask: np.ndarray
    interface_events: Optional[np.ndarray] = None
    fracture_tips: Optional[np.ndarray] = None
    segments_by_layer: Optional[Dict[int, np.ndarray]] = None


class HDF5Writer:
    """
    HDF5格式结果写入器（支持多层嵌套结构）

    Parameters
    ----------
    filename : str
        输出文件名
    nx, ny : int
        网格尺寸
    dx, dy : float
        网格间距
    compression : str
        压缩方式
    geologic_model : GeologicModel, optional
        多层地质模型，若提供则写入地质结构
    """

    def __init__(self, filename: str, nx: int, ny: int,
                 dx: float, dy: float,
                 compression: str = "gzip",
                 geologic_model: Optional[GeologicModel] = None):
        self.filename = Path(filename)
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.compression = compression
        self.geologic_model = geologic_model

        self.file: Optional[h5py.File] = None
        self.time_steps_group: Optional[h5py.Group] = None
        self._step_count = 0
        self._layer_ids: List[int] = []

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def open(self):
        self.file = h5py.File(self.filename, "w")
        self._create_file_structure()

    def flush(self):
        if self.file is not None:
            try:
                self.file.flush()
            except Exception as e:
                print(f"Warning: Flush failed: {e}")

    def close(self):
        if self.file is not None:
            try:
                self.flush()
            except Exception:
                pass
            self.file.close()
            self.file = None

    def _create_file_structure(self):
        self.file.attrs["version"] = "2.0"
        self.file.attrs["description"] = "Shale gas hydraulic fracture simulation with multilayer geology"
        self.file.attrs["has_multilayer_model"] = self.geologic_model is not None

        grid_group = self.file.create_group("grid")
        grid_group.attrs["nx"] = self.nx
        grid_group.attrs["ny"] = self.ny
        grid_group.attrs["dx"] = self.dx
        grid_group.attrs["dy"] = self.dy

        x = np.arange(self.nx) * self.dx
        y = np.arange(self.ny) * self.dy
        grid_group.create_dataset("x_coordinates", data=x)
        grid_group.create_dataset("y_coordinates", data=y)

        if self.geologic_model is not None:
            self._write_geologic_model()

        self.time_steps_group = self.file.create_group("time_steps")
        self.time_steps_group.attrs["num_time_steps"] = 0

        self.file.create_group("summary")

    def _write_geologic_model(self):
        """写入多层地质模型结构"""
        geo_group = self.file.create_group("geologic_model")
        geo_group.attrs["num_layers"] = len(self.geologic_model.layers)
        geo_group.attrs["num_faults"] = len(self.geologic_model.faults)
        geo_group.attrs["num_wells"] = len(self.geologic_model.wells)
        geo_group.attrs["x_min"] = self.geologic_model.x_min
        geo_group.attrs["x_max"] = self.geologic_model.x_max
        geo_group.attrs["y_min"] = self.geologic_model.y_min
        geo_group.attrs["y_max"] = self.geologic_model.y_max

        layers_group = geo_group.create_group("layers")
        for layer in self.geologic_model.layers:
            self._write_layer(layers_group, layer)
            self._layer_ids.append(layer.layer_id)

        faults_group = geo_group.create_group("faults")
        for fault in self.geologic_model.faults:
            self._write_fault(faults_group, fault)

        wells_group = geo_group.create_group("wells")
        for well in self.geologic_model.wells:
            self._write_well(wells_group, well)

        boundaries = np.array(self.geologic_model.get_layer_boundaries())
        geo_group.create_dataset("layer_boundaries", data=boundaries)

    def _write_layer(self, parent_group: h5py.Group, layer: GeologicLayer):
        """写入单个岩层（嵌套Dataset结构）"""
        layer_group = parent_group.create_group(f"layer_{layer.layer_id}")
        layer_group.attrs["layer_id"] = layer.layer_id
        layer_group.attrs["name"] = layer.name
        layer_group.attrs["type"] = layer.layer_type
        layer_group.attrs["y_min"] = layer.y_min
        layer_group.attrs["y_max"] = layer.y_max
        layer_group.attrs["thickness"] = layer.thickness()

        props_group = layer_group.create_group("properties")
        props_group.attrs["young_modulus"] = layer.rock.young_modulus
        props_group.attrs["poisson_ratio"] = layer.rock.poisson_ratio
        props_group.attrs["density"] = layer.rock.density
        props_group.attrs["tensile_strength"] = layer.rock.tensile_strength
        props_group.attrs["fracture_toughness"] = layer.rock.fracture_toughness
        props_group.attrs["permeability"] = layer.rock.permeability
        props_group.attrs["porosity"] = layer.rock.porosity
        props_group.attrs["fluid_viscosity"] = layer.rock.fluid_viscosity

        interface_group = layer_group.create_group("interface")
        interface_group.attrs["penetration_resistance"] = layer.interface.penetration_resistance
        interface_group.attrs["reflection_coefficient"] = layer.interface.reflection_coefficient
        interface_group.attrs["shear_strength"] = layer.interface.shear_strength

    def _write_fault(self, parent_group: h5py.Group, fault: Fault):
        """写入单个断层"""
        fault_group = parent_group.create_group(f"fault_{fault.fault_id}")
        fault_group.attrs["fault_id"] = fault.fault_id
        fault_group.attrs["name"] = fault.name
        fault_group.attrs["type"] = fault.fault_type
        fault_group.attrs["x1"] = fault.x1
        fault_group.attrs["y1"] = fault.y1
        fault_group.attrs["x2"] = fault.x2
        fault_group.attrs["y2"] = fault.y2
        fault_group.attrs["strike"] = fault.strike
        fault_group.attrs["dip"] = fault.dip
        fault_group.attrs["friction_coefficient"] = fault.friction_coefficient
        fault_group.attrs["cohesion"] = fault.cohesion
        fault_group.attrs["permeability_multiplier"] = fault.permeability_multiplier
        fault_group.attrs["is_permeable"] = int(fault.is_permeable)

        xs, ys = fault.get_line_coordinates(200)
        coords = np.column_stack([xs, ys])
        fault_group.create_dataset("line_coordinates", data=coords)

    def _write_well(self, parent_group: h5py.Group, well: InjectionWell):
        """写入单个注水井"""
        well_group = parent_group.create_group(f"well_{well.well_id}")
        well_group.attrs["well_id"] = well.well_id
        well_group.attrs["name"] = well.name
        well_group.attrs["x"] = well.x
        well_group.attrs["y"] = well.y
        well_group.attrs["target_layer_id"] = well.target_layer_id
        well_group.attrs["rate"] = well.rate

    def write_material_properties(self, properties: Dict):
        if self.file is None:
            raise RuntimeError("HDF5 file is not open")

        mat_group = self.file.create_group("material_properties")
        for key, value in properties.items():
            if isinstance(value, (int, float, str, np.integer, np.floating)):
                mat_group.attrs[key] = value

    def write_simulation_config(self, config: Dict):
        if self.file is None:
            raise RuntimeError("HDF5 file is not open")

        cfg_group = self.file.create_group("simulation_config")
        for key, value in config.items():
            if isinstance(value, (int, float, str, np.integer, np.floating)):
                cfg_group.attrs[key] = value

    def write_time_step(self, data: TimeStepData):
        """
        写入一个时间步的数据（多层嵌套结构）

        结构：
        step_XXXXXX/
        ├── fields/
        │   ├── pressure
        │   ├── sigma_xx, sigma_yy, sigma_xy
        │   └── displacement
        ├── fractures/
        │   ├── all_segments
        │   ├── coordinates
        │   ├── mask
        │   ├── by_layer/
        │   │   ├── layer_0
        │   │   └── layer_1/...
        │   └── interface_events
        └── tips/
            └── tip_data
        """
        if self.file is None or self.time_steps_group is None:
            raise RuntimeError("HDF5 file is not open")

        step_name = f"step_{data.time_step:06d}"
        step_group = self.time_steps_group.create_group(step_name)

        step_group.attrs["time_step"] = data.time_step
        step_group.attrs["simulation_time"] = data.time

        kwargs = {"compression": self.compression}

        fields_group = step_group.create_group("fields")
        fields_group.create_dataset("pressure", data=data.pressure, **kwargs)
        fields_group.create_dataset("sigma_xx", data=data.sigma_xx, **kwargs)
        fields_group.create_dataset("sigma_yy", data=data.sigma_yy, **kwargs)
        fields_group.create_dataset("sigma_xy", data=data.sigma_xy, **kwargs)

        if data.displacement is not None:
            fields_group.create_dataset("displacement", data=data.displacement, **kwargs)

        fractures_group = step_group.create_group("fractures")
        fractures_group.create_dataset("all_segments", data=data.fracture_segments, **kwargs)
        fractures_group.create_dataset("coordinates", data=data.fracture_coords, **kwargs)
        fractures_group.create_dataset("mask", data=data.fracture_mask.astype(np.uint8), **kwargs)

        if data.interface_events is not None and len(data.interface_events) > 0:
            fractures_group.create_dataset("interface_events", data=data.interface_events, **kwargs)

        if data.segments_by_layer is not None:
            by_layer_group = fractures_group.create_group("by_layer")
            for layer_id, segments in data.segments_by_layer.items():
                layer_name = f"layer_{layer_id}"
                by_layer_group.create_dataset(layer_name, data=segments, **kwargs)

        if data.fracture_tips is not None and len(data.fracture_tips) > 0:
            tips_group = step_group.create_group("tips")
            tips_group.create_dataset("tip_data", data=data.fracture_tips, **kwargs)

        self._step_count += 1
        self.time_steps_group.attrs["num_time_steps"] = self._step_count

    def write_summary(self, summary_data: Dict):
        """
        写入模拟摘要数据

        Parameters
        ----------
        summary_data : Dict
            摘要数据，如总裂缝长度、总运行时间等
        """
        if self.file is None:
            raise RuntimeError("HDF5 file is not open")

        summary_group = self.file["summary"]
        for key, value in summary_data.items():
            if isinstance(value, (int, float, str, np.integer, np.floating)):
                summary_group.attrs[key] = value
            elif isinstance(value, np.ndarray):
                summary_group.create_dataset(key, data=value)

    def create_virtual_dataset(self, field_names: List[str]):
        if self.file is None or self.time_steps_group is None:
            raise RuntimeError("HDF5 file is not open")

        try:
            import h5py
            if not hasattr(h5py, 'VirtualLayout'):
                print("Warning: Virtual datasets not supported in this h5py version")
                return

            vds_group = self.file.create_group("virtual_datasets")

            for field_name in field_names:
                try:
                    step_names = sorted(self.time_steps_group.keys(),
                                        key=lambda x: int(x.split('_')[1]))
                    if not step_names:
                        continue

                    sample_path = f"time_steps/{step_names[0]}/fields/{field_name}"
                    if sample_path not in self.file:
                        continue

                    sample_dset = self.file[sample_path]
                    dtype = sample_dset.dtype
                    shape = sample_dset.shape

                    total_shape = (len(step_names),) + shape
                    layout = h5py.VirtualLayout(shape=total_shape, dtype=dtype)

                    for i, step_name in enumerate(step_names):
                        dset_path = f"time_steps/{step_name}/fields/{field_name}"
                        if dset_path in self.file:
                            vsource = h5py.VirtualSource(self.file[dset_path])
                            layout[i] = vsource

                    vds_group.create_virtual_dataset(field_name, layout)
                except Exception as e:
                    print(f"Warning: Could not create virtual dataset for {field_name}: {e}")
                    continue
        except Exception as e:
            print(f"Warning: Virtual dataset creation skipped: {e}")


def read_time_step(filename: str, time_step: int) -> TimeStepData:
    with h5py.File(filename, "r") as f:
        step_name = f"step_{time_step:06d}"
        step_group = f["time_steps"][step_name]

        fields = step_group["fields"]
        fractures = step_group["fractures"]

        seg_by_layer = None
        if "by_layer" in fractures:
            seg_by_layer = {}
            for layer_name in fractures["by_layer"].keys():
                lid = int(layer_name.split("_")[1])
                seg_by_layer[lid] = fractures["by_layer"][layer_name][:]

        events = None
        if "interface_events" in fractures:
            events = fractures["interface_events"][:]

        tips = None
        if "tips" in step_group:
            tips = step_group["tips"]["tip_data"][:]

        return TimeStepData(
            time_step=step_group.attrs["time_step"],
            time=step_group.attrs["simulation_time"],
            pressure=fields["pressure"][:],
            sigma_xx=fields["sigma_xx"][:],
            sigma_yy=fields["sigma_yy"][:],
            sigma_xy=fields["sigma_xy"][:],
            displacement=fields["displacement"][:] if "displacement" in fields else None,
            fracture_coords=fractures["coordinates"][:],
            fracture_segments=fractures["all_segments"][:],
            fracture_mask=fractures["mask"][:].astype(bool),
            interface_events=events,
            fracture_tips=tips,
            segments_by_layer=seg_by_layer
        )


def get_time_steps(filename: str) -> List[int]:
    with h5py.File(filename, "r") as f:
        if "time_steps" not in f:
            return []
        steps = list(f["time_steps"].keys())
        return sorted([int(s.split("_")[1]) for s in steps])


def read_geologic_model(filename: str) -> Optional[Dict]:
    """
    从HDF5文件读取地质模型信息

    Returns
    -------
    Optional[Dict]
        地质模型信息字典，若不存在则返回None
    """
    with h5py.File(filename, "r") as f:
        if "geologic_model" not in f:
            return None

        geo_group = f["geologic_model"]
        result = {
            "num_layers": geo_group.attrs["num_layers"],
            "num_faults": geo_group.attrs["num_faults"],
            "num_wells": geo_group.attrs["num_wells"],
            "layers": {},
            "faults": {},
            "wells": {}
        }

        if "layers" in geo_group:
            for layer_name in geo_group["layers"].keys():
                lid = int(layer_name.split("_")[1])
                layer_grp = geo_group["layers"][layer_name]
                props = layer_grp["properties"]
                iface = layer_grp["interface"]

                result["layers"][lid] = {
                    "name": layer_grp.attrs["name"],
                    "type": layer_grp.attrs["type"],
                    "y_min": layer_grp.attrs["y_min"],
                    "y_max": layer_grp.attrs["y_max"],
                    "properties": {k: props.attrs[k] for k in props.attrs.keys()},
                    "interface": {k: iface.attrs[k] for k in iface.attrs.keys()}
                }

        if "faults" in geo_group:
            for fault_name in geo_group["faults"].keys():
                fid = int(fault_name.split("_")[1])
                fault_grp = geo_group["faults"][fault_name]
                result["faults"][fid] = {
                    "name": fault_grp.attrs["name"],
                    "type": fault_grp.attrs["type"],
                    "line": fault_grp["line_coordinates"][:] if "line_coordinates" in fault_grp else None
                }

        if "wells" in geo_group:
            for well_name in geo_group["wells"].keys():
                wid = int(well_name.split("_")[1])
                well_grp = geo_group["wells"][well_name]
                result["wells"][wid] = {
                    "name": well_grp.attrs["name"],
                    "x": well_grp.attrs["x"],
                    "y": well_grp.attrs["y"],
                    "target_layer_id": well_grp.attrs["target_layer_id"],
                    "rate": well_grp.attrs["rate"]
                }

        return result


def inspect_hdf5_structure(filename: str, print_depth: int = 3) -> None:
    """
    打印HDF5文件结构（用于调试）

    Parameters
    ----------
    filename : str
        HDF5文件名
    print_depth : int
        打印深度
    """
    def print_attrs(name, obj, depth=0):
        if depth > print_depth:
            return
        indent = "  " * depth
        if isinstance(obj, h5py.Group):
            print(f"{indent}{name}/")
            for key, val in obj.attrs.items():
                print(f"{indent}  @{key} = {val}")
        elif isinstance(obj, h5py.Dataset):
            print(f"{indent}{name}: shape={obj.shape}, dtype={obj.dtype}")
            for key, val in obj.attrs.items():
                print(f"{indent}  @{key} = {val}")

    with h5py.File(filename, "r") as f:
        print(f"File: {filename}")
        for key, val in f.attrs.items():
            print(f"  @{key} = {val}")
        f.visititems(print_attrs)
