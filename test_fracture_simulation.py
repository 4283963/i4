"""
单元测试模块
============

测试各个子模块的功能正确性
"""

import unittest
import numpy as np
import tempfile
import os
from pathlib import Path

from fracture_simulation import (
    RockProperties,
    GeologicModel,
    FDDiffusionSolver,
    StressSolver,
    FractureTracker,
    HDF5Writer,
    FractureSimulator
)
from fracture_simulation.io_handler import TimeStepData, read_time_step, get_time_steps
from fracture_simulation.geology import GeologicLayer, InterfaceProperties


class TestRockProperties(unittest.TestCase):
    """测试岩石材料属性计算"""

    def setUp(self):
        self.rock = RockProperties(
            young_modulus=30.0e9,
            poisson_ratio=0.25
        )

    def test_shear_modulus(self):
        G = self.rock.shear_modulus
        expected = 30.0e9 / (2 * (1 + 0.25))
        self.assertAlmostEqual(G, expected, places=2)

    def test_bulk_modulus(self):
        K = self.rock.bulk_modulus
        expected = 30.0e9 / (3 * (1 - 2 * 0.25))
        self.assertAlmostEqual(K, expected, places=2)

    def test_lame_lambda(self):
        lam = self.rock.lame_lambda
        expected = (30.0e9 * 0.25) / ((1 + 0.25) * (1 - 2 * 0.25))
        self.assertAlmostEqual(lam, expected, places=2)

    def test_poissons_ratio_stress_dependent(self):
        stress = np.array([0.0, 1.0e7, 1.0e8])
        nu_eff = self.rock.compute_poissons_ratio(stress)
        self.assertTrue(np.all(nu_eff >= 0.05))
        self.assertTrue(np.all(nu_eff <= 0.45))
        self.assertTrue(nu_eff[1] >= nu_eff[0])


class TestFDDiffusionSolver(unittest.TestCase):
    """测试有限差分扩散求解器"""

    def setUp(self):
        self.rock = RockProperties(young_modulus=30e9, poisson_ratio=0.25)
        self.nx, self.ny = 20, 20
        self.dx, self.dy = 1.0, 1.0
        self.solver = FDDiffusionSolver(self.nx, self.ny, self.dx, self.dy, self.rock)

    def test_laplacian_matrix_shape(self):
        self.assertEqual(self.solver.ops.Laplacian.shape, (self.nx * self.ny, self.nx * self.ny))

    def test_permeability_field(self):
        pressure = np.ones((self.ny, self.nx)) * 1e6
        fracture_mask = np.zeros((self.ny, self.nx), dtype=bool)
        fracture_mask[5:15, 5:15] = True

        k_field = self.solver.compute_permeability_field(pressure, fracture_mask)
        self.assertEqual(k_field.shape, (self.ny, self.nx))
        min_k_fracture = np.min(k_field[fracture_mask])
        max_k_matrix = np.max(k_field[~fracture_mask])
        self.assertGreater(min_k_fracture, max_k_matrix)

    def test_diffusion_step(self):
        pressure = np.ones((self.ny, self.nx)) * 1e5
        pressure[self.ny // 2, self.nx // 2] = 1e7

        dt = 0.1
        vol_strain_rate = np.zeros((self.ny, self.nx))
        source_term = np.zeros((self.ny, self.nx))
        fracture_mask = np.zeros((self.ny, self.nx), dtype=bool)

        p_new = self.solver.step(pressure, dt, vol_strain_rate, source_term, fracture_mask)

        self.assertEqual(p_new.shape, pressure.shape)
        self.assertTrue(np.all(p_new >= 0))
        max_idx = np.unravel_index(np.argmax(p_new), p_new.shape)
        self.assertEqual(max_idx, (self.ny // 2, self.nx // 2))


class TestStressSolver(unittest.TestCase):
    """测试应力求解器"""

    def setUp(self):
        self.rock = RockProperties(young_modulus=30e9, poisson_ratio=0.25)
        self.nx, self.ny = 20, 20
        self.dx, self.dy = 1.0, 1.0
        self.solver = StressSolver(self.nx, self.ny, self.dx, self.dy, self.rock)

    def test_stress_computation(self):
        displacement = np.zeros((self.ny, self.nx, 2))
        x = np.arange(self.nx) * self.dx
        y = np.arange(self.ny) * self.dy
        X, Y = np.meshgrid(x, y)

        displacement[..., 0] = 1e-6 * X
        displacement[..., 1] = 1e-6 * Y

        pressure = np.ones((self.ny, self.nx)) * 1e5

        sigma_xx, sigma_yy, sigma_xy = self.solver.compute_stress(displacement, pressure)

        self.assertEqual(sigma_xx.shape, (self.ny, self.nx))
        self.assertEqual(sigma_yy.shape, (self.ny, self.nx))
        self.assertEqual(sigma_xy.shape, (self.ny, self.nx))

    def test_effective_stress(self):
        sigma_xx = np.ones((10, 10)) * 10e6
        sigma_yy = np.ones((10, 10)) * 5e6
        sigma_xy = np.ones((10, 10)) * 3e6

        sigma1, tau_max = self.solver.compute_effective_stress(sigma_xx, sigma_yy, sigma_xy)

        self.assertEqual(sigma1.shape, (10, 10))
        self.assertEqual(tau_max.shape, (10, 10))
        self.assertTrue(np.all(sigma1 >= sigma_yy))


class TestFractureTracker(unittest.TestCase):
    """测试裂缝追踪器"""

    def setUp(self):
        self.nx, self.ny = 30, 30
        self.dx, self.dy = 1.0, 1.0
        self.tracker = FractureTracker(self.nx, self.ny, self.dx, self.dy)

    def test_initialize_fracture(self):
        self.tracker.initialize_fracture(
            x_start=10.0, y_start=10.0,
            direction=0.0, initial_length=5.0
        )

        self.assertEqual(len(self.tracker.fracture_segments), 1)
        self.assertEqual(len(self.tracker.fracture_tips), 1)
        self.assertTrue(np.any(self.tracker.fracture_mask))

    def test_fracture_propagation(self):
        self.tracker.initialize_fracture(10.0, 10.0, 0.0, 2.0)

        sigma_xx = np.ones((self.ny, self.nx)) * 1e6
        sigma_yy = np.ones((self.ny, self.nx)) * 10e6
        sigma_xy = np.zeros((self.ny, self.nx))
        pressure = np.ones((self.ny, self.nx)) * 5e6

        initial_length = self.tracker.get_total_fracture_length()

        propagated = self.tracker.propagate_fracture(
            sigma_xx, sigma_yy, sigma_xy, pressure,
            dt=0.1, time_step=1
        )

        self.assertTrue(propagated)
        self.assertGreater(self.tracker.get_total_fracture_length(), initial_length)

    def test_fracture_coordinates(self):
        self.tracker.initialize_fracture(10.0, 10.0, 0.0, 5.0)
        xs, ys = self.tracker.get_fracture_coordinates()

        self.assertEqual(len(xs), 2)
        self.assertEqual(len(ys), 2)
        self.assertAlmostEqual(xs[0], 10.0)
        self.assertAlmostEqual(ys[0], 10.0)

    def test_segment_data(self):
        self.tracker.initialize_fracture(10.0, 10.0, 0.0, 5.0)
        data = self.tracker.get_segment_data()

        self.assertEqual(data.shape, (1, 10))
        self.assertEqual(data[0, 0], 10.0)
        self.assertEqual(data[0, 1], 10.0)
        self.assertAlmostEqual(data[0, 2], 15.0)
        self.assertAlmostEqual(data[0, 3], 10.0)
        self.assertAlmostEqual(data[0, 5], 5.0)


class TestHDF5IO(unittest.TestCase):
    """测试HDF5输入输出"""

    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix='.h5', delete=False)
        self.temp_file.close()
        self.filename = self.temp_file.name

    def tearDown(self):
        if os.path.exists(self.filename):
            os.unlink(self.filename)

    def test_write_and_read(self):
        nx, ny = 10, 10
        dx, dy = 1.0, 1.0

        with HDF5Writer(self.filename, nx, ny, dx, dy) as writer:
            writer.write_material_properties({
                "young_modulus": 30e9,
                "poisson_ratio": 0.25
            })

            for step in range(5):
                data = TimeStepData(
                    time_step=step,
                    time=step * 0.1,
                    pressure=np.ones((ny, nx)) * (1e5 + step * 1e5),
                    sigma_xx=np.ones((ny, nx)) * 1e6,
                    sigma_yy=np.ones((ny, nx)) * 2e6,
                    sigma_xy=np.zeros((ny, nx)),
                    displacement=np.zeros((ny, nx, 2)),
                    fracture_coords=np.array([[0.0, 0.0], [1.0, 1.0]]),
                    fracture_segments=np.array([[0, 0, 1, 1, 0.01, 1.414, step]]),
                    fracture_mask=np.zeros((ny, nx), dtype=bool)
                )
                writer.write_time_step(data)

        steps = get_time_steps(self.filename)
        self.assertEqual(len(steps), 5)

        data = read_time_step(self.filename, 2)
        self.assertEqual(data.time_step, 2)
        self.assertAlmostEqual(data.time, 0.2)
        self.assertEqual(data.pressure.shape, (ny, nx))
        self.assertAlmostEqual(data.pressure[0, 0], 3e5)


class TestFractureSimulator(unittest.TestCase):
    """测试主模拟器类"""

    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix='.h5', delete=False)
        self.temp_file.close()
        self.filename = self.temp_file.name

    def tearDown(self):
        if os.path.exists(self.filename):
            os.unlink(self.filename)

    def test_full_simulation(self):
        nx, ny = 15, 15
        dx, dy = 2.0, 2.0

        rock = RockProperties(young_modulus=30e9, poisson_ratio=0.25)

        simulator = FractureSimulator(
            nx=nx, ny=ny, dx=dx, dy=dy,
            rock=rock,
            output_file=self.filename
        )

        simulator.initialize(
            initial_pressure=1e5,
            injection_well=(ny // 2, nx // 2)
        )

        simulator.set_injection_rate(0.005)

        for i in range(5):
            propagated = simulator.step(dt=0.5)
            simulator.save_current_state()

        simulator.finalize()

        self.assertTrue(os.path.exists(self.filename))
        self.assertGreater(simulator.time_step, 0)
        self.assertGreater(simulator.fracture_tracker.get_total_fracture_length(), 0)


class TestGeologicModel(unittest.TestCase):
    """测试地质模型模块"""

    def setUp(self):
        self.config_path = "config/geology.json"
        if not Path(self.config_path).exists():
            self.skipTest("地质配置文件不存在")

    def test_load_geology_config(self):
        model = GeologicModel(self.config_path)
        self.assertGreater(len(model.layers), 0)
        self.assertIsNotNone(model.get_layer_at(50.0))

    def test_layer_properties(self):
        model = GeologicModel(self.config_path)
        rock = model.get_rock_properties(50.0)
        self.assertGreater(rock.young_modulus, 0)
        self.assertGreater(rock.fracture_toughness, 0)

    def test_interface_crossing_detection(self):
        model = GeologicModel(self.config_path)
        crossings = model.check_interface_crossing(40.0, 60.0)
        self.assertIsNotNone(crossings)
        self.assertGreater(len(crossings), 0)

    def test_penetration_probability(self):
        model = GeologicModel(self.config_path)
        layer = model.get_layer_at(50.0)
        if layer is not None:
            result, prob = model.compute_interface_penetration_probability(
                50.0, layer, layer,
                K_I=2.0e6,
                approach_angle=0.1,
                net_pressure=5.0e6
            )
            self.assertIn(result, ['penetrate', 'deflect', 'stop'])
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)


class TestMultilayerFractureTracker(unittest.TestCase):
    """测试多层模型下的裂缝追踪"""

    def setUp(self):
        self.config_path = "config/geology.json"
        if not Path(self.config_path).exists():
            self.skipTest("地质配置文件不存在")

        self.nx, self.ny = 30, 30
        self.dx, self.dy = 2.0, 2.0
        self.geo_model = GeologicModel(self.config_path)

    def test_tracker_with_geology(self):
        tracker = FractureTracker(
            self.nx, self.ny, self.dx, self.dy,
            geologic_model=self.geo_model
        )

        start_y = 50.0
        tracker.initialize_fracture(30.0, start_y, 0.0, 2.0)

        self.assertGreater(len(tracker.fracture_segments), 0)
        self.assertEqual(tracker.fracture_tips[0].layer_id,
                         self.geo_model.get_layer_at(start_y).layer_id)

    def test_interface_crossing_logic(self):
        tracker = FractureTracker(
            self.nx, self.ny, self.dx, self.dy,
            geologic_model=self.geo_model
        )

        tracker.initialize_fracture(30.0, 55.0, 0.0, 2.0)

        sigma_xx = np.ones((self.ny, self.nx)) * 2e6
        sigma_yy = np.ones((self.ny, self.nx)) * 15e6
        sigma_xy = np.zeros((self.ny, self.nx))
        pressure = np.ones((self.ny, self.nx)) * 8e6

        for _ in range(20):
            tracker.propagate_fracture(
                sigma_xx, sigma_yy, sigma_xy, pressure,
                dt=0.5, time_step=1
            )

        self.assertTrue(
            len(tracker.fracture_tips) > 0 or len(tracker.interface_events) > 0
        )


class TestMultilayerHDF5Output(unittest.TestCase):
    """测试多层HDF5嵌套输出"""

    def setUp(self):
        self.config_path = "config/geology.json"
        if not Path(self.config_path).exists():
            self.skipTest("地质配置文件不存在")

        self.temp_file = tempfile.NamedTemporaryFile(suffix='.h5', delete=False)
        self.temp_file.close()
        self.filename = self.temp_file.name

        self.geo_model = GeologicModel(self.config_path)

    def tearDown(self):
        if os.path.exists(self.filename):
            os.unlink(self.filename)

    def test_geologic_model_written(self):
        nx, ny = 20, 20
        dx, dy = 2.0, 2.0

        writer = HDF5Writer(
            self.filename, nx, ny, dx, dy,
            geologic_model=self.geo_model
        )
        writer.open()
        writer.close()

        from fracture_simulation import read_geologic_model
        geo_info = read_geologic_model(self.filename)

        self.assertIsNotNone(geo_info)
        self.assertEqual(geo_info['num_layers'], len(self.geo_model.layers))

    def test_multilayer_simulation_output(self):
        nx, ny = 20, 20
        dx, dy = 2.0, 2.0

        simulator = FractureSimulator(
            nx=nx, ny=ny, dx=dx, dy=dy,
            geologic_model=self.geo_model,
            output_file=self.filename
        )

        simulator.initialize(initial_pressure=1e5)
        simulator.set_injection_rate(0.005)

        for i in range(5):
            simulator.step(dt=0.5)
            simulator.save_current_state()

        simulator.finalize()

        self.assertTrue(os.path.exists(self.filename))

        from fracture_simulation import read_geologic_model
        geo_info = read_geologic_model(self.filename)
        self.assertIsNotNone(geo_info)

        steps = get_time_steps(self.filename)
        self.assertGreater(len(steps), 0)

        data = read_time_step(self.filename, steps[-1])
        self.assertEqual(data.pressure.shape, (ny, nx))


if __name__ == '__main__':
    unittest.main(verbosity=2)
