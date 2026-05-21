"""
页岩气水力压裂模拟示例脚本
============================

演示如何使用FractureSimulator进行二维裂缝扩展模拟
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fracture_simulation import (
    FractureSimulator,
    RockProperties,
    HDF5Writer
)
from fracture_simulation.io_handler import read_time_step, get_time_steps


def main():
    print("=" * 60)
    print("页岩气水力压裂裂缝扩展模拟")
    print("=" * 60)

    nx, ny = 50, 50
    dx, dy = 2.0, 2.0

    print(f"\n计算域: {nx} x {ny} 网格")
    print(f"网格间距: dx={dx}m, dy={dy}m")
    print(f"物理域尺寸: {nx*dx}m x {ny*dy}m")

    rock = RockProperties(
        young_modulus=30.0e9,
        poisson_ratio=0.25,
        density=2600.0,
        tensile_strength=5.0e6,
        fracture_toughness=1.5e6,
        permeability=1.0e-15,
        porosity=0.1,
        fluid_viscosity=1.0e-3
    )

    print(f"\n岩石材料参数:")
    print(f"  弹性模量 E = {rock.young_modulus/1e9:.1f} GPa")
    print(f"  泊松比 ν = {rock.poisson_ratio:.2f}")
    print(f"  断裂韧性 K_Ic = {rock.fracture_toughness/1e6:.2f} MPa·m^0.5")
    print(f"  抗拉强度 = {rock.tensile_strength/1e6:.2f} MPa")

    output_file = "fracture_simulation_results.h5"

    simulator = FractureSimulator(
        nx=nx, ny=ny, dx=dx, dy=dy,
        rock=rock,
        output_file=output_file
    )

    simulator.initialize(
        initial_pressure=1.0e5,
        injection_well=(ny // 2, nx // 2),
        initial_fracture={
            "x_start": nx // 2 * dx,
            "y_start": ny // 2 * dy,
            "direction": 0.0,
            "length": 4.0
        }
    )

    injection_rate = 0.01
    simulator.set_injection_rate(injection_rate)
    print(f"\n注入速率: {injection_rate} m³/s")

    n_steps = 50
    save_interval = 2

    print(f"\n开始模拟 {n_steps} 个时间步...")
    print("-" * 60)

    def progress_callback(step, total, fracture_length, mem_mb=0.0, num_tips=0):
        progress = step / total * 100
        bar_length = 40
        filled = int(bar_length * step / total)
        bar = "█" * filled + "░" * (bar_length - filled)
        tips_str = f" | 尖端: {num_tips}" if num_tips > 0 else ""
        mem_str = f" | 内存: {mem_mb:.0f}MB" if mem_mb > 0 else ""
        print(f"\r[{bar}] {progress:5.1f}% | 步 {step}/{total} | 裂缝: {fracture_length:.1f}m"
              f"{tips_str}{mem_str}", end="")
        sys.stdout.flush()

    try:
        simulator.run(n_steps, save_interval=save_interval,
                      progress_callback=progress_callback)
    except KeyboardInterrupt:
        print("\n\n模拟被用户中断")
    finally:
        simulator.finalize()

    print("\n" + "-" * 60)
    print(f"模拟完成!")
    print(f"总模拟时间: {simulator.time:.1f} s")
    print(f"总裂缝长度: {simulator.fracture_tracker.get_total_fracture_length():.1f} m")
    print(f"裂缝段数: {len(simulator.fracture_tracker.fracture_segments)}")
    print(f"结果已保存到: {output_file}")

    print("\n" + "=" * 60)
    print("验证HDF5输出文件...")
    verify_output(output_file)

    return 0


def verify_output(filename: str):
    """验证HDF5输出文件内容"""
    try:
        steps = get_time_steps(filename)
        print(f"\n文件包含 {len(steps)} 个时间步")
        print(f"时间步范围: {steps[0]} - {steps[-1]}")

        if len(steps) > 0:
            mid_step = steps[len(steps) // 2]
            data = read_time_step(filename, mid_step)

            print(f"\n时间步 {mid_step} 数据:")
            print(f"  模拟时间: {data.time:.2f} s")
            print(f"  压力场范围: [{np.min(data.pressure)/1e6:.2f}, {np.max(data.pressure)/1e6:.2f}] MPa")
            print(f"  σ_xx 范围: [{np.min(data.sigma_xx)/1e6:.2f}, {np.max(data.sigma_xx)/1e6:.2f}] MPa")
            print(f"  σ_yy 范围: [{np.min(data.sigma_yy)/1e6:.2f}, {np.max(data.sigma_yy)/1e6:.2f}] MPa")
            print(f"  裂缝坐标点数: {len(data.fracture_coords)}")
            print(f"  裂缝段数: {len(data.fracture_segments)}")
            print(f"  裂缝区域网格数: {np.sum(data.fracture_mask)}")

        print("\nHDF5文件验证通过 ✓")
    except Exception as e:
        print(f"\n验证失败: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
