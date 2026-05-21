"""
多层地质模型水力压裂模拟示例
==============================

演示如何使用 geology.json 配置文件进行非均质地层模拟
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fracture_simulation import (
    FractureSimulator,
    GeologicModel,
    read_time_step,
    inspect_hdf5_structure
)


def main():
    print("=" * 70)
    print("页岩气水力压裂裂缝扩展模拟 - 多层地质模型版本")
    print("=" * 70)

    config_path = "config/geology.json"
    if not Path(config_path).exists():
        print(f"错误: 配置文件不存在: {config_path}")
        return 1

    print(f"\n加载地质配置: {config_path}")
    geo_model = GeologicModel(config_path)

    print(f"\n地质模型摘要:")
    print(f"  层数: {len(geo_model.layers)}")
    print(f"  断层数: {len(geo_model.faults)}")
    print(f"  注水井数: {len(geo_model.wells)}")

    print(f"\n岩层列表:")
    for layer in geo_model.layers:
        print(f"  层 {layer.layer_id}: {layer.name} ({layer.layer_type})")
        print(f"    深度: {layer.y_min:.1f}m - {layer.y_max:.1f}m")
        print(f"    厚度: {layer.thickness():.1f}m")
        print(f"    E={layer.rock.young_modulus/1e9:.1f}GPa, ν={layer.rock.poisson_ratio:.2f}")
        print(f"    K_Ic={layer.rock.fracture_toughness/1e6:.2f}MPa·m^0.5")

    if geo_model.faults:
        print(f"\n断层列表:")
        for fault in geo_model.faults:
            print(f"  断层 {fault.fault_id}: {fault.name} ({fault.fault_type})")
            print(f"    端点: ({fault.x1:.1f}, {fault.y1:.1f}) → ({fault.x2:.1f}, {fault.y2:.1f})")

    if geo_model.wells:
        print(f"\n注水井:")
        for well in geo_model.wells:
            print(f"  井 {well.well_id}: {well.name}")
            print(f"    位置: ({well.x:.1f}, {well.y:.1f})")
            print(f"    目标层: 层 {well.target_layer_id}")
            print(f"    注入速率: {well.rate:.4f} m³/s")

    nx, ny = 50, 50
    dx, dy = 2.0, 2.0

    print(f"\n计算域: {nx} x {ny} 网格, dx={dx}m, dy={dy}m")

    output_file = "multilayer_fracture_simulation.h5"

    simulator = FractureSimulator(
        nx=nx, ny=ny, dx=dx, dy=dy,
        output_file=output_file,
        geologic_model=geo_model,
        flush_interval=20,
        enable_memory_monitor=True
    )

    simulator.initialize(initial_pressure=1.0e5)

    if geo_model.wells:
        simulator.set_injection_rate(geo_model.wells[0].rate)
    else:
        simulator.set_injection_rate(0.01)

    n_steps = 60
    save_interval = 2

    print(f"\n开始模拟 {n_steps} 个时间步...")
    print("-" * 70)

    last_layer_id = -1
    interface_event_count = 0

    def progress_callback(step, total, fracture_length, mem_mb, num_tips):
        nonlocal last_layer_id, interface_event_count
        progress = step / total * 100
        bar_length = 40
        filled = int(bar_length * step / total)
        bar = "█" * filled + "░" * (bar_length - filled)

        events = len(simulator.fracture_tracker.interface_events)
        if events > interface_event_count:
            interface_event_count = events

        tips_str = f" | 活跃尖端: {num_tips}"
        events_str = f" | 界面事件: {interface_event_count}"
        mem_str = f" | 内存: {mem_mb:.0f}MB" if mem_mb > 0 else ""

        print(f"\r[{bar}] {progress:5.1f}% | 步 {step}/{total} | 裂缝: {fracture_length:.1f}m"
              f"{tips_str}{events_str}{mem_str}", end="")
        sys.stdout.flush()

    try:
        simulator.run(n_steps, save_interval=save_interval,
                      progress_callback=progress_callback)
    except KeyboardInterrupt:
        print("\n\n模拟被用户中断")
    finally:
        simulator.finalize()

    print("\n" + "-" * 70)
    print(f"模拟完成!")
    print(f"总模拟时间: {simulator.time:.1f} s")
    print(f"总裂缝长度: {simulator.fracture_tracker.get_total_fracture_length():.1f} m")
    print(f"裂缝段数: {len(simulator.fracture_tracker.fracture_segments)}")
    print(f"界面事件数: {len(simulator.fracture_tracker.interface_events)}")

    segs_by_layer = simulator.fracture_tracker.get_segments_by_layer()
    if segs_by_layer:
        print(f"\n裂缝在各层的分布:")
        for lid, segs in sorted(segs_by_layer.items()):
            layer = geo_model.get_layer_by_id(lid)
            layer_name = layer.name if layer else f"Unknown_{lid}"
            total_len = sum(s.length for s in segs)
            print(f"  层 {lid} ({layer_name}): {total_len:.1f}m, {len(segs)} 段")

    print(f"结果已保存到: {output_file}")

    print("\n" + "=" * 70)
    print("验证 HDF5 输出结构...")
    print("-" * 70)
    verify_output(output_file)

    return 0


def verify_output(filename: str):
    """验证HDF5输出文件的多层结构"""
    try:
        print("\nHDF5文件结构:")
        inspect_hdf5_structure(filename, print_depth=2)

        from fracture_simulation import get_time_steps, read_geologic_model
        steps = get_time_steps(filename)
        print(f"\n时间步: {len(steps)} 个, 范围: {steps[0]} - {steps[-1]}")

        geo_info = read_geologic_model(filename)
        if geo_info:
            print(f"\n地质模型信息:")
            print(f"  层数: {geo_info['num_layers']}")
            print(f"  断层: {geo_info['num_faults']}")
            print(f"  注水井: {geo_info['num_wells']}")
            for lid, layer in sorted(geo_info['layers'].items()):
                print(f"  层 {lid}: {layer['name']} ({layer['type']})")

        if len(steps) > 0:
            mid_step = steps[len(steps) // 2]
            data = read_time_step(filename, mid_step)
            print(f"\n时间步 {mid_step} 数据:")
            print(f"  模拟时间: {data.time:.2f} s")
            print(f"  压力范围: [{np.min(data.pressure)/1e6:.2f}, {np.max(data.pressure)/1e6:.2f}] MPa")
            print(f"  裂缝段数: {len(data.fracture_segments)}")
            print(f"  界面事件: {len(data.interface_events) if data.interface_events is not None else 0}")
            if data.segments_by_layer:
                print(f"  涉及层数: {len(data.segments_by_layer)}")
                for lid in sorted(data.segments_by_layer.keys()):
                    print(f"    层 {lid}: {len(data.segments_by_layer[lid])} 段")

        print("\n多层嵌套HDF5结构验证通过 ✓")
    except Exception as e:
        print(f"\n验证失败: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    sys.exit(main())
