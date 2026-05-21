"""
页岩气开采地层破裂模拟模块（支持多层不均匀性）
================================================

核心功能：
- 有限差分法求解非线性偏微分方程组（应力场、渗流场耦合）
- 多层非均质地质模型支持
- 岩层界面穿透/转向物理判定
- 裂缝扩展路径追踪
- 多层嵌套HDF5格式结果导出
"""

from .materials import RockProperties
from .geology import (
    GeologicModel,
    GeologicLayer,
    Fault,
    InjectionWell,
    InterfaceProperties
)
from .simulator import FractureSimulator
from .solver import FDDiffusionSolver, StressSolver, CoupledSolver
from .fracture_tracker import FractureTracker, FractureSegment, FractureTip, InterfaceEvent
from .io_handler import (
    HDF5Writer,
    TimeStepData,
    read_time_step,
    get_time_steps,
    read_geologic_model,
    inspect_hdf5_structure
)

__version__ = "2.0.0"
__all__ = [
    "RockProperties",
    "GeologicModel",
    "GeologicLayer",
    "Fault",
    "InjectionWell",
    "InterfaceProperties",
    "FractureSimulator",
    "FDDiffusionSolver",
    "StressSolver",
    "CoupledSolver",
    "FractureTracker",
    "FractureSegment",
    "FractureTip",
    "InterfaceEvent",
    "HDF5Writer",
    "TimeStepData",
    "read_time_step",
    "get_time_steps",
    "read_geologic_model",
    "inspect_hdf5_structure",
]
