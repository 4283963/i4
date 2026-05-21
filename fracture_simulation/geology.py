"""
地质模型模块
============

支持多层不均匀地层的读取、管理和物理属性查询。
包含岩层、断层数据结构和界面物理判定逻辑。
"""

import json
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
from pathlib import Path

from .materials import RockProperties


@dataclass
class InterfaceProperties:
    """
    岩层界面属性

    Parameters
    ----------
    penetration_resistance : float
        穿透阻力系数 (0-1)，越大越难穿透
    reflection_coefficient : float
        反射系数 (0-1)，裂缝遇到界面时的反射倾向
    shear_strength : float
        界面抗剪强度 (Pa)
    """
    penetration_resistance: float = 0.5
    reflection_coefficient: float = 0.2
    shear_strength: float = 5.0e6


@dataclass
class GeologicLayer:
    """
    地质层数据结构

    Parameters
    ----------
    layer_id : int
        层编号
    name : str
        层名称
    layer_type : str
        层类型: 'cap_rock', 'reservoir', 'barrier', 'base'
    y_min, y_max : float
        层深度范围 (m)
    rock : RockProperties
        岩石材料属性
    interface : InterfaceProperties
        界面属性
    """
    layer_id: int
    name: str
    layer_type: str
    y_min: float
    y_max: float
    rock: RockProperties
    interface: InterfaceProperties

    def contains(self, y: float) -> bool:
        """判断点是否在该层内"""
        return self.y_min <= y <= self.y_max

    def thickness(self) -> float:
        """层厚度"""
        return self.y_max - self.y_min


@dataclass
class Fault:
    """
    断层数据结构

    Parameters
    ----------
    fault_id : int
        断层编号
    name : str
        断层名称
    fault_type : str
        断层类型: 'normal', 'reverse', 'strike_slip'
    x1, y1, x2, y2 : float
        断层线段端点坐标
    strike : float
        走向 (度)
    dip : float
        倾角 (度)
    friction_coefficient : float
        摩擦系数
    cohesion : float
        内聚力 (Pa)
    permeability_multiplier : float
        渗透率倍数
    is_permeable : bool
        是否为渗透通道
    """
    fault_id: int
    name: str
    fault_type: str
    x1: float
    y1: float
    x2: float
    y2: float
    strike: float
    dip: float
    friction_coefficient: float
    cohesion: float
    permeability_multiplier: float
    is_permeable: bool

    def distance_to_point(self, x: float, y: float) -> float:
        """计算点到断层线的距离"""
        dx = self.x2 - self.x1
        dy = self.y2 - self.y1
        if dx == 0 and dy == 0:
            return np.sqrt((x - self.x1) ** 2 + (y - self.y1) ** 2)

        t = ((x - self.x1) * dx + (y - self.y1) * dy) / (dx ** 2 + dy ** 2)
        t = np.clip(t, 0, 1)

        x_proj = self.x1 + t * dx
        y_proj = self.y1 + t * dy

        return np.sqrt((x - x_proj) ** 2 + (y - y_proj) ** 2)

    def get_line_coordinates(self, n_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """获取断层线坐标点"""
        t = np.linspace(0, 1, n_points)
        xs = self.x1 + t * (self.x2 - self.x1)
        ys = self.y1 + t * (self.y2 - self.y1)
        return xs, ys


@dataclass
class InjectionWell:
    """
    注水井数据结构
    """
    well_id: int
    name: str
    x: float
    y: float
    target_layer_id: int
    rate: float


class GeologicModel:
    """
    多层地质模型

    管理多层地层和断层数据，提供物理属性查询和界面判定。
    """

    def __init__(self, config_path: Optional[str] = None):
        self.layers: List[GeologicLayer] = []
        self.faults: List[Fault] = []
        self.wells: List[InjectionWell] = []
        self.x_min = 0.0
        self.x_max = 100.0
        self.y_min = 0.0
        self.y_max = 100.0

        if config_path is not None:
            self.load_from_json(config_path)

    def load_from_json(self, config_path: str):
        """
        从JSON配置文件加载地质模型

        Parameters
        ----------
        config_path : str
            配置文件路径
        """
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"地质配置文件不存在: {config_path}")

        with open(path, 'r', encoding='utf-8') as f:
            config = json.load(f)

        if 'domain' in config:
            domain = config['domain']
            self.x_min = domain.get('x_min', 0.0)
            self.x_max = domain.get('x_max', 100.0)
            self.y_min = domain.get('y_min', 0.0)
            self.y_max = domain.get('y_max', 100.0)

        for layer_cfg in config.get('layers', []):
            layer = self._parse_layer(layer_cfg)
            self.layers.append(layer)

        for fault_cfg in config.get('faults', []):
            fault = self._parse_fault(fault_cfg)
            self.faults.append(fault)

        for well_cfg in config.get('injection_wells', []):
            well = self._parse_well(well_cfg)
            self.wells.append(well)

        self.layers.sort(key=lambda l: l.y_min)

    def _parse_layer(self, cfg: Dict) -> GeologicLayer:
        """解析层配置"""
        props = cfg.get('properties', {})
        rock = RockProperties(
            young_modulus=props.get('young_modulus', 30e9),
            poisson_ratio=props.get('poisson_ratio', 0.25),
            density=props.get('density', 2600.0),
            tensile_strength=props.get('tensile_strength', 5e6),
            fracture_toughness=props.get('fracture_toughness', 1.5e6),
            permeability=props.get('permeability', 1e-15),
            porosity=props.get('porosity', 0.1),
            fluid_viscosity=props.get('fluid_viscosity', 1e-3)
        )

        if_props = cfg.get('interface_properties', {})
        interface = InterfaceProperties(
            penetration_resistance=if_props.get('penetration_resistance', 0.5),
            reflection_coefficient=if_props.get('reflection_coefficient', 0.2),
            shear_strength=if_props.get('shear_strength', 5e6)
        )

        return GeologicLayer(
            layer_id=cfg.get('id', 0),
            name=cfg.get('name', f'layer_{cfg.get("id", 0)}'),
            layer_type=cfg.get('type', 'reservoir'),
            y_min=cfg.get('y_min', 0.0),
            y_max=cfg.get('y_max', 100.0),
            rock=rock,
            interface=interface
        )

    def _parse_fault(self, cfg: Dict) -> Fault:
        """解析断层配置"""
        props = cfg.get('properties', {})
        return Fault(
            fault_id=cfg.get('id', 0),
            name=cfg.get('name', f'fault_{cfg.get("id", 0)}'),
            fault_type=cfg.get('type', 'normal'),
            x1=cfg.get('x1', 0.0),
            y1=cfg.get('y1', 0.0),
            x2=cfg.get('x2', 100.0),
            y2=cfg.get('y2', 100.0),
            strike=cfg.get('strike', 0.0),
            dip=cfg.get('dip', 90.0),
            friction_coefficient=props.get('friction_coefficient', 0.6),
            cohesion=props.get('cohesion', 2e6),
            permeability_multiplier=props.get('permeability_multiplier', 100.0),
            is_permeable=props.get('is_permeable', True)
        )

    def _parse_well(self, cfg: Dict) -> InjectionWell:
        """解析注水井配置"""
        return InjectionWell(
            well_id=cfg.get('id', 0),
            name=cfg.get('name', f'well_{cfg.get("id", 0)}'),
            x=cfg.get('x', 50.0),
            y=cfg.get('y', 50.0),
            target_layer_id=cfg.get('target_layer_id', 0),
            rate=cfg.get('rate', 0.01)
        )

    def get_layer_at(self, y: float) -> Optional[GeologicLayer]:
        """
        获取指定深度的层

        Parameters
        ----------
        y : float
            深度坐标

        Returns
        -------
        Optional[GeologicLayer]
            所在层，若超出范围返回None
        """
        for layer in self.layers:
            if layer.contains(y):
                return layer
        return None

    def get_layer_by_id(self, layer_id: int) -> Optional[GeologicLayer]:
        """根据层ID获取层"""
        for layer in self.layers:
            if layer.layer_id == layer_id:
                return layer
        return None

    def get_rock_properties(self, y: float) -> RockProperties:
        """
        获取指定深度的岩石属性

        Parameters
        ----------
        y : float
            深度坐标

        Returns
        -------
        RockProperties
            岩石属性，若超出范围返回默认值
        """
        layer = self.get_layer_at(y)
        if layer is not None:
            return layer.rock

        if y < self.y_min and self.layers:
            return self.layers[0].rock
        if y > self.y_max and self.layers:
            return self.layers[-1].rock

        return RockProperties(young_modulus=30e9, poisson_ratio=0.25)

    def get_rock_properties_field(self, ny: int, nx: int, dy: float,
                                  dx: float) -> Tuple[np.ndarray, ...]:
        """
        生成全场岩石属性参数数组（用于非均质求解）

        Parameters
        ----------
        ny, nx : int
            网格尺寸
        dy, dx : float
            网格间距

        Returns
        -------
        Tuple[np.ndarray, ...]
            E_field, nu_field, K_ic_field, k_field
        """
        E_field = np.zeros((ny, nx))
        nu_field = np.zeros((ny, nx))
        K_ic_field = np.zeros((ny, nx))
        k_field = np.zeros((ny, nx))

        for i in range(ny):
            y = i * dy
            rock = self.get_rock_properties(y)
            E_field[i, :] = rock.young_modulus
            nu_field[i, :] = rock.poisson_ratio
            K_ic_field[i, :] = rock.fracture_toughness
            k_field[i, :] = rock.permeability

        for fault in self.faults:
            self._apply_fault_to_field(k_field, fault, dx, dy)

        return E_field, nu_field, K_ic_field, k_field

    def _apply_fault_to_field(self, field: np.ndarray, fault: Fault,
                              dx: float, dy: float):
        """将断层影响应用到场"""
        xs, ys = fault.get_line_coordinates(n_points=200)
        width = 2 * max(dx, dy)

        for x, y in zip(xs, ys):
            j = int(x / dx)
            i = int(y / dy)
            j = np.clip(j, 0, field.shape[1] - 1)
            i = np.clip(i, 0, field.shape[0] - 1)

            for di in range(-2, 3):
                for dj in range(-2, 3):
                    ii = np.clip(i + di, 0, field.shape[0] - 1)
                    jj = np.clip(j + dj, 0, field.shape[1] - 1)
                    dist = np.sqrt((di * dy) ** 2 + (dj * dx) ** 2)
                    if dist < width:
                        factor = fault.permeability_multiplier if fault.is_permeable else 0.01
                        field[ii, jj] *= factor

    def find_interface(self, y: float) -> Optional[Tuple[float, GeologicLayer, GeologicLayer]]:
        """
        查找指定深度附近的岩层界面

        Parameters
        ----------
        y : float
            深度

        Returns
        -------
        Optional[Tuple[float, GeologicLayer, GeologicLayer]]
            (界面深度, 上层, 下层)
        """
        for i in range(len(self.layers) - 1):
            upper = self.layers[i]
            lower = self.layers[i + 1]
            interface_y = upper.y_max
            if abs(y - interface_y) < 0.5:
                return (interface_y, upper, lower)
        return None

    def check_interface_crossing(self, y1: float, y2: float) -> Optional[List[Tuple[float, GeologicLayer, GeologicLayer]]]:
        """
        检查从y1到y2是否穿越岩层界面

        Parameters
        ----------
        y1, y2 : float
            起止深度

        Returns
        -------
        Optional[List[Tuple]]
            穿越的界面列表 [(界面深度, 上层, 下层), ...]
        """
        crossings = []
        y_min = min(y1, y2)
        y_max = max(y1, y2)

        for i in range(len(self.layers) - 1):
            upper = self.layers[i]
            lower = self.layers[i + 1]
            interface_y = upper.y_max
            if y_min < interface_y < y_max:
                crossings.append((interface_y, upper, lower))

        return crossings if crossings else None

    def compute_interface_penetration_probability(
            self,
            interface_y: float,
            upper_layer: GeologicLayer,
            lower_layer: GeologicLayer,
            K_I: float,
            approach_angle: float,
            net_pressure: float) -> Tuple[str, float]:
        """
        计算裂缝穿透岩层界面的概率和结果

        物理判定逻辑：
        - 基于断裂韧性比、应力差、入射角计算穿透概率
        - 返回穿透(penetrate)、转向(deflect)或停止(stop)

        Parameters
        ----------
        interface_y : float
            界面深度
        upper_layer : GeologicLayer
            上层
        lower_layer : GeologicLayer
            下层
        K_I : float
            裂缝尖端应力强度因子
        approach_angle : float
            入射角（与法线夹角，弧度）
        net_pressure : float
            净压力

        Returns
        -------
        Tuple[str, float]
            (判定结果: 'penetrate'/'deflect'/'stop', 判定概率)
        """
        K_ic_upper = upper_layer.rock.fracture_toughness
        K_ic_lower = lower_layer.rock.fracture_toughness
        toughness_ratio = K_ic_lower / K_ic_upper

        resistance = lower_layer.interface.penetration_resistance
        reflection = lower_layer.interface.reflection_coefficient

        angle_factor = np.cos(approach_angle) ** 2

        driving_factor = K_I / K_ic_lower if K_ic_lower > 0 else 1.0
        pressure_factor = min(net_pressure / 1.0e7, 2.0)

        penetrate_prob = (
            angle_factor
            * max(0, driving_factor - resistance)
            * (1.0 - reflection)
            * (1.0 + 0.3 * pressure_factor)
        )

        penetrate_prob = min(1.0, max(0.0, penetrate_prob))

        if toughness_ratio > 2.0 and K_I < 1.5 * K_ic_lower:
            penetrate_prob *= 0.3

        if penetrate_prob > 0.6:
            return ('penetrate', penetrate_prob)
        elif penetrate_prob > 0.2:
            return ('deflect', penetrate_prob)
        else:
            return ('stop', penetrate_prob)

    def get_layer_boundaries(self) -> List[float]:
        """获取所有层界面深度"""
        boundaries = []
        for i in range(len(self.layers) - 1):
            boundaries.append(self.layers[i].y_max)
        return boundaries

    def __len__(self) -> int:
        return len(self.layers)
