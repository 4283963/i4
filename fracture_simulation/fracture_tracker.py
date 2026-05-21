"""
裂缝扩展追踪模块（支持多层地质模型）
====================================

实现裂缝路径追踪算法，包含：
- 基于应力强度因子和断裂韧性的扩展准则
- 岩层界面穿透/转向物理判定
- 断层相互作用模拟
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field

from .geology import GeologicModel


@dataclass
class FractureSegment:
    """
    裂缝段数据结构

    Parameters
    ----------
    x1, y1 : float
        起点坐标
    x2, y2 : float
        终点坐标
    width : float
        裂缝宽度
    time_step : int
        形成时间步
    layer_id : int
        所在层ID
    crossing_interface : bool
        是否穿越了岩层界面
    interface_result : str
        界面处理结果: 'penetrate', 'deflect', 'stop'
    """
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    time_step: int
    layer_id: int = -1
    crossing_interface: bool = False
    interface_result: str = ""

    @property
    def length(self) -> float:
        return np.sqrt((self.x2 - self.x1) ** 2 + (self.y2 - self.y1) ** 2)

    @property
    def angle(self) -> float:
        return np.arctan2(self.y2 - self.y1, self.x2 - self.x1)


@dataclass
class FractureTip:
    """
    裂缝尖端数据结构
    """
    x: float
    y: float
    direction: float
    velocity: float
    layer_id: int = -1
    is_active: bool = True


@dataclass
class InterfaceEvent:
    """
    岩层界面事件记录
    """
    time_step: int
    interface_y: float
    tip_x: float
    tip_y: float
    approach_angle: float
    K_I: float
    net_pressure: float
    result: str
    probability: float
    upper_layer_id: int
    lower_layer_id: int


class FractureTracker:
    """
    裂缝扩展追踪器（支持多层地质模型）

    Parameters
    ----------
    nx, ny : int
        网格数
    dx, dy : float
        网格间距
    fracture_toughness : float
        平均断裂韧性（均质模型用）
    tensile_strength : float
        平均抗拉强度
    geologic_model : GeologicModel, optional
        多层地质模型，若提供则启用非均质判定
    """

    def __init__(self, nx: int, ny: int, dx: float, dy: float,
                 fracture_toughness: float = 1.0e6,
                 tensile_strength: float = 5.0e6,
                 geologic_model: Optional[GeologicModel] = None):
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.fracture_toughness = fracture_toughness
        self.tensile_strength = tensile_strength
        self.geologic_model = geologic_model

        self.fracture_segments: List[FractureSegment] = []
        self.fracture_tips: List[FractureTip] = []
        self.interface_events: List[InterfaceEvent] = []
        self.fracture_mask = np.zeros((ny, nx), dtype=bool)

        self.x_grid, self.y_grid = np.meshgrid(
            np.arange(nx) * dx,
            np.arange(ny) * dy
        )

    def initialize_fracture(self, x_start: float, y_start: float,
                            direction: float = 0.0,
                            initial_length: float = 1.0):
        layer_id = -1
        if self.geologic_model is not None:
            layer = self.geologic_model.get_layer_at(y_start)
            if layer is not None:
                layer_id = layer.layer_id

        x_end = x_start + initial_length * np.cos(direction)
        y_end = y_start + initial_length * np.sin(direction)

        segment = FractureSegment(
            x1=x_start, y1=y_start,
            x2=x_end, y2=y_end,
            width=0.001, time_step=0,
            layer_id=layer_id
        )
        self.fracture_segments.append(segment)

        tip = FractureTip(
            x=x_end, y=y_end,
            direction=direction,
            velocity=0.0,
            layer_id=layer_id
        )
        self.fracture_tips.append(tip)

        self._update_fracture_mask()

    def _update_fracture_mask(self):
        self.fracture_mask.fill(False)
        width = 2 * max(self.dx, self.dy)

        for segment in self.fracture_segments:
            self._mark_segment_on_mask(segment, width)

    def _mark_segment_on_mask(self, segment: FractureSegment, width: float):
        x1, y1 = segment.x1, segment.y1
        x2, y2 = segment.x2, segment.y2

        n_points = max(
            int(np.abs(x2 - x1) / self.dx) + 2,
            int(np.abs(y2 - y1) / self.dy) + 2,
            10
        )

        t = np.linspace(0, 1, n_points)
        xs = x1 + t * (x2 - x1)
        ys = y1 + t * (y2 - y1)

        for x, y in zip(xs, ys):
            i_min = max(0, int((y - width) / self.dy))
            i_max = min(self.ny - 1, int((y + width) / self.dy))
            j_min = max(0, int((x - width) / self.dx))
            j_max = min(self.nx - 1, int((x + width) / self.dx))

            for i in range(i_min, i_max + 1):
                for j in range(j_min, j_max + 1):
                    xc = j * self.dx
                    yc = i * self.dy
                    dist = self._point_to_segment_distance(xc, yc, x1, y1, x2, y2)
                    if dist < width:
                        self.fracture_mask[i, j] = True

    @staticmethod
    def _point_to_segment_distance(px: float, py: float,
                                   x1: float, y1: float,
                                   x2: float, y2: float) -> float:
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            return np.sqrt((px - x1) ** 2 + (py - y1) ** 2)

        t = ((px - x1) * dx + (py - y1) * dy) / (dx ** 2 + dy ** 2)
        t = np.clip(t, 0, 1)

        x_proj = x1 + t * dx
        y_proj = y1 + t * dy

        return np.sqrt((px - x_proj) ** 2 + (py - y_proj) ** 2)

    def _get_local_fracture_toughness(self, tip: FractureTip) -> float:
        """获取尖端位置的局部断裂韧性"""
        if self.geologic_model is None:
            return self.fracture_toughness

        rock = self.geologic_model.get_rock_properties(tip.y)
        return rock.fracture_toughness

    def compute_propagation_direction(self, sigma_xx: np.ndarray,
                                      sigma_yy: np.ndarray,
                                      sigma_xy: np.ndarray,
                                      tip: FractureTip) -> float:
        j = int(tip.x / self.dx)
        i = int(tip.y / self.dy)

        j = np.clip(j, 0, self.nx - 1)
        i = np.clip(i, 0, self.ny - 1)

        s_xx = sigma_xx[i, j]
        s_yy = sigma_yy[i, j]
        s_xy = sigma_xy[i, j]

        theta = np.linspace(-np.pi, np.pi, 360)

        cos_half = np.cos(theta / 2)
        sin_half = np.sin(theta / 2)
        cos_3half = np.cos(3 * theta / 2)
        sin_3half = np.sin(3 * theta / 2)

        K_I = s_yy * np.sqrt(np.pi * 0.01)
        K_II = s_xy * np.sqrt(np.pi * 0.01)

        sigma_theta = (K_I * cos_half ** 3 - 3 * K_II * cos_half * sin_half ** 2) / \
                     np.sqrt(2 * np.pi * 0.01)

        idx = np.argmax(sigma_theta)
        propagation_angle = theta[idx]

        return tip.direction + propagation_angle

    def compute_stress_intensity(self, sigma_yy: np.ndarray,
                                 tip: FractureTip,
                                 crack_length: float) -> float:
        j = int(tip.x / self.dx)
        i = int(tip.y / self.dy)

        j = np.clip(j, 0, self.nx - 1)
        i = np.clip(i, 0, self.ny - 1)

        sigma = sigma_yy[i, j]
        K_I = sigma * np.sqrt(np.pi * crack_length)

        return K_I

    def _handle_interface_crossing(self, tip: FractureTip,
                                   x_new: float, y_new: float,
                                   sigma_yy: np.ndarray,
                                   pressure: np.ndarray,
                                   crack_length: float,
                                   time_step: int) -> Tuple[float, float, str, int]:
        """
        处理岩层界面穿越

        Returns
        -------
        Tuple[float, float, str, int]
            (新的x坐标, 新的y坐标, 处理结果, 新的层ID)
        """
        if self.geologic_model is None:
            return x_new, y_new, "", tip.layer_id

        crossings = self.geologic_model.check_interface_crossing(tip.y, y_new)
        if not crossings:
            layer = self.geologic_model.get_layer_at(y_new)
            new_layer_id = layer.layer_id if layer else tip.layer_id
            return x_new, y_new, "", new_layer_id

        interface_y, upper_layer, lower_layer = crossings[0]

        dx_total = x_new - tip.x
        dy_total = y_new - tip.y

        t = (interface_y - tip.y) / dy_total if dy_total != 0 else 0.5
        t = np.clip(t, 0, 1)

        x_interface = tip.x + t * dx_total
        y_interface = interface_y

        K_I = self.compute_stress_intensity(sigma_yy, tip, crack_length)
        net_pressure = self._get_net_pressure_at_tip(pressure, tip)

        normal = np.array([0, 1])
        direction = np.array([np.cos(tip.direction), np.sin(tip.direction)])
        cos_angle = np.abs(np.dot(normal, direction))
        approach_angle = np.arccos(cos_angle)

        result, probability = self.geologic_model.compute_interface_penetration_probability(
            interface_y, upper_layer, lower_layer, K_I, approach_angle, net_pressure
        )

        event = InterfaceEvent(
            time_step=time_step,
            interface_y=interface_y,
            tip_x=tip.x,
            tip_y=tip.y,
            approach_angle=approach_angle,
            K_I=K_I,
            net_pressure=net_pressure,
            result=result,
            probability=probability,
            upper_layer_id=upper_layer.layer_id,
            lower_layer_id=lower_layer.layer_id
        )
        self.interface_events.append(event)

        if result == 'penetrate':
            new_layer_id = lower_layer.layer_id
            return x_new, y_new, 'penetrate', new_layer_id
        elif result == 'deflect':
            deflection_angle = np.sign(dy_total) * (np.pi / 4 + np.random.random() * np.pi / 6)
            new_direction = tip.direction + deflection_angle

            remaining_length = np.sqrt(dx_total ** 2 + dy_total ** 2) * (1 - t)
            x_deflected = x_interface + remaining_length * np.cos(new_direction)
            y_deflected = interface_y + remaining_length * 0.1 * np.sin(new_direction)

            return x_deflected, y_deflected, 'deflect', tip.layer_id
        else:
            return x_interface, y_interface, 'stop', tip.layer_id

    def propagate_fracture(self, sigma_xx: np.ndarray,
                           sigma_yy: np.ndarray,
                           sigma_xy: np.ndarray,
                           pressure: np.ndarray,
                           dt: float,
                           time_step: int) -> bool:
        propagated = False
        crack_length = self.get_total_fracture_length()

        new_tips = []

        for tip in self.fracture_tips:
            if not tip.is_active:
                new_tips.append(tip)
                continue

            local_K_ic = self._get_local_fracture_toughness(tip)
            K_I = self.compute_stress_intensity(sigma_yy, tip, crack_length)

            net_pressure = self._get_net_pressure_at_tip(pressure, tip)
            K_effective = K_I + net_pressure * np.sqrt(np.pi * crack_length * 0.5)

            if K_effective > local_K_ic:
                direction = self.compute_propagation_direction(
                    sigma_xx, sigma_yy, sigma_xy, tip
                )

                velocity = self._compute_propagation_velocity(K_effective, local_K_ic)
                delta_length = velocity * dt
                delta_length = min(delta_length, 5 * self.dx)

                x_tentative = tip.x + delta_length * np.cos(direction)
                y_tentative = tip.y + delta_length * np.sin(direction)

                x_tentative = np.clip(x_tentative, 0, (self.nx - 1) * self.dx)
                y_tentative = np.clip(y_tentative, 0, (self.ny - 1) * self.dy)

                x_new, y_new, interface_result, new_layer_id = self._handle_interface_crossing(
                    tip, x_tentative, y_tentative, sigma_yy, pressure,
                    crack_length, time_step
                )

                is_active = True
                if interface_result == 'stop':
                    is_active = False
                    delta_length = np.sqrt(
                        (x_new - tip.x) ** 2 + (y_new - tip.y) ** 2
                    )
                    if delta_length < 0.1:
                        new_tips.append(tip)
                        continue

                width = self._compute_fracture_width(pressure, tip, net_pressure)

                segment = FractureSegment(
                    x1=tip.x, y1=tip.y,
                    x2=x_new, y2=y_new,
                    width=width, time_step=time_step,
                    layer_id=tip.layer_id,
                    crossing_interface=(interface_result != ""),
                    interface_result=interface_result
                )
                self.fracture_segments.append(segment)

                if is_active:
                    new_tip = FractureTip(
                        x=x_new, y=y_new,
                        direction=direction,
                        velocity=velocity,
                        layer_id=new_layer_id,
                        is_active=True
                    )
                    new_tips.append(new_tip)

                    if (np.random.random() < 0.1
                            and K_effective > 1.5 * local_K_ic
                            and interface_result != 'stop'):
                        branch_direction = direction + (np.random.random() - 0.5) * np.pi / 3
                        branch_tip = FractureTip(
                            x=x_new, y=y_new,
                            direction=branch_direction,
                            velocity=velocity * 0.5,
                            layer_id=new_layer_id,
                            is_active=True
                        )
                        new_tips.append(branch_tip)
                else:
                    stopped_tip = FractureTip(
                        x=x_new, y=y_new,
                        direction=direction,
                        velocity=0.0,
                        layer_id=tip.layer_id,
                        is_active=False
                    )
                    new_tips.append(stopped_tip)

                propagated = True
            else:
                new_tips.append(tip)

        self.fracture_tips = new_tips

        if propagated:
            self._update_fracture_mask()

        return propagated

    def _get_net_pressure_at_tip(self, pressure: np.ndarray, tip: FractureTip) -> float:
        j = int(tip.x / self.dx)
        i = int(tip.y / self.dy)
        j = np.clip(j, 0, self.nx - 1)
        i = np.clip(i, 0, self.ny - 1)
        return max(pressure[i, j] - 1.0e5, 0.0)

    def _compute_propagation_velocity(self, K_effective: float, K_ic: float) -> float:
        if K_effective <= K_ic:
            return 0.0

        v0 = 10.0
        m = 2.0
        ratio = K_effective / K_ic
        velocity = v0 * (ratio - 1.0) ** m

        return min(velocity, 100.0)

    def _compute_fracture_width(self, pressure: np.ndarray,
                                tip: FractureTip,
                                net_pressure: float) -> float:
        E = 30.0e9
        if self.geologic_model is not None:
            rock = self.geologic_model.get_rock_properties(tip.y)
            E = rock.young_modulus

        j = int(tip.x / self.dx)
        i = int(tip.y / self.dy)
        j = np.clip(j, 0, self.nx - 1)
        i = np.clip(i, 0, self.ny - 1)

        nu = 0.25
        h_frac = 10.0

        width = 4.0 * net_pressure * h_frac * (1.0 - nu ** 2) / E
        return max(width, 0.001)

    def get_total_fracture_length(self) -> float:
        return sum(seg.length for seg in self.fracture_segments)

    def get_fracture_coordinates(self) -> Tuple[np.ndarray, np.ndarray]:
        xs = []
        ys = []

        for segment in self.fracture_segments:
            xs.extend([segment.x1, segment.x2])
            ys.extend([segment.y1, segment.y2])

        return np.array(xs), np.array(ys)

    def get_segment_data(self) -> np.ndarray:
        """
        获取所有裂缝段数据（扩展格式，包含层ID和界面信息）

        Returns
        -------
        np.ndarray
            形状为 (n_segments, 10) 的数组:
            [x1, y1, x2, y2, width, length, time_step,
             layer_id, crossing_interface(0/1), interface_result_code]
        """
        result_map = {'': 0, 'penetrate': 1, 'deflect': 2, 'stop': 3}

        data = []
        for seg in self.fracture_segments:
            data.append([
                seg.x1, seg.y1, seg.x2, seg.y2,
                seg.width, seg.length, seg.time_step,
                seg.layer_id,
                1 if seg.crossing_interface else 0,
                result_map.get(seg.interface_result, 0)
            ])
        return np.array(data)

    def get_segments_by_layer(self) -> Dict[int, List[FractureSegment]]:
        """
        按层ID分组获取裂缝段
        """
        segments_by_layer: Dict[int, List[FractureSegment]] = {}
        for seg in self.fracture_segments:
            lid = seg.layer_id if seg.layer_id >= 0 else -1
            if lid not in segments_by_layer:
                segments_by_layer[lid] = []
            segments_by_layer[lid].append(seg)
        return segments_by_layer

    def get_interface_events_data(self) -> np.ndarray:
        """
        获取所有岩层界面事件数据

        Returns
        -------
        np.ndarray
            形状为 (n_events, 10)
        """
        result_map = {'': 0, 'penetrate': 1, 'deflect': 2, 'stop': 3}

        data = []
        for event in self.interface_events:
            data.append([
                event.time_step,
                event.interface_y,
                event.tip_x,
                event.tip_y,
                event.approach_angle,
                event.K_I,
                event.net_pressure,
                event.probability,
                event.upper_layer_id,
                event.lower_layer_id,
                result_map.get(event.result, 0)
            ])
        return np.array(data) if data else np.zeros((0, 11))
