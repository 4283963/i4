"""
有限差分法求解器模块（优化版）
================================

核心优化：
1. 所有内部矩阵运算采用 SciPy 稀疏矩阵格式 (csc_matrix)
2. 内存池管理和及时垃圾回收，内存占用控制在 4GB 以内
3. 预构建稀疏算子模板，避免重复分配

包含非线性偏微分方程组的有限差分数值求解器：
- 多孔介质渗流场（压力扩散方程）
- 线弹性应力场（平衡方程）
- 流固耦合求解
"""

import gc
import numpy as np
from scipy.sparse import (
    csc_matrix,
    lil_matrix,
    diags,
    eye,
    issparse,
    SparseEfficiencyWarning
)
from scipy.sparse.linalg import spsolve, factorized
import warnings
from typing import Tuple, Optional

warnings.filterwarnings('ignore', category=SparseEfficiencyWarning)

from .materials import RockProperties

MAX_MEMORY_BYTES = 4 * 1024 ** 3


def _estimate_memory(n_nodes: int) -> float:
    """预估单时间步最大内存占用(字节)"""
    dense_per_field = n_nodes * 8
    sparse_overhead = n_nodes * 5 * 8
    return 6 * dense_per_field + 3 * sparse_overhead


def _check_memory_limit(n_nodes: int) -> bool:
    """检查内存是否在限制内"""
    estimated = _estimate_memory(n_nodes)
    return estimated < MAX_MEMORY_BYTES


class SparseOperatorCache:
    """
    稀疏算子缓存池

    预构建并复用有限差分中常用的稀疏算子，
    避免每时间步重新分配内存。
    """

    def __init__(self, nx: int, ny: int, dx: float, dy: float):
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.n_nodes = nx * ny

        self._build_operators()

    def _build_operators(self):
        """预构建所有稀疏算子"""
        nx, ny = self.nx, self.ny
        dx, dy = self.dx, self.dy
        n = self.n_nodes

        self.Identity = eye(n, format='csc', dtype=np.float64)

        self.Laplacian = self._build_laplacian_csc()

        self.Dx = self._build_gradient_csc(axis=0)
        self.Dy = self._build_gradient_csc(axis=1)

    def _build_laplacian_csc(self) -> csc_matrix:
        """构建五点差分拉普拉斯算子 (CSC格式)"""
        nx, ny = self.nx, self.ny
        dx2, dy2 = self.dx ** 2, self.dy ** 2
        n = self.n_nodes

        data = []
        row_ind = []
        col_ind = []

        main_diag = -2.0 / dx2 - 2.0 / dy2

        for i in range(ny):
            for j in range(nx):
                idx = i * nx + j

                data.append(main_diag)
                row_ind.append(idx)
                col_ind.append(idx)

                if j > 0:
                    data.append(1.0 / dx2)
                    row_ind.append(idx)
                    col_ind.append(idx - 1)
                if j < nx - 1:
                    data.append(1.0 / dx2)
                    row_ind.append(idx)
                    col_ind.append(idx + 1)
                if i > 0:
                    data.append(1.0 / dy2)
                    row_ind.append(idx)
                    col_ind.append(idx - nx)
                if i < ny - 1:
                    data.append(1.0 / dy2)
                    row_ind.append(idx)
                    col_ind.append(idx + nx)

        mat = csc_matrix((data, (row_ind, col_ind)), shape=(n, n), dtype=np.float64)
        mat.eliminate_zeros()
        return mat

    def _build_gradient_csc(self, axis: int) -> csc_matrix:
        """
        构建梯度算子 (中心差分)

        Parameters
        ----------
        axis : int
            0 = x方向, 1 = y方向
        """
        nx, ny = self.nx, self.ny
        n = self.n_nodes
        h = self.dx if axis == 0 else self.dy
        step = 1 if axis == 0 else nx

        data = []
        row_ind = []
        col_ind = []
        inv_2h = 1.0 / (2.0 * h)

        for i in range(ny):
            for j in range(nx):
                idx = i * nx + j

                if axis == 0:
                    if j > 0 and j < nx - 1:
                        data.append(-inv_2h)
                        row_ind.append(idx)
                        col_ind.append(idx - 1)
                        data.append(inv_2h)
                        row_ind.append(idx)
                        col_ind.append(idx + 1)
                    else:
                        if j == 0:
                            data.append(-inv_2h * 2)
                            row_ind.append(idx)
                            col_ind.append(idx)
                            data.append(inv_2h * 2)
                            row_ind.append(idx)
                            col_ind.append(idx + 1)
                        else:
                            data.append(-inv_2h * 2)
                            row_ind.append(idx)
                            col_ind.append(idx - 1)
                            data.append(inv_2h * 2)
                            row_ind.append(idx)
                            col_ind.append(idx)
                else:
                    if i > 0 and i < ny - 1:
                        data.append(-inv_2h)
                        row_ind.append(idx)
                        col_ind.append(idx - step)
                        data.append(inv_2h)
                        row_ind.append(idx)
                        col_ind.append(idx + step)
                    else:
                        if i == 0:
                            data.append(-inv_2h * 2)
                            row_ind.append(idx)
                            col_ind.append(idx)
                            data.append(inv_2h * 2)
                            row_ind.append(idx)
                            col_ind.append(idx + step)
                        else:
                            data.append(-inv_2h * 2)
                            row_ind.append(idx)
                            col_ind.append(idx - step)
                            data.append(inv_2h * 2)
                            row_ind.append(idx)
                            col_ind.append(idx)

        mat = csc_matrix((data, (row_ind, col_ind)), shape=(n, n), dtype=np.float64)
        mat.eliminate_zeros()
        return mat

    def clear(self):
        """释放所有缓存的算子"""
        for attr in ['Identity', 'Laplacian', 'Dx', 'Dy']:
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()


class FDDiffusionSolver:
    """
    有限差分法渗流场求解器（全稀疏矩阵版本）

    求解非线性压力扩散方程：
    φc_f ∂p/∂t + α∂ε_v/∂t = ∇·(k/μ ∇p) + Q

    所有内部矩阵运算采用 CSC 稀疏格式，
    避免稠密矩阵转换，显著降低内存占用。
    """

    def __init__(self, nx: int, ny: int, dx: float, dy: float,
                 rock: RockProperties):
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.rock = rock
        self.n_nodes = nx * ny

        if not _check_memory_limit(self.n_nodes):
            raise MemoryError(
                f"预估内存超出 4GB 限制。"
                f"当前网格 {nx}x{ny}，请减小网格尺寸。"
            )

        self.ops = SparseOperatorCache(nx, ny, dx, dy)

        self.phi_cf = self.rock.porosity * 1.0e-9
        self.alpha = self.rock.biot_coefficient

        self._last_factorized_dt = None
        self._factorized_solver = None

    def compute_permeability_field(self, pressure: np.ndarray,
                                   fracture_mask: np.ndarray) -> np.ndarray:
        """
        计算渗透率场（裂缝区域渗透率显著增加）
        """
        k_matrix = self.rock.permeability
        k_fracture = k_matrix * 1.0e4

        k_field = np.where(fracture_mask, k_fracture, k_matrix)

        dp = np.maximum(pressure - 1.0e5, 0.0)
        stress_dependent = 1.0 + 0.01 * np.log1p(dp / 1.0e6)
        k_field *= stress_dependent

        return k_field

    def step(self, pressure: np.ndarray, dt: float,
             vol_strain_rate: np.ndarray,
             source_term: np.ndarray,
             fracture_mask: np.ndarray) -> np.ndarray:
        """
        执行一个时间步的压力扩散求解（纯稀疏矩阵运算）

        求解方程:
        (φc_f/dt * I - ∇·(k/μ ∇)) p^{n+1} =
            φc_f/dt * p^n + Q - α ∂ε_v/∂t
        """
        k_field = self.compute_permeability_field(pressure, fracture_mask)
        k_over_mu = k_field / self.rock.fluid_viscosity

        max_k = np.max(k_over_mu)
        stability_limit = 0.5 * min(self.dx, self.dy) ** 2 / max(1.0, max_k)
        dt_eff = min(dt, stability_limit)

        M = self.phi_cf / dt_eff

        diag_k = diags(k_over_mu.flatten(), 0, format='csc')
        A = M * self.ops.Identity - diag_k @ self.ops.Laplacian
        A.eliminate_zeros()

        b = (M * pressure.flatten()
             + source_term.flatten()
             - self.alpha * vol_strain_rate.flatten())

        try:
            p_new = spsolve(A, b)
        except Exception:
            p_new = spsolve(A.tocsr(), b)

        p_new = np.nan_to_num(p_new, nan=0.0, posinf=1.0e8, neginf=0.0)
        p_new = np.clip(p_new, 0.0, 1.0e8)

        del diag_k, A, b
        gc.collect()

        return p_new.reshape(self.ny, self.nx)

    def clear_memory(self):
        """释放求解器占用的内存"""
        if hasattr(self, '_factorized_solver'):
            self._factorized_solver = None
        if hasattr(self, 'ops'):
            self.ops.clear()
        gc.collect()

    def __del__(self):
        try:
            self.clear_memory()
        except Exception:
            pass


class StressSolver:
    """
    线弹性应力场求解器（优化版）

    使用预构建的稀疏梯度算子加速计算。
    求解平面应变条件下的平衡方程：
    ∇·σ + ρg = 0
    """

    def __init__(self, nx: int, ny: int, dx: float, dy: float,
                 rock: RockProperties):
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.rock = rock
        self.n_nodes = nx * ny

        self.ops = SparseOperatorCache(nx, ny, dx, dy)

    def compute_stress(self, displacement: np.ndarray,
                       pressure: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        计算应力场分量（使用稀疏梯度算子）

        Parameters
        ----------
        displacement : np.ndarray
            位移场 [ny, nx, 2]
        pressure : np.ndarray
            孔隙压力场

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray]
            σ_xx, σ_yy, σ_xy 应力分量（稠密数组，这是输出结果）
        """
        u_flat = displacement[..., 0].flatten()
        v_flat = displacement[..., 1].flatten()

        du_dx_flat = self.ops.Dx @ u_flat
        dv_dy_flat = self.ops.Dy @ v_flat
        du_dy_flat = self.ops.Dy @ u_flat
        dv_dx_flat = self.ops.Dx @ v_flat

        du_dx = du_dx_flat.reshape(self.ny, self.nx)
        dv_dy = dv_dy_flat.reshape(self.ny, self.nx)
        du_dy = du_dy_flat.reshape(self.ny, self.nx)
        dv_dx = dv_dx_flat.reshape(self.ny, self.nx)

        eps_xx = du_dx
        eps_yy = dv_dy
        eps_xy = 0.5 * (du_dy + dv_dx)

        lam = self.rock.lame_lambda
        mu = self.rock.shear_modulus
        alpha = self.rock.biot_coefficient

        eps_vol = eps_xx + eps_yy

        sigma_xx = lam * eps_vol + 2.0 * mu * eps_xx - alpha * pressure
        sigma_yy = lam * eps_vol + 2.0 * mu * eps_yy - alpha * pressure
        sigma_xy = 2.0 * mu * eps_xy

        del du_dx_flat, dv_dy_flat, du_dy_flat, dv_dx_flat
        del du_dx, dv_dy, du_dy, dv_dx
        del eps_xx, eps_yy, eps_xy, eps_vol
        gc.collect()

        return sigma_xx, sigma_yy, sigma_xy

    def compute_effective_stress(self, sigma_xx: np.ndarray,
                                 sigma_yy: np.ndarray,
                                 sigma_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算有效应力和最大剪应力
        """
        sigma_mean = 0.5 * (sigma_xx + sigma_yy)
        sigma_diff = 0.5 * (sigma_xx - sigma_yy)
        tau_max = np.sqrt(sigma_diff ** 2 + sigma_xy ** 2)

        sigma1 = sigma_mean + tau_max
        sigma3 = sigma_mean - tau_max

        del sigma_mean, sigma_diff
        gc.collect()

        return sigma1, tau_max

    def compute_stress_intensity_factor(self, sigma_yy: np.ndarray,
                                        crack_tip_idx: Tuple[int, int],
                                        crack_length: float) -> float:
        """
        计算I型应力强度因子 K_I
        """
        i, j = crack_tip_idx
        if 0 <= i < self.ny and 0 <= j < self.nx:
            sigma = sigma_yy[i, j]
        else:
            sigma = 0.0

        K_I = sigma * np.sqrt(np.pi * crack_length)
        return K_I

    def clear_memory(self):
        """释放求解器占用的内存"""
        if hasattr(self, 'ops'):
            self.ops.clear()
        gc.collect()

    def __del__(self):
        try:
            self.clear_memory()
        except Exception:
            pass


class CoupledSolver:
    """
    流固耦合求解器（内存优化版）

    迭代求解渗流场和应力场的耦合问题。
    每步迭代后释放中间变量内存，控制峰值内存。
    """

    def __init__(self, diffusion_solver: FDDiffusionSolver,
                 stress_solver: StressSolver):
        self.diffusion_solver = diffusion_solver
        self.stress_solver = stress_solver
        self.max_iter = 30
        self.tolerance = 1.0e-6

    def solve(self, pressure: np.ndarray, displacement: np.ndarray,
              dt: float, source_term: np.ndarray,
              fracture_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        耦合求解一个时间步

        Parameters
        ----------
        pressure : np.ndarray
            当前压力场
        displacement : np.ndarray
            当前位移场
        dt : float
            时间步长
        source_term : np.ndarray
            源项
        fracture_mask : np.ndarray
            裂缝掩码

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            更新后的压力场和位移场
        """
        p_old = pressure.copy()
        u_old = displacement.copy()

        eps_vol = None
        vol_strain_rate = None
        p_new = None
        u_new = None

        for iteration in range(self.max_iter):
            du_dx_flat = self.stress_solver.ops.Dx @ displacement[..., 0].flatten()
            dv_dy_flat = self.stress_solver.ops.Dy @ displacement[..., 1].flatten()

            du_dx = du_dx_flat.reshape(self.stress_solver.ny, self.stress_solver.nx)
            dv_dy = dv_dy_flat.reshape(self.stress_solver.ny, self.stress_solver.nx)

            eps_vol = du_dx + dv_dy
            vol_strain_rate = eps_vol / dt

            p_new = self.diffusion_solver.step(
                p_old, dt, vol_strain_rate, source_term, fracture_mask
            )

            u_new = self._update_displacement(u_old, p_new)

            dp = np.linalg.norm(p_new - p_old) / (np.linalg.norm(p_old) + 1.0e-10)
            du = np.linalg.norm(u_new - u_old) / (np.linalg.norm(u_old) + 1.0e-10)

            del du_dx_flat, dv_dy_flat, du_dx, dv_dy, eps_vol, vol_strain_rate
            gc.collect()

            p_old = p_new
            u_old = u_new

            if max(dp, du) < self.tolerance:
                break

        result_p = p_old
        result_u = u_old

        del p_new, u_new
        gc.collect()

        return result_p, result_u

    def _update_displacement(self, u_old: np.ndarray,
                             pressure: np.ndarray) -> np.ndarray:
        """
        简化的位移更新（基于压力变化的弹性响应）
        """
        factor = 1.0e-8

        grad_p_x_flat = self.diffusion_solver.ops.Dx @ pressure.flatten()
        grad_p_y_flat = self.diffusion_solver.ops.Dy @ pressure.flatten()

        grad_p_x = grad_p_x_flat.reshape(u_old.shape[:2])
        grad_p_y = grad_p_y_flat.reshape(u_old.shape[:2])

        u_new = u_old.copy()
        u_new[..., 0] -= factor * grad_p_x
        u_new[..., 1] -= factor * grad_p_y

        u_new = np.clip(u_new, -0.1, 0.1)

        del grad_p_x_flat, grad_p_y_flat, grad_p_x, grad_p_y
        gc.collect()

        return u_new

    def clear_memory(self):
        """释放所有内存"""
        gc.collect()

    @property
    def rock(self) -> RockProperties:
        return self.diffusion_solver.rock
