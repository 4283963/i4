"""
岩石材料属性模块
================

定义岩石物理参数和计算相关的材料属性。
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class RockProperties:
    """
    岩石材料属性类

    Parameters
    ----------
    young_modulus : float
        弹性模量 (Pa)
    poisson_ratio : float
        泊松比
    density : float
        岩石密度 (kg/m³)
    tensile_strength : float
        抗拉强度 (Pa)
    fracture_toughness : float
        断裂韧性 (Pa·m^0.5)
    permeability : float
        渗透率 (m²)
    porosity : float
        孔隙度
    fluid_viscosity : float
        流体粘度 (Pa·s)
    """

    young_modulus: float
    poisson_ratio: float
    density: float = 2600.0
    tensile_strength: float = 5.0e6
    fracture_toughness: float = 1.0e6
    permeability: float = 1.0e-15
    porosity: float = 0.1
    fluid_viscosity: float = 1.0e-3

    @property
    def shear_modulus(self) -> float:
        """剪切模量 G = E / [2(1+ν)]"""
        return self.young_modulus / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def bulk_modulus(self) -> float:
        """体积模量 K = E / [3(1-2ν)]"""
        return self.young_modulus / (3.0 * (1.0 - 2.0 * self.poisson_ratio))

    @property
    def lame_lambda(self) -> float:
        """拉梅常数 λ = Eν / [(1+ν)(1-2ν)]"""
        return (self.young_modulus * self.poisson_ratio) / \
               ((1.0 + self.poisson_ratio) * (1.0 - 2.0 * self.poisson_ratio))

    @property
    def biot_coefficient(self) -> float:
        """Biot系数 α = 1 - K/K_s，假设K_s为固体颗粒体积模量"""
        K_s = 1.0e11
        return 1.0 - self.bulk_modulus / K_s

    def compute_poissons_ratio(self, effective_stress: np.ndarray) -> np.ndarray:
        """
        计算应力相关的等效泊松比（非线性）

        Parameters
        ----------
        effective_stress : np.ndarray
            有效应力场

        Returns
        -------
        np.ndarray
            等效泊松比场
        """
        nu = self.poisson_ratio
        sigma_ref = 1.0e7
        nu_eff = nu * (1.0 + 0.1 * np.tanh(np.abs(effective_stress) / sigma_ref))
        return np.clip(nu_eff, 0.05, 0.45)
