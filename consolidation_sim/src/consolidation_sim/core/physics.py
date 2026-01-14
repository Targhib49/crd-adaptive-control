"""
Physics calculations for consolidation.

Implements:
- Coefficient of consolidation cv (Wang et al. Eq 12, 13)
- Effective stress principles
- Pore pressure calculations
"""

import numpy as np
from .materials import SoilParameters, CompressionModel, PermeabilityModel


def cv_from_epsilon_na_linear(eps_na: float, soil: SoilParameters) -> float:
    """
    Coefficient of consolidation for normally consolidated soils.
    
    Wang et al. Equation (12):
        cv = (k0 * σ0' * (1+e0) * exp(-εNa) * 10^((1+e0)(1-exp(-εNa))(1/Cc - 1/Ck))) / 
             (0.434 * Cc * γw)
    
    All units must be SI (Pa, m, s).
    
    Args:
        eps_na: Natural strain
        soil: SoilParameters object with all required properties
    
    Returns:
        Coefficient of consolidation [m²/s]
    """
    k0 = soil.k0  # m/s
    sigma0 = soil.sigma0_Pa  # Pa
    e0 = soil.e0
    Cc = soil.Cc
    Ck = soil.Ck
    gamma_w = soil.gamma_w  # N/m³
    
    exp_term = np.exp(-eps_na)
    exponent = (1.0 + e0) * (1.0 - exp_term) * (1.0 / Cc - 1.0 / Ck)
    
    cv = (k0 * sigma0 * (1.0 + e0) * exp_term * 10.0 ** exponent) / \
         (0.434 * Cc * gamma_w)
    
    return np.maximum(cv, 1e-20)  # Prevent numerical issues


def cv_from_epsilon_na_harris(eps_na: float, soil: SoilParameters) -> float:
    """
    Coefficient of consolidation for overconsolidated soils (Harris function).
    
    Wang et al. Equation (13).
    
    Args:
        eps_na: Natural strain
        soil: SoilParameters with Harris function parameters
    
    Returns:
        Coefficient of consolidation [m²/s]
    """
    if soil.harris_A is None or soil.harris_B is None or soil.harris_C is None:
        raise ValueError("Harris function parameters not provided")
    
    k0 = soil.k0
    e0 = soil.e0
    Ck = soil.Ck
    A = soil.harris_A
    B = soil.harris_B
    C = soil.harris_C
    gamma_w = soil.gamma_w
    
    # k(εNa) from Equation (A3)
    k = PermeabilityModel.k_from_epsilon_na(eps_na, e0, k0, Ck)
    
    # mv(εNa) from Equation (A11)
    mv = CompressionModel.mv_harris(eps_na, e0, A, B, C)
    
    # cv = k / (mv * γw)
    cv = k / (mv * gamma_w)
    
    return np.maximum(cv, 1e-20)


def cv_from_epsilon_na(eps_na: float, soil: SoilParameters) -> float:
    """
    Coefficient of consolidation (auto-selects model based on soil type).
    
    Args:
        eps_na: Natural strain
        soil: SoilParameters object
    
    Returns:
        Coefficient of consolidation [m²/s]
    """
    if soil.compression_model == 'linear':
        return cv_from_epsilon_na_linear(eps_na, soil)
    elif soil.compression_model == 'harris':
        return cv_from_epsilon_na_harris(eps_na, soil)
    else:
        raise ValueError(f"Unknown compression model: {soil.compression_model}")


def effective_stress_from_total_and_pore_pressure(sigma: float, u: float) -> float:
    """
    Terzaghi's effective stress principle.
    
    Args:
        sigma: Total stress [Pa or kPa]
        u: Pore water pressure [Pa or kPa]
    
    Returns:
        Effective stress σ' = σ - u [same units as input]
    """
    return sigma - u


def pore_pressure_from_total_and_effective(sigma: float, sigma_prime: float) -> float:
    """
    Pore pressure from total and effective stress.
    
    Args:
        sigma: Total stress [Pa or kPa]
        sigma_prime: Effective stress [Pa or kPa]
    
    Returns:
        Pore pressure u = σ - σ' [same units as input]
    """
    return sigma - sigma_prime