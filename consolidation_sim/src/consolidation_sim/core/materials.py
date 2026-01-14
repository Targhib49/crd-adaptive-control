"""
Material models for consolidation simulation.

Implements:
- Soil parameter storage (Pydantic validation)
- Compression models: e-lgσ' (NC), Harris function (OC)
- Permeability model: e-lgk
- YAML database loading for soil configurations
- Based on Wang et al. (2024) Water, 16, 2858
"""

from dataclasses import dataclass
from typing import Literal, Optional, Dict, Any
from pathlib import Path
import numpy as np
import yaml


@dataclass
class SoilParameters:
    """
    Soil properties following Wang et al. (2024) notation.
    
    All units must be SI:
    - Stress: Pa
    - Length: m
    - Permeability: m/s
    - Unit weight: N/m³
    
    Attributes:
        name: Soil identifier
        e0: Initial void ratio [-]
        sigma0_Pa: Initial effective stress [Pa]
        k0: Initial hydraulic conductivity [m/s]
        Cc: Compression index [-]
        Ck: Permeability index [-]
        H0: Initial specimen height [m]
        gamma_w: Unit weight of water [N/m³]
        compression_model: 'linear' (NC soils) or 'harris' (OC soils)
        harris_A, harris_B, harris_C: Harris function parameters (if OC)
    """
    
    name: str
    e0: float
    sigma0_Pa: float
    k0: float
    Cc: float
    Ck: float
    H0: float
    gamma_w: float = 9810.0
    compression_model: Literal['linear', 'harris'] = 'linear'
    
    # Harris function parameters (for OC soils only)
    harris_A: Optional[float] = None
    harris_B: Optional[float] = None
    harris_C: Optional[float] = None
    
    def __post_init__(self):
        """Validate physical constraints."""
        if self.e0 <= 0 or self.e0 > 10:
            raise ValueError(f"Unrealistic void ratio e0={self.e0}")
        
        if self.sigma0_Pa <= 0:
            raise ValueError(f"Initial stress must be positive: {self.sigma0_Pa} Pa")
        
        if self.k0 <= 0:
            raise ValueError(f"Permeability must be positive: {self.k0} m/s")
        
        # Compression index validation depends on model type
        if self.compression_model == 'linear':
            # Linear (NC) soils require positive Cc
            if self.Cc <= 0:
                raise ValueError(f"Compression index must be positive for linear model: {self.Cc}")
        elif self.compression_model == 'harris':
            # Harris (OC) soils can have Cc=0 (uses harris_A, B, C instead)
            if self.Cc < 0:
                raise ValueError(f"Compression index must be non-negative for Harris model: {self.Cc}")
        
        if self.Ck <= 0:
            raise ValueError(f"Permeability index must be positive: {self.Ck}")
        
        if self.H0 <= 0 or self.H0 > 1.0:
            raise ValueError(f"Unrealistic specimen height: {self.H0} m")
        
        if self.compression_model == 'harris':
            if any(x is None for x in [self.harris_A, self.harris_B, self.harris_C]):
                raise ValueError("Harris function requires A, B, C parameters")
    
    @classmethod
    def from_kPa(cls, name: str, e0: float, sigma0_kPa: float, 
                 k0: float, Cc: float, Ck: float, H0: float, **kwargs):
        """
        Convenience constructor with stress in kPa.
        
        Example:
            >>> soil = SoilParameters.from_kPa(
            ...     name='soft_clay',
            ...     e0=2.0,
            ...     sigma0_kPa=1.0,  # Will be converted to 1000 Pa
            ...     k0=2e-10,
            ...     Cc=0.6,
            ...     Ck=2.0,
            ...     H0=0.02
            ... )
        """
        return cls(
            name=name,
            e0=e0,
            sigma0_Pa=sigma0_kPa * 1000.0,  # kPa → Pa
            k0=k0,
            Cc=Cc,
            Ck=Ck,
            H0=H0,
            **kwargs
        )
    
    @classmethod
    def from_dict(cls, params: Dict[str, Any]) -> 'SoilParameters':
        """
        Create SoilParameters from dictionary.
        
        Automatically handles kPa vs Pa conversion.
        
        Args:
            params: Dictionary with soil parameters
        
        Returns:
            SoilParameters object
            
        Example:
            >>> params = {'name': 'test', 'e0': 1.5, 'sigma0_kPa': 10.0, ...}
            >>> soil = SoilParameters.from_dict(params)
        """
        params = params.copy()  # Don't modify original
        
        # Handle kPa → Pa conversion
        if 'sigma0_kPa' in params:
            sigma0_Pa = params.pop('sigma0_kPa') * 1000.0
            params['sigma0_Pa'] = sigma0_Pa
        elif 'sigma0' in params:
            # Assume Pa, rename to sigma0_Pa
            params['sigma0_Pa'] = params.pop('sigma0')
        elif 'sigma0_Pa' not in params:
            raise ValueError("Must provide either 'sigma0' (Pa), 'sigma0_Pa' (Pa), or 'sigma0_kPa' (kPa)")
        
        return cls(**params)
    
    @classmethod
    def from_yaml(cls, soil_name: str, yaml_path: Optional[Path] = None) -> 'SoilParameters':
        """
        Load soil from YAML database.
        
        Args:
            soil_name: Soil identifier in database (e.g., 'bandung_clay')
            yaml_path: Path to soils.yaml file. If None, uses default location.
        
        Returns:
            SoilParameters instance
            
        Example:
            >>> soil = SoilParameters.from_yaml('bandung_clay')
            >>> soil = SoilParameters.from_yaml('soft_clay', Path('./my_soils.yaml'))
        """
        if yaml_path is None:
            # Default: look in package data directory
            yaml_path = Path(__file__).parent.parent / 'data' / 'soils.yaml'
        
        yaml_path = Path(yaml_path)
        
        if not yaml_path.exists():
            raise FileNotFoundError(f"Soil database not found: {yaml_path}")
        
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Support both formats:
        # 1. soils: {bandung_clay: {...}, ...}
        # 2. bandung_clay: {...}, soft_clay: {...}
        soils_data = data.get('soils', data)
        
        if soil_name not in soils_data:
            available = ', '.join(soils_data.keys())
            raise ValueError(f"Soil '{soil_name}' not found in database. Available: {available}")
        
        params = soils_data[soil_name].copy()
        
        # Add name if not present
        if 'name' not in params:
            # Create friendly name from soil_name
            name_mapping = {
                'bandung_clay': 'Bandung Clay',
                'soft_clay': 'Soft Clay',
                'medium_clay': 'Medium Clay',
                'stiff_clay': 'Stiff Clay',
                'kaolin_OC': 'Kaolin (Overconsolidated)',
                'boston_blue_clay_OC': 'Boston Blue Clay (Overconsolidated)',
                'bandung_clay_low_k': 'Bandung Clay (Low Permeability)',
                'bandung_clay_high_k': 'Bandung Clay (High Permeability)',
            }
            params['name'] = name_mapping.get(soil_name, soil_name.replace('_', ' ').title())
        
        return cls.from_dict(params)
    
    @classmethod
    def list_available_soils(cls, yaml_path: Optional[Path] = None) -> list:
        """
        List all soils available in the YAML database.
        
        Args:
            yaml_path: Path to soils.yaml file. If None, uses default location.
        
        Returns:
            List of soil identifiers
            
        Example:
            >>> available = SoilParameters.list_available_soils()
            >>> print(available)
            ['bandung_clay', 'soft_clay', 'medium_clay', ...]
        """
        if yaml_path is None:
            yaml_path = Path(__file__).parent.parent / 'data' / 'soils.yaml'
        
        yaml_path = Path(yaml_path)
        
        if not yaml_path.exists():
            return []
        
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        soils_data = data.get('soils', data)
        return list(soils_data.keys())
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Export soil properties as dictionary.
        
        Returns:
            Dictionary with all soil parameters
        """
        return {
            'name': self.name,
            'e0': self.e0,
            'sigma0_kPa': self.sigma0_Pa / 1000.0,  # Export as kPa for readability
            'sigma0_Pa': self.sigma0_Pa,
            'k0': self.k0,
            'Cc': self.Cc,
            'Ck': self.Ck,
            'H0': self.H0,
            'gamma_w': self.gamma_w,
            'compression_model': self.compression_model,
            'harris_A': self.harris_A,
            'harris_B': self.harris_B,
            'harris_C': self.harris_C,
        }


def load_soils_yaml(filepath: Path) -> Dict[str, SoilParameters]:
    """
    Load multiple soils from YAML database.
    
    This is a convenience function for batch loading. For loading single soils,
    prefer using SoilParameters.from_yaml().
    
    Args:
        filepath: Path to soils.yaml file
    
    Returns:
        Dictionary mapping soil_name → SoilParameters
        
    Example:
        >>> soils = load_soils_yaml(Path('./soils.yaml'))
        >>> bandung = soils['bandung_clay']
        >>> soft = soils['soft_clay']
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Soils file not found: {filepath}")
    
    with open(filepath, 'r') as f:
        data = yaml.safe_load(f)
    
    # Support both formats:
    # 1. soils: {soft_clay: {...}, ...}
    # 2. soft_clay: {...}, medium_clay: {...}
    soils_data = data.get('soils', data)
    
    soils = {}
    for name, params in soils_data.items():
        params = params.copy()
        if 'name' not in params:
            params['name'] = name
        soils[name] = SoilParameters.from_dict(params)
    
    return soils


def load_soil_from_dict(params: Dict[str, Any]) -> SoilParameters:
    """
    Create SoilParameters from dictionary (legacy compatibility).
    
    This function is kept for backward compatibility. New code should use
    SoilParameters.from_dict() directly.
    
    Args:
        params: Dictionary with soil parameters
    
    Returns:
        SoilParameters object
    """
    return SoilParameters.from_dict(params)


class CompressionModel:
    """
    Compression relationships between void ratio and effective stress.
    
    Implements Wang et al. Equations:
    - (10): e-lgσ' for normally consolidated soils
    - (11): Harris function for overconsolidated soils
    - (A2): e from natural strain
    - (A4), (A8): σ' from e
    """
    
    @staticmethod
    def e_from_epsilon_na(e0: float, eps_na: float) -> float:
        """
        Convert natural strain to void ratio.
        
        Wang et al. Equation (A2):
            e = (1 + e0) * exp(-εNa) - 1
        
        Args:
            e0: Initial void ratio
            eps_na: Natural strain (positive in compression)
        
        Returns:
            Current void ratio
        """
        return (1.0 + e0) * np.exp(-eps_na) - 1.0
    
    @staticmethod
    def epsilon_na_from_e(e0: float, e: float) -> float:
        """
        Convert void ratio to natural strain (inverse of e_from_epsilon_na).
        
        Args:
            e0: Initial void ratio
            e: Current void ratio
        
        Returns:
            Natural strain
        """
        return -np.log((1.0 + e) / (1.0 + e0))
    
    @staticmethod
    def sigma_prime_linear(e: float, e0: float, sigma0_Pa: float, Cc: float) -> float:
        """
        Effective stress from e-lgσ' (normally consolidated).
        
        Wang et al. Equation (A4):
            σ' = σ0' * 10^((e0 - e) / Cc)
        
        Args:
            e: Current void ratio
            e0: Initial void ratio
            sigma0_Pa: Initial effective stress [Pa]
            Cc: Compression index
        
        Returns:
            Effective stress [Pa]
        """
        return sigma0_Pa * 10.0 ** ((e0 - e) / Cc)
    
    @staticmethod
    def sigma_prime_from_epsilon_na_linear(eps_na: float, e0: float, 
                                           sigma0_Pa: float, Cc: float) -> float:
        """
        Effective stress directly from natural strain (NC soils).
        
        Wang et al. Equation (A5):
            σ' = σ0' * 10^((1+e0)(1-exp(-εNa)) / Cc)
        
        Args:
            eps_na: Natural strain
            e0: Initial void ratio
            sigma0_Pa: Initial effective stress [Pa]
            Cc: Compression index
        
        Returns:
            Effective stress [Pa]
        """
        exponent = (1.0 + e0) * (1.0 - np.exp(-eps_na)) / Cc
        return sigma0_Pa * 10.0 ** exponent
    
    @staticmethod
    def sigma_prime_harris(e: float, A: float, B: float, C: float) -> float:
        """
        Effective stress from Harris function (overconsolidated).
        
        Wang et al. Equation (A8):
            σ' = 10^((1/e - A) / B)^(1/C)
        
        Args:
            e: Current void ratio
            A, B, C: Harris function parameters
        
        Returns:
            Effective stress [Pa]
        """
        base = (1.0 / e - A) / B
        return 10.0 ** (base ** (1.0 / C))
    
    @staticmethod
    def sigma_prime_from_epsilon_na_harris(eps_na: float, e0: float,
                                           A: float, B: float, C: float) -> float:
        """
        Effective stress from natural strain using Harris function (OC soils).
        
        Wang et al. Equation (A9):
            σ' = 10^([1/(B(1+e0)exp(-εNa)-B) - A/B]^(1/C))
        
        Args:
            eps_na: Natural strain
            e0: Initial void ratio
            A, B, C: Harris function parameters
        
        Returns:
            Effective stress [Pa]
        """
        exp_term = (1.0 + e0) * np.exp(-eps_na)
        numerator = 1.0 / (B * exp_term - B) - A / B
        return 10.0 ** (numerator ** (1.0 / C))
    
    @staticmethod
    def mv_linear(eps_na: float, e0: float, sigma0_Pa: float, Cc: float) -> float:
        """
        Coefficient of volume compressibility for NC soils.
        
        Wang et al. Equation (A7):
            mv = Cc / [(1+e0)exp(-εNa) * ln(10) * σ' * 10^((1+e0)(1-exp(-εNa))/Cc)]
        
        Args:
            eps_na: Natural strain
            e0: Initial void ratio
            sigma0_Pa: Initial effective stress [Pa]
            Cc: Compression index
        
        Returns:
            mv [Pa^-1]
        """
        exp_term = np.exp(-eps_na)
        sigma_prime = CompressionModel.sigma_prime_from_epsilon_na_linear(
            eps_na, e0, sigma0_Pa, Cc
        )
        return Cc / ((1.0 + e0) * exp_term * np.log(10) * sigma_prime)
    
    @staticmethod
    def mv_harris(eps_na: float, e0: float, A: float, B: float, C: float) -> float:
        """
        Coefficient of volume compressibility for OC soils (Harris function).
        
        Wang et al. Equation (A11).
        
        Args:
            eps_na: Natural strain
            e0: Initial void ratio
            A, B, C: Harris function parameters
        
        Returns:
            mv [Pa^-1]
        """
        exp_term = (1.0 + e0) * np.exp(-eps_na)
        e_inv_minus_1_sq = (1.0 / exp_term - 1.0) ** 2
        
        base_term = 1.0 / (B * exp_term - B) - A / B
        power_term = base_term ** ((C - 1.0) / C)
        
        sigma_prime = CompressionModel.sigma_prime_from_epsilon_na_harris(
            eps_na, e0, A, B, C
        )
        
        numerator = B * C * power_term
        denominator = (1.0 + e0) * np.exp(-eps_na) * e_inv_minus_1_sq * \
                     sigma_prime * np.log(10)
        
        return numerator / denominator


class PermeabilityModel:
    """
    Permeability relationship: e-lgk model.
    
    Implements Wang et al. Equations:
    - (9): e = e0 + Ck*log(k/k0)
    - (A1): k from e
    - (A3): k from natural strain
    """
    
    @staticmethod
    def k_from_e(e: float, e0: float, k0: float, Ck: float) -> float:
        """
        Hydraulic conductivity from void ratio.
        
        Wang et al. Equation (A1):
            k = k0 * 10^((e - e0) / Ck)
        
        Args:
            e: Current void ratio
            e0: Initial void ratio
            k0: Initial hydraulic conductivity [m/s]
            Ck: Permeability index
        
        Returns:
            Hydraulic conductivity [m/s]
        """
        return k0 * 10.0 ** ((e - e0) / Ck)
    
    @staticmethod
    def k_from_epsilon_na(eps_na: float, e0: float, k0: float, Ck: float) -> float:
        """
        Hydraulic conductivity directly from natural strain.
        
        Wang et al. Equation (A3):
            k = k0 * 10^(-(1+e0)(1-exp(-εNa)) / Ck)
        
        Args:
            eps_na: Natural strain
            e0: Initial void ratio
            k0: Initial hydraulic conductivity [m/s]
            Ck: Permeability index
        
        Returns:
            Hydraulic conductivity [m/s]
        """
        exponent = -(1.0 + e0) * (1.0 - np.exp(-eps_na)) / Ck
        return k0 * 10.0 ** exponent