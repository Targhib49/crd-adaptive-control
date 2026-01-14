"""
Core consolidation simulation modules.

This package contains the core components of the CRD consolidation simulator:
- materials: Soil properties and constitutive models
- physics: Physics calculations (cv, effective stress, etc.)
- geometry: Mesh management
- state: State management and history tracking
- solver: Finite difference solver
- model: Main CRDModel orchestrator
"""

from .materials import (
    SoilParameters,
    CompressionModel,
    PermeabilityModel,
    load_soils_yaml,
    load_soil_from_dict,
)

from .physics import (
    cv_from_epsilon_na,
    cv_from_epsilon_na_linear,
    cv_from_epsilon_na_harris,
    effective_stress_from_total_and_pore_pressure,
)

from .geometry import Mesh

from .state import ConsolidationState

from .solver import FiniteDifferenceSolver

from .model import CRDModel


__all__ = [
    # Materials
    "SoilParameters",
    "CompressionModel",
    "PermeabilityModel",
    "load_soils_yaml",
    "load_soil_from_dict",
    # Physics
    "cv_from_epsilon_na",
    "cv_from_epsilon_na_linear",
    "cv_from_epsilon_na_harris",
    "effective_stress_from_total_and_pore_pressure",
    # Geometry
    "Mesh",
    # State
    "ConsolidationState",
    # Solver
    "FiniteDifferenceSolver",
    # Model
    "CRDModel",
]