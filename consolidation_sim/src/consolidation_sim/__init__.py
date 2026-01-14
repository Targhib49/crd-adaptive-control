"""Consolidation Simulator"""
__version__ = "0.1.0"

# Core classes
from .core.model import CRDModel
from .core.materials import SoilParameters
from .core.state import ConsolidationState
from .core.solver import FiniteDifferenceSolver
from .core.geometry import Mesh
from .core.physics import cv_from_epsilon_na

from .analysis.baseline import (
    run_baseline_sweep,
    analyze_baseline_results,
    BaselineResult,
)

__all__ = [
    # Core
    "CRDModel",
    "SoilParameters", 
    "ConsolidationState",
    "FiniteDifferenceSolver",
    "Mesh",
    "cv_from_epsilon_na",
    # Analysis
    "run_baseline_sweep",
    "analyze_baseline_results",
    "BaselineResult",
]