"""
State management for consolidation simulation.

Tracks all time-dependent variables during simulation.
"""

from dataclasses import dataclass, field
from typing import List
import numpy as np
import pandas as pd


@dataclass
class ConsolidationState:
    """
    Complete state of the consolidation simulation.
    
    Spatial fields (arrays):
        eps_na: Natural strain at each node [N_nodes]
        dZ: Current normalized node spacing [I]
    
    Time tracking (scalars):
        alpha: Normalized time vt/H0 [-]
        time: Real time [s]
    
    History (lists for output):
        alpha_arr: Normalized time history
        time_arr: Real time history
        ub: Base pore pressure history [kPa]
        sigma_prime_top: Top effective stress history [kPa]
    """
    
    # Spatial fields
    eps_na: np.ndarray
    dZ: np.ndarray
    
    # Current time
    alpha: float = 0.0
    time: float = 0.0
    
    # History
    alpha_arr: List[float] = field(default_factory=list)
    time_arr: List[float] = field(default_factory=list)
    ub: List[float] = field(default_factory=list)
    sigma_prime_top: List[float] = field(default_factory=list)
    
    def __post_init__(self):
        """Don't auto-initialize - let initialize() handle it."""
        pass
    
    @classmethod
    def initialize(cls, N_nodes: int, I: int):
        """
        Create initial state (zero strain).
        
        Args:
            N_nodes: Number of nodes (I+1)
            I: Number of intervals
        
        Returns:
            ConsolidationState with zero strain and empty history
        """
        eps_na = np.zeros(N_nodes, dtype=float)
        dZ = np.ones(I, dtype=float) / I
        
        return cls(eps_na=eps_na, dZ=dZ)
    
    def update(self, new_eps_na: np.ndarray, new_dZ: np.ndarray):
        """
        Update state after a time step.
        
        Args:
            new_eps_na: Updated strain field
            new_dZ: Updated node spacing
        """
        self.eps_na = new_eps_na.copy()
        self.dZ = new_dZ.copy()
    
    def append_history(self, alpha: float, time: float, 
                      ub: float, sigma_prime_top: float):
        """
        Append current values to history.
        
        Args:
            alpha: Current normalized time
            time: Current real time [s]
            ub: Base pore pressure [kPa]
            sigma_prime_top: Top effective stress [kPa]
        """
        self.alpha = alpha
        self.time = time
        self.alpha_arr.append(alpha)
        self.time_arr.append(time)
        self.ub.append(ub)
        self.sigma_prime_top.append(sigma_prime_top)
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Export time history to pandas DataFrame.
        
        Returns:
            DataFrame with columns: time, alpha, ub, sigma_prime_top
        """
        return pd.DataFrame({
            'time': self.time_arr,
            'alpha': self.alpha_arr,
            'ub': self.ub,
            'sigma_prime_top': self.sigma_prime_top
        })
    
    def get_current_height_fraction(self, H0: float) -> float:
        """
        Get current specimen height as fraction of initial height.
        
        Wang et al. Equation (31): η = 1 - α
        
        Args:
            H0: Initial height [m]
        
        Returns:
            Ht/H0
        """
        return 1.0 - self.alpha
    
    def get_current_height(self, H0: float) -> float:
        """
        Get current specimen height.
        
        Args:
            H0: Initial height [m]
        
        Returns:
            Ht [m]
        """
        return H0 * (1.0 - self.alpha)