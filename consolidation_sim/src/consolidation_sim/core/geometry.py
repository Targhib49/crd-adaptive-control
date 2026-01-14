"""
Geometric calculations for finite difference mesh.

Implements:
- Node generation
- Spacing updates based on strain (Wang et al. Eq 36, 40)
"""

import numpy as np


class Mesh:
    """
    1D finite difference mesh for consolidation.
    
    Attributes:
        I: Number of intervals (I+1 nodes)
        N_nodes: Total number of nodes (I+1)
        dZE0: Initial normalized spacing (1/I)
    """
    
    def __init__(self, I: int = 101):
        """
        Initialize uniform mesh.
        
        Args:
            I: Number of intervals (101 recommended by Wang et al.)
        """
        if I < 10:
            raise ValueError(f"Too few intervals: {I}. Minimum 10 recommended.")
        
        self.I = I
        self.N_nodes = I + 1
        self.dZE0 = 1.0 / I
    
    def get_initial_coordinates(self) -> np.ndarray:
        """
        Get initial normalized coordinates ZE ∈ [0, 1].
        
        Returns:
            Array of shape (N_nodes,) with uniform spacing
        """
        return np.linspace(0, 1, self.N_nodes)
    
    def compute_spacing_from_strain(self, eps_na: np.ndarray) -> np.ndarray:
        """
        Update node spacing based on natural strain distribution.
        
        Wang et al. Equation (36) and (40):
            ΔZ_i = exp(-0.5 * (εNa[i-1] + εNa[i])) * ΔZE0
        
        Args:
            eps_na: Natural strain at each node, shape (N_nodes,)
        
        Returns:
            Node spacing between i-1 and i, shape (I,)
        """
        if len(eps_na) != self.N_nodes:
            raise ValueError(f"Expected {self.N_nodes} strain values, got {len(eps_na)}")
        
        # Average strain at cell interfaces
        eps_na_avg = 0.5 * (eps_na[:-1] + eps_na[1:])
        
        # Wang Equation (36)
        dZ = np.exp(-eps_na_avg) * self.dZE0
        
        return dZ
    
    def get_node_positions(self, dZ: np.ndarray) -> np.ndarray:
        """
        Get absolute node positions from spacing.
        
        Args:
            dZ: Node spacing, shape (I,)
        
        Returns:
            Node positions ZE, shape (N_nodes,)
        """
        positions = np.zeros(self.N_nodes)
        positions[1:] = np.cumsum(dZ)
        return positions