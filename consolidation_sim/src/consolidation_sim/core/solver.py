"""
Finite difference solver for CRD consolidation.

Implements Wang et al. (2024) Equations 32-40.
"""

import numpy as np


class FiniteDifferenceSolver:
    """
    Explicit finite difference method for Wang et al. governing equation.
    
    Solves Equation (8):
        ∂/∂ZE(1/β * ∂εNa/∂ZE) = DεNa/Dα
    
    With boundary conditions:
        - Top (drainage): 1/β * ∂εNa/∂ZE = 1 (Eq 27)
        - Bottom (undrained): ∂εNa/∂ZE = 0 (Eq 28)
    """
    
    def __init__(self, I: int = 101, delta_alpha: float = 1.0 / 3e6):
        """
        Initialize solver.
        
        Args:
            I: Number of intervals (101 nodes recommended)
            delta_alpha: Time step for normalized time α
        """
        self.I = I
        self.N_nodes = I + 1
        self.delta_alpha = delta_alpha
    
    def solve_first_step(self, eps_na: np.ndarray, dZ: np.ndarray,
                        beta_interfaces: np.ndarray) -> np.ndarray:
        """
        First time step with uniform initial spacing.
        
        Wang et al. Equations (32-34).
        
        Args:
            eps_na: Current strain at nodes, shape (N_nodes,)
            dZ: Node spacing (uniform), shape (I,)
            beta_interfaces: β at cell interfaces, shape (I,)
        
        Returns:
            Updated strain, shape (N_nodes,)
        """
        new_eps = eps_na.copy()
        da = self.delta_alpha
        dZ0 = dZ[0]  # Uniform spacing
        
        # Interior nodes (Wang Eq 32)
        for i in range(1, self.I):
            eps_ip1 = eps_na[i + 1]
            eps_i = eps_na[i]
            eps_im1 = eps_na[i - 1]
            
            beta_ip = beta_interfaces[i]
            beta_im = beta_interfaces[i - 1]
            
            term_plus = (eps_ip1 - eps_i) / (dZ0 * beta_ip)
            term_minus = (eps_i - eps_im1) / (dZ0 * beta_im)
            
            new_eps[i] = eps_i + (da / dZ0) * (term_plus - term_minus)
        
        # Top node (Wang Eq 33)
        i = self.I
        eps_I = eps_na[i]
        eps_Im1 = eps_na[i - 1]
        beta_I = beta_interfaces[-1]
        beta_Im1 = beta_interfaces[-2] if self.I > 1 else beta_I
        
        # Ghost node from boundary condition
        eps_ghost = eps_Im1 + 2.0 * beta_I * dZ0
        
        term1 = (eps_ghost - eps_I) / (beta_I * dZ0**2)
        term2 = (eps_I - eps_Im1) / (beta_Im1 * dZ0**2)
        
        new_eps[i] = eps_I + da * (term1 - term2)
        
        # Bottom node (Wang Eq 34)
        eps_0 = eps_na[0]
        eps_1 = eps_na[1]
        beta_0 = beta_interfaces[0]
        
        new_eps[0] = eps_0 + (2.0 * da / (dZ0**2 * beta_0)) * (eps_1 - eps_0)
        
        return new_eps
    
    def solve_step(self, eps_na: np.ndarray, dZ: np.ndarray,
                   beta_interfaces: np.ndarray) -> np.ndarray:
        """
        General time step with non-uniform spacing.
        
        Wang et al. Equations (37-39).
        
        Args:
            eps_na: Current strain at nodes, shape (N_nodes,)
            dZ: Node spacing (non-uniform), shape (I,)
            beta_interfaces: β at cell interfaces, shape (I,)
        
        Returns:
            Updated strain, shape (N_nodes,)
        """
        new_eps = eps_na.copy()
        da = self.delta_alpha
        
        # Interior nodes (Wang Eq 37)
        for i in range(1, self.I):
            dZ_ip1 = dZ[i]      # Spacing between i and i+1
            dZ_i = dZ[i - 1]    # Spacing between i-1 and i
            
            eps_ip1 = eps_na[i + 1]
            eps_i = eps_na[i]
            eps_im1 = eps_na[i - 1]
            
            beta_ip = beta_interfaces[i]
            beta_im = beta_interfaces[i - 1]
            
            term_plus = (eps_ip1 - eps_i) / (dZ_ip1 * beta_ip)
            term_minus = (eps_i - eps_im1) / (dZ_i * beta_im)
            
            new_eps[i] = eps_i + (2.0 * da / (dZ_ip1 + dZ_i)) * (term_plus - term_minus)
        
        # Top node (Wang Eq 38)
        i = self.I
        dZ_I = dZ[-1]
        eps_I = eps_na[i]
        eps_Im1 = eps_na[i - 1]
        beta_I = beta_interfaces[-1]
        beta_Im1 = beta_interfaces[-2] if self.I > 1 else beta_I
        
        # Ghost node
        eps_ghost = eps_Im1 + 2.0 * beta_I * dZ_I
        
        term1 = (eps_ghost - eps_I) / (beta_I * dZ_I**2)
        term2 = (eps_I - eps_Im1) / (beta_Im1 * dZ_I**2)
        
        new_eps[i] = eps_I + da * (term1 - term2)
        
        # Bottom node (Wang Eq 39)
        dZ_1 = dZ[0]
        eps_0 = eps_na[0]
        eps_1 = eps_na[1]
        beta_0 = beta_interfaces[0]
        
        new_eps[0] = eps_0 + (2.0 * da / (dZ_1**2 * beta_0)) * (eps_1 - eps_0)
        
        return new_eps