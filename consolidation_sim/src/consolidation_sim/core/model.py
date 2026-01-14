"""
Main CRD consolidation model.

Orchestrates:
- Materials (soil properties)
- Geometry (mesh)
- State (time evolution)
- Solver (finite difference)
- Physics (cv calculation)
"""

import numpy as np
from .materials import SoilParameters, CompressionModel
from .physics import cv_from_epsilon_na
from .geometry import Mesh
from .state import ConsolidationState
from .solver import FiniteDifferenceSolver


class CRDModel:
    """
    Constant Rate of Deformation consolidation model.
    
    Implements Wang et al. (2024) finite strain formulation with:
    - Natural strain as control variable (Eq 2)
    - Non-linear cv (Eq 12 for NC, Eq 13 for OC)
    - Moving drainage boundary
    - Explicit finite difference (Eq 32-40)
    
    Example:
        >>> soil = SoilParameters.from_kPa(
        ...     name='soft_clay',
        ...     e0=2.0, sigma0_kPa=1.0, k0=2e-10,
        ...     Cc=0.6, Ck=2.0, H0=0.02
        ... )
        >>> model = CRDModel(soil, I=101)
        >>> v = 2e-7  # m/s
        >>> for _ in range(10000):
        ...     model.step(v)
        >>> df = model.state.to_dataframe()
    """
    
    def __init__(self, soil: SoilParameters, I: int = 101, 
                 delta_alpha: float = 1.0 / 3e6):
        """
        Initialize CRD model.
        
        Args:
            soil: SoilParameters object with all properties
            I: Number of intervals (101 recommended, Wang et al.)
            delta_alpha: Time step for normalized time
        """
        self.soil = soil
        self.H0 = soil.H0
        
        # Components
        self.mesh = Mesh(I=I)
        self.solver = FiniteDifferenceSolver(I=I, delta_alpha=delta_alpha)
        self.state = ConsolidationState.initialize(N_nodes=self.mesh.N_nodes, I=I)
        
        # Time stepping
        self.delta_alpha = delta_alpha
        self.dt = None  # Will be computed based on v
        
        # Track if first step (uniform spacing)
        self._is_first_step = True
    
    def compute_cv_at_interfaces(self) -> np.ndarray:
        """
        Compute coefficient of consolidation at cell interfaces.
        
        Uses average of cv at adjacent nodes:
            cv_interface[i] = 0.5 * (cv[i] + cv[i+1])
        
        Returns:
            cv at interfaces, shape (I,) [m²/s]
        """
        cv_nodes = np.array([
            cv_from_epsilon_na(eps, self.soil) 
            for eps in self.state.eps_na
        ])
        
        cv_interfaces = 0.5 * (cv_nodes[:-1] + cv_nodes[1:])
        
        return cv_interfaces
    
    def compute_beta_interfaces(self, v: float, cv_interfaces: np.ndarray) -> np.ndarray:
        """
        Compute normalized deformation rate parameter β at interfaces.
        
        Wang et al. Equation (30):
            β = vH0 / cv
        
        Args:
            v: Deformation rate [m/s]
            cv_interfaces: cv at cell interfaces [m²/s]
        
        Returns:
            β at interfaces, shape (I,)
        """
        cv_safe = np.maximum(cv_interfaces, 1e-20)
        beta = (v * self.H0) / cv_safe
        return beta
    
    def compute_effective_stresses(self) -> tuple[np.ndarray, float, float]:
        """
        Compute effective stress at all nodes and base pore pressure.
        
        Returns:
            (sigma_prime_profile, sigma_prime_top, ub)
            - sigma_prime_profile: σ' at each node [kPa], shape (N_nodes,)
            - sigma_prime_top: σ' at drainage surface [kPa]
            - ub: Excess pore pressure at base [kPa]
        """
        # Compute σ' at each node from strain
        if self.soil.compression_model == 'linear':
            sigma_prime_Pa = np.array([
                CompressionModel.sigma_prime_from_epsilon_na_linear(
                    eps, self.soil.e0, self.soil.sigma0_Pa, self.soil.Cc
                )
                for eps in self.state.eps_na
            ])
        elif self.soil.compression_model == 'harris':
            sigma_prime_Pa = np.array([
                CompressionModel.sigma_prime_from_epsilon_na_harris(
                    eps, self.soil.e0, 
                    self.soil.harris_A, self.soil.harris_B, self.soil.harris_C
                )
                for eps in self.state.eps_na
            ])
        else:
            raise ValueError(f"Unknown compression model: {self.soil.compression_model}")
        
        # Convert to kPa
        sigma_prime_kPa = sigma_prime_Pa / 1000.0
        
        # At drainage boundary (top), u=0, so σ' = σ
        sigma_prime_top_kPa = sigma_prime_kPa[-1]
        
        # Base pore pressure: ub = σ_top - σ'_base
        sigma_prime_base_kPa = sigma_prime_kPa[0]
        ub_kPa = sigma_prime_top_kPa - sigma_prime_base_kPa
        
        return sigma_prime_kPa, sigma_prime_top_kPa, ub_kPa
    
    def step(self, v: float):
        """
        Advance one time step at deformation rate v.
        
        Wang et al. solution procedure:
        1. Compute cv at interfaces (Eq 12 or 13)
        2. Compute β parameter (Eq 30)
        3. Solve governing equation (Eq 32-39)
        4. Update node spacing (Eq 36/40)
        5. Update time and record history
        
        Args:
            v: Deformation rate [m/s]
        """
        if v <= 0:
            raise ValueError(f"Deformation rate must be positive: {v}")
        
        # Step 1: Compute cv
        cv_interfaces = self.compute_cv_at_interfaces()
        
        # Step 2: Compute β
        beta_interfaces = self.compute_beta_interfaces(v, cv_interfaces)
        
        # Step 3: Time step (Wang: dt = dα * H0 / v)
        self.dt = self.delta_alpha * self.H0 / v
        
        # Step 4: Solve finite difference
        if self._is_first_step:
            new_eps_na = self.solver.solve_first_step(
                self.state.eps_na, self.state.dZ, beta_interfaces
            )
            self._is_first_step = False
        else:
            new_eps_na = self.solver.solve_step(
                self.state.eps_na, self.state.dZ, beta_interfaces
            )
        
        # Step 5: Update node spacing
        new_dZ = self.mesh.compute_spacing_from_strain(new_eps_na)
        
        # Step 6: Update state
        self.state.update(new_eps_na, new_dZ)
        
        # Step 7: Update time
        new_alpha = self.state.alpha + self.delta_alpha
        new_time = self.state.time + self.dt
        
        # Step 8: Compute stresses and record
        _, sigma_prime_top, ub = self.compute_effective_stresses()
        self.state.append_history(new_alpha, new_time, ub, sigma_prime_top)
    
    def get_void_ratio_profile(self) -> np.ndarray:
        """
        Get current void ratio at all nodes.
        
        Returns:
            Void ratio profile, shape (N_nodes,)
        """
        return np.array([
            CompressionModel.e_from_epsilon_na(self.soil.e0, eps)
            for eps in self.state.eps_na
        ])
    
    def get_current_height(self) -> float:
        """
        Get current specimen height.
        
        Returns:
            Ht [m]
        """
        return self.state.get_current_height(self.H0)