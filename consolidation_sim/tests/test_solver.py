import pytest
import numpy as np
from consolidation_sim.core.solver import FiniteDifferenceSolver


class TestFiniteDifferenceSolver:
    """Test finite difference solver."""
    
    def test_initialization(self):
        """Should initialize solver."""
        solver = FiniteDifferenceSolver(I=100, delta_alpha=1e-6)
        assert solver.I == 100
        assert solver.N_nodes == 101
        assert solver.delta_alpha == 1e-6
    
    def test_solve_first_step_increases_strain(self):
        """First step should increase strain at top."""
        solver = FiniteDifferenceSolver(I=100, delta_alpha=1e-6)
        
        eps_na = np.zeros(101)
        dZ = np.ones(100) / 100
        beta = np.full(100, 0.1)
        
        new_eps = solver.solve_first_step(eps_na, dZ, beta)
        
        # Top node should have increased
        assert new_eps[-1] > eps_na[-1]
        # Bottom node should remain zero (undrained)
        assert np.isclose(new_eps[0], 0.0, atol=1e-10)
    
    def test_solve_step_preserves_bottom_boundary(self):
        """Bottom should remain undrained (∂ε/∂z = 0)."""
        solver = FiniteDifferenceSolver(I=100, delta_alpha=1e-6)
        
        eps_na = np.linspace(0, 0.01, 101)
        dZ = np.ones(100) / 100
        beta = np.full(100, 0.1)
        
        new_eps = solver.solve_step(eps_na, dZ, beta)
        
        # Gradient at bottom should be small
        gradient_bottom = (new_eps[1] - new_eps[0]) / dZ[0]
        assert abs(gradient_bottom) < 0.1