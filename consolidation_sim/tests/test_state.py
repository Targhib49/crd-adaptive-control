import pytest
import numpy as np
from consolidation_sim.core.state import ConsolidationState


class TestConsolidationState:
    """Test state management."""
    
    def test_initialize(self):
        """Should create zero-strain initial state."""
        state = ConsolidationState.initialize(N_nodes=101, I=100)
        
        assert len(state.eps_na) == 101
        assert len(state.dZ) == 100
        assert np.all(state.eps_na == 0)
        assert state.alpha == 0.0
        assert state.time == 0.0
        # History should be empty after initialization
        assert len(state.alpha_arr) == 0  # Changed from 1 to 0
        assert len(state.time_arr) == 0   # Changed from 1 to 0
        assert len(state.ub) == 0
        assert len(state.sigma_prime_top) == 0
    
    def test_update(self):
        """Should update spatial fields."""
        state = ConsolidationState.initialize(N_nodes=101, I=100)
        
        new_eps = np.linspace(0, 0.1, 101)
        new_dZ = np.full(100, 0.009)
        
        state.update(new_eps, new_dZ)
        
        assert np.array_equal(state.eps_na, new_eps)
        assert np.array_equal(state.dZ, new_dZ)
    
    def test_append_history(self):
        """Should append to history lists."""
        state = ConsolidationState.initialize(N_nodes=101, I=100)
        
        state.append_history(alpha=0.01, time=10.0, ub=5.0, sigma_prime_top=50.0)
        
        # After first append, length should be 1 (not 2)
        assert len(state.alpha_arr) == 1  # Changed from 2 to 1
        assert state.alpha_arr[-1] == 0.01
        assert state.ub[-1] == 5.0
    
    def test_to_dataframe(self):
        """Should export to DataFrame."""
        state = ConsolidationState.initialize(N_nodes=101, I=100)
        
        # Add initial state
        state.append_history(0.0, 0.0, 0.0, 1.0)
        state.append_history(0.01, 10.0, 5.0, 50.0)
        state.append_history(0.02, 20.0, 8.0, 60.0)
        
        df = state.to_dataframe()
        
        assert len(df) == 3  # 3 rows
        assert list(df.columns) == ['time', 'alpha', 'ub', 'sigma_prime_top']
    
    def test_get_current_height_fraction(self):
        """Should compute η = 1 - α."""
        state = ConsolidationState.initialize(N_nodes=101, I=100)
        state.alpha = 0.15
        
        eta = state.get_current_height_fraction(H0=0.02)
        assert np.isclose(eta, 0.85)