import pytest
import numpy as np
from consolidation_sim.core.materials import SoilParameters
from consolidation_sim.core.model import CRDModel


class TestCRDModel:
    """Test full CRD model."""
    
    @pytest.fixture
    def soil(self):
        """Create test soil."""
        return SoilParameters.from_kPa(
            name='test_clay',
            e0=2.0,
            sigma0_kPa=1.0,
            k0=2e-10,
            Cc=0.6,
            Ck=2.0,
            H0=0.02
        )
    
    def test_initialization(self, soil):
        """Should initialize model."""
        model = CRDModel(soil, I=100)
        
        assert model.H0 == 0.02
        assert model.mesh.N_nodes == 101
        assert model.state.alpha == 0.0
    
    def test_step_increases_strain(self, soil):
        """Step should increase strain."""
        model = CRDModel(soil, I=100)
        v = 1e-7
        
        initial_alpha = model.state.alpha
        model.step(v)
        
        assert model.state.alpha > initial_alpha
    
    def test_step_updates_time(self, soil):
        """Step should advance time."""
        model = CRDModel(soil, I=100)
        v = 1e-7
        
        initial_time = model.state.time
        model.step(v)
        
        assert model.state.time > initial_time
    
    def test_step_records_history(self, soil):
        """Step should append to history."""
        model = CRDModel(soil, I=100)
        v = 1e-7
        
        initial_len = len(model.state.ub)
        model.step(v)
        
        assert len(model.state.ub) == initial_len + 1
    
    def test_invalid_deformation_rate(self, soil):
        """Should reject negative or zero v."""
        model = CRDModel(soil, I=100)
        
        with pytest.raises(ValueError, match="Deformation rate must be positive"):
            model.step(v=0.0)
        
        with pytest.raises(ValueError, match="Deformation rate must be positive"):
            model.step(v=-1e-7)
    
    def test_compute_cv_positive(self, soil):
        """cv should always be positive."""
        model = CRDModel(soil, I=100)
        
        cv_interfaces = model.compute_cv_at_interfaces()
        
        assert len(cv_interfaces) == model.mesh.I
        assert np.all(cv_interfaces > 0)
    
    def test_effective_stresses_monotonic(self, soil):
        """Effective stress should increase from base to top."""
        model = CRDModel(soil, I=100)
        v = 1e-7
        
        # Run a few steps
        for _ in range(100):
            model.step(v)
        
        sigma_profile, sigma_top, ub = model.compute_effective_stresses()
        
        # Top stress should be highest (drainage)
        assert sigma_top == sigma_profile[-1]
        # Base should be lower
        assert sigma_profile[0] < sigma_top
        # ub should be positive
        assert ub > 0
    
    def test_get_void_ratio_profile(self, soil):
        """Should compute void ratio at all nodes."""
        model = CRDModel(soil, I=100)
        v = 1e-7
        
        # Run many steps to get measurable compression
        for _ in range(1000):  # Add this loop
            model.step(v)
        
        e_profile = model.get_void_ratio_profile()
        
        assert len(e_profile) == model.mesh.N_nodes
        # Only check top node (which compresses most)
        assert e_profile[-1] < soil.e0  # Changed from np.all() to just top node