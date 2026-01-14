"""
Additional tests to improve coverage.

Add these to your existing test files or create new test_coverage.py
"""

import pytest
import numpy as np
from consolidation_sim.core.materials import SoilParameters
from consolidation_sim.core.physics import cv_from_epsilon_na_harris
from consolidation_sim.core.geometry import Mesh


# ============================================================
# Tests for Harris Model (physics.py - improve coverage)
# ============================================================

class TestHarrisModel:
    """Test Harris model for overconsolidated soils."""
    
    @pytest.fixture
    def kaolin_OC(self):
        """Overconsolidated kaolin with Harris parameters."""
        return SoilParameters.from_kPa(
            name='Kaolin OC',
            e0=1.377,
            sigma0_kPa=10.0,
            k0=7.15e-7,
            Cc=0.0,
            Ck=0.56,
            H0=0.02,
            compression_model='harris',
            harris_A=7.26e-1,
            harris_B=2.74e-2,
            harris_C=2.96
        )
    
    def test_cv_harris_positive(self, kaolin_OC):
        """Harris cv should always be positive."""
        cv = cv_from_epsilon_na_harris(0.1, kaolin_OC)
        assert cv > 0
    
    def test_cv_harris_changes_with_strain(self, kaolin_OC):
        """Harris cv should change with strain."""
        cv1 = cv_from_epsilon_na_harris(0.0, kaolin_OC)
        cv2 = cv_from_epsilon_na_harris(0.2, kaolin_OC)
        assert cv1 != cv2
    
    def test_cv_harris_requires_parameters(self):
        """Should raise error if Harris parameters missing."""
        # Error should be raised during initialization, not during cv calculation
        with pytest.raises(ValueError, match="Harris function requires A, B, C parameters"):
            soil = SoilParameters.from_kPa(
                name='Test',
                e0=1.5,
                sigma0_kPa=10.0,
                k0=1e-9,
                Cc=0.5,
                Ck=1.0,
                H0=0.02,
                compression_model='harris'  # But no harris_A, B, C!
            )


# ============================================================
# Tests for Geometry (improve coverage)
# ============================================================

class TestGeometryEdgeCases:
    """Test geometry edge cases."""
    
    def test_mesh_initialization_different_sizes(self):
        """Test mesh with different sizes."""
        for I in [10, 50, 100, 200]:
            mesh = Mesh(I=I)
            assert mesh.I == I
            assert mesh.N_nodes == I + 1
    
    def test_compute_spacing_zero_strain(self):
        """Zero strain should give uniform spacing."""
        mesh = Mesh(I=100)
        eps_na = np.zeros(101)
        dZ = mesh.compute_spacing_from_strain(eps_na)
        
        # Should be uniform: 1/I
        expected = 1.0 / 100
        assert np.allclose(dZ, expected, atol=1e-10)
    
    def test_compute_spacing_nonzero_strain(self):
        """Nonzero strain should give non-uniform spacing."""
        mesh = Mesh(I=100)
        eps_na = np.linspace(0, 0.2, 101)  # Linear strain gradient
        dZ = mesh.compute_spacing_from_strain(eps_na)
        
        # Spacing should not all be equal
        assert not np.allclose(dZ, dZ[0])
        
        # But sum should be close to 1 (total height)
        # Actually sum of dZ * exp(-eps) for normalized mesh
        assert len(dZ) == 100


# ============================================================
# Tests for Materials Edge Cases
# ============================================================

class TestMaterialsEdgeCases:
    """Test materials edge cases to improve coverage."""
    
    def test_invalid_void_ratio_raises(self):
        """Should reject unrealistic void ratios."""
        with pytest.raises(ValueError, match="Unrealistic void ratio"):
            SoilParameters(
                name='Bad',
                e0=-0.5,  # Negative!
                sigma0_Pa=10000,
                k0=1e-9,
                Cc=0.5,
                Ck=1.0,
                H0=0.02
            )
    
    def test_invalid_stress_raises(self):
        """Should reject negative stress."""
        with pytest.raises(ValueError, match="must be positive"):
            SoilParameters(
                name='Bad',
                e0=1.5,
                sigma0_Pa=-1000,  # Negative!
                k0=1e-9,
                Cc=0.5,
                Ck=1.0,
                H0=0.02
            )
    
    def test_invalid_permeability_raises(self):
        """Should reject negative permeability."""
        with pytest.raises(ValueError, match="Permeability must be positive"):
            SoilParameters(
                name='Bad',
                e0=1.5,
                sigma0_Pa=10000,
                k0=-1e-9,  # Negative!
                Cc=0.5,
                Ck=1.0,
                H0=0.02
            )
    
    def test_invalid_Cc_for_linear_model(self):
        """Linear model requires positive Cc."""
        with pytest.raises(ValueError, match="Compression index must be positive"):
            SoilParameters(
                name='Bad',
                e0=1.5,
                sigma0_Pa=10000,
                k0=1e-9,
                Cc=0.0,  # Zero Cc not allowed for linear
                Ck=1.0,
                H0=0.02,
                compression_model='linear'
            )
    
    def test_harris_model_allows_zero_Cc(self):
        """Harris model can have Cc=0."""
        soil = SoilParameters(
            name='Harris OK',
            e0=1.5,
            sigma0_Pa=10000,
            k0=1e-9,
            Cc=0.0,  # OK for Harris
            Ck=1.0,
            H0=0.02,
            compression_model='harris',
            harris_A=0.7,
            harris_B=0.03,
            harris_C=2.5
        )
        assert soil.Cc == 0.0
    
    def test_invalid_height_raises(self):
        """Should reject unrealistic height."""
        with pytest.raises(ValueError, match="Unrealistic specimen height"):
            SoilParameters(
                name='Bad',
                e0=1.5,
                sigma0_Pa=10000,
                k0=1e-9,
                Cc=0.5,
                Ck=1.0,
                H0=10.0  # 10 meters?! Too large
            )
    
    def test_to_dict_exports_all_fields(self):
        """to_dict should export all fields."""
        soil = SoilParameters.from_kPa(
            name='Test',
            e0=1.5,
            sigma0_kPa=10.0,
            k0=1e-9,
            Cc=0.5,
            Ck=1.0,
            H0=0.02
        )
        
        d = soil.to_dict()
        
        # Check all fields present
        assert 'name' in d
        assert 'e0' in d
        assert 'sigma0_Pa' in d
        assert 'sigma0_kPa' in d
        assert 'k0' in d
        assert 'Cc' in d
        assert 'Ck' in d
        assert 'H0' in d
        assert 'gamma_w' in d
        assert 'compression_model' in d


# ============================================================
# Tests for State Edge Cases
# ============================================================

class TestStateEdgeCases:
    """Test state edge cases."""
    
    def test_get_current_height(self):
        """Test height calculation."""
        from consolidation_sim.core.state import ConsolidationState
        
        state = ConsolidationState.initialize(N_nodes=101, I=100)
        state.alpha = 0.2
        
        H0 = 0.02
        height = state.get_current_height(H0)
        
        expected = H0 * (1.0 - state.alpha)
        assert np.isclose(height, expected)
    
    def test_get_current_height_fraction(self):
        """Test height fraction calculation."""
        from consolidation_sim.core.state import ConsolidationState
        
        state = ConsolidationState.initialize(N_nodes=101, I=100)
        state.alpha = 0.3
        
        eta = state.get_current_height_fraction(H0=0.02)
        
        expected = 1.0 - state.alpha
        assert np.isclose(eta, expected)