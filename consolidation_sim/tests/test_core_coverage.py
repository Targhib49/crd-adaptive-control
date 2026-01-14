"""
Quick tests to cover remaining gaps in core modules.
Add these to existing test files or use as standalone.
"""

import pytest
import numpy as np
from consolidation_sim.core.materials import SoilParameters, CompressionModel
from consolidation_sim.core.model import CRDModel
from consolidation_sim.core.geometry import Mesh


# ============================================================
# Materials - Cover remaining lines
# ============================================================

class TestMaterialsCoverage:
    """Cover remaining materials.py lines."""
    
    def test_harris_model_mv_calculation(self):
        """Test Harris mv calculation."""
        soil = SoilParameters.from_kPa(
            name='Harris Test',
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
        
        # Test mv calculation
        mv = CompressionModel.mv_harris(0.1, soil.e0, soil.harris_A, soil.harris_B, soil.harris_C)
        assert mv > 0
    
    def test_sigma_prime_harris_from_epsilon(self):
        """Test Harris stress from strain."""
        sigma = CompressionModel.sigma_prime_from_epsilon_na_harris(
            eps_na=0.1,
            e0=1.377,
            A=7.26e-1,
            B=2.74e-2,
            C=2.96
        )
        assert sigma > 0
    
    def test_sigma_prime_harris_from_e(self):
        """Test Harris stress from void ratio."""
        sigma = CompressionModel.sigma_prime_harris(
            e=1.2,
            A=7.26e-1,
            B=2.74e-2,
            C=2.96
        )
        assert sigma > 0


# ============================================================
# Model - Cover edge cases
# ============================================================

class TestModelCoverage:
    """Cover remaining model.py lines."""
    
    def test_get_current_height(self):
        """Test current height calculation."""
        soil = SoilParameters.from_kPa(
            name='Test',
            e0=1.5,
            sigma0_kPa=20.0,
            k0=5e-9,
            Cc=0.4,
            Ck=1.5,
            H0=0.02
        )
        model = CRDModel(soil, I=51)
        
        # Run a few steps
        for _ in range(100):
            model.step(1e-7)
        
        # Get height
        height = model.get_current_height()
        assert height < model.H0  # Should decrease
        assert height > 0


# ============================================================
# Geometry - Cover remaining lines
# ============================================================

class TestGeometryCoverage:
    """Cover remaining geometry.py lines."""
    
    def test_mesh_with_various_sizes(self):
        """Test mesh initialization with various sizes."""
        for I in [10, 20, 50, 100, 200]:
            mesh = Mesh(I=I)
            assert mesh.I == I
            assert mesh.N_nodes == I + 1
            
            # Test spacing calculation
            eps_na = np.linspace(0, 0.1, I + 1)
            dZ = mesh.compute_spacing_from_strain(eps_na)
            assert len(dZ) == I
            assert all(dZ > 0)
    
    def test_compute_spacing_with_large_strain(self):
        """Test spacing with large strain values."""
        mesh = Mesh(I=100)
        
        # Large strain gradient
        eps_na = np.linspace(0, 0.5, 101)
        dZ = mesh.compute_spacing_from_strain(eps_na)
        
        assert len(dZ) == 100
        assert all(dZ > 0)
        assert not np.any(np.isnan(dZ))