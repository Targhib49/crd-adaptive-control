import pytest
import numpy as np
from consolidation_sim.core.materials import (
    SoilParameters,
    CompressionModel,
    PermeabilityModel
)


class TestSoilParameters:
    """Test SoilParameters validation."""
    
    def test_valid_soil_creation(self):
        """Should create valid soil parameters."""
        soil = SoilParameters(
            name='test_soil',
            e0=2.0,
            sigma0_Pa=1000.0,
            k0=2e-10,
            Cc=0.6,
            Ck=2.0,
            H0=0.02
        )
        assert soil.name == 'test_soil'
        assert soil.e0 == 2.0
        assert soil.gamma_w == 9810.0  # Default
    
    def test_from_kPa_conversion(self):
        """Should convert kPa to Pa correctly."""
        soil = SoilParameters.from_kPa(
            name='test',
            e0=2.0,
            sigma0_kPa=1.0,
            k0=2e-10,
            Cc=0.6,
            Ck=2.0,
            H0=0.02
        )
        assert soil.sigma0_Pa == 1000.0
    
    def test_invalid_e0(self):
        """Should reject unrealistic void ratio."""
        with pytest.raises(ValueError, match="Unrealistic void ratio"):
            SoilParameters(
                name='bad',
                e0=-0.5,
                sigma0_Pa=1000,
                k0=1e-10,
                Cc=0.5,
                Ck=1.0,
                H0=0.02
            )
    
    def test_invalid_permeability(self):
        """Should reject negative permeability."""
        with pytest.raises(ValueError, match="Permeability must be positive"):
            SoilParameters(
                name='bad',
                e0=2.0,
                sigma0_Pa=1000,
                k0=-1e-10,
                Cc=0.5,
                Ck=1.0,
                H0=0.02
            )
    
    def test_harris_without_parameters(self):
        """Should require Harris parameters when model is 'harris'."""
        with pytest.raises(ValueError, match="Harris function requires"):
            SoilParameters(
                name='bad',
                e0=2.0,
                sigma0_Pa=1000,
                k0=1e-10,
                Cc=0.5,
                Ck=1.0,
                H0=0.02,
                compression_model='harris'
            )


class TestCompressionModel:
    """Test compression relationships."""
    
    def test_e_from_epsilon_na_zero_strain(self):
        """At zero strain, e should equal e0."""
        e0 = 2.0
        eps_na = 0.0
        e = CompressionModel.e_from_epsilon_na(e0, eps_na)
        assert np.isclose(e, e0)
    
    def test_e_from_epsilon_na_compression(self):
        """Compression (positive strain) should decrease void ratio."""
        e0 = 2.0
        eps_na = 0.1
        e = CompressionModel.e_from_epsilon_na(e0, eps_na)
        assert e < e0
    
    def test_epsilon_na_from_e_inverse(self):
        """Should be inverse of e_from_epsilon_na."""
        e0 = 2.0
        eps_na_original = 0.15
        e = CompressionModel.e_from_epsilon_na(e0, eps_na_original)
        eps_na_recovered = CompressionModel.epsilon_na_from_e(e0, e)
        assert np.isclose(eps_na_recovered, eps_na_original)
    
    def test_sigma_prime_linear_zero_strain(self):
        """At e=e0, stress should equal sigma0."""
        e0 = 2.0
        e = 2.0
        sigma0_Pa = 1000.0
        Cc = 0.6
        sigma_prime = CompressionModel.sigma_prime_linear(e, e0, sigma0_Pa, Cc)
        assert np.isclose(sigma_prime, sigma0_Pa)
    
    def test_sigma_prime_linear_increases_with_compression(self):
        """Decreasing e should increase stress."""
        e0 = 2.0
        sigma0_Pa = 1000.0
        Cc = 0.6
        
        e1 = 1.9
        e2 = 1.7
        
        sigma1 = CompressionModel.sigma_prime_linear(e1, e0, sigma0_Pa, Cc)
        sigma2 = CompressionModel.sigma_prime_linear(e2, e0, sigma0_Pa, Cc)
        
        assert sigma2 > sigma1
    
    def test_mv_linear_positive(self):
        """mv should always be positive."""
        eps_na = 0.1
        e0 = 2.0
        sigma0_Pa = 1000.0
        Cc = 0.6
        
        mv = CompressionModel.mv_linear(eps_na, e0, sigma0_Pa, Cc)
        assert mv > 0


class TestPermeabilityModel:
    """Test permeability relationships."""
    
    def test_k_from_e_zero_strain(self):
        """At e=e0, k should equal k0."""
        e0 = 2.0
        e = 2.0
        k0 = 2e-10
        Ck = 2.0
        
        k = PermeabilityModel.k_from_e(e, e0, k0, Ck)
        assert np.isclose(k, k0)
    
    def test_k_decreases_with_compression(self):
        """Decreasing e should decrease k."""
        e0 = 2.0
        k0 = 2e-10
        Ck = 2.0
        
        e1 = 1.9
        e2 = 1.7
        
        k1 = PermeabilityModel.k_from_e(e1, e0, k0, Ck)
        k2 = PermeabilityModel.k_from_e(e2, e0, k0, Ck)
        
        assert k2 < k1
    
    def test_k_from_epsilon_na_zero_strain(self):
        """At zero strain, k should equal k0."""
        e0 = 2.0
        eps_na = 0.0
        k0 = 2e-10
        Ck = 2.0
        
        k = PermeabilityModel.k_from_epsilon_na(eps_na, e0, k0, Ck)
        assert np.isclose(k, k0)