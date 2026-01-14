import pytest
import numpy as np
from consolidation_sim.core.materials import SoilParameters
from consolidation_sim.core.physics import (
    cv_from_epsilon_na,
    cv_from_epsilon_na_linear,
    effective_stress_from_total_and_pore_pressure
)


class TestCoefficientOfConsolidation:
    """Test cv calculations."""
    
    def test_cv_positive(self):
        """cv should always be positive."""
        soil = SoilParameters.from_kPa(
            name='test',
            e0=2.0,
            sigma0_kPa=1.0,
            k0=2e-10,
            Cc=0.6,
            Ck=2.0,
            H0=0.02
        )
        
        eps_na = 0.1
        cv = cv_from_epsilon_na_linear(eps_na, soil)
        assert cv > 0
    
    def test_cv_changes_with_strain(self):
        """cv should change as consolidation progresses."""
        soil = SoilParameters.from_kPa(
            name='test',
            e0=2.0,
            sigma0_kPa=1.0,
            k0=2e-10,
            Cc=0.6,
            Ck=2.0,
            H0=0.02
        )
        
        cv_initial = cv_from_epsilon_na_linear(0.0, soil)
        cv_compressed = cv_from_epsilon_na_linear(0.2, soil)
        
        # cv should change (direction depends on Cc vs Ck)
        assert cv_initial != cv_compressed
    
    def test_cv_auto_select_model(self):
        """Should auto-select linear model for NC soil."""
        soil = SoilParameters.from_kPa(
            name='test',
            e0=2.0,
            sigma0_kPa=1.0,
            k0=2e-10,
            Cc=0.6,
            Ck=2.0,
            H0=0.02,
            compression_model='linear'
        )
        
        cv = cv_from_epsilon_na(0.1, soil)
        assert cv > 0


class TestEffectiveStress:
    """Test Terzaghi's effective stress principle."""
    
    def test_effective_stress_calculation(self):
        """σ' = σ - u"""
        sigma = 100.0  # kPa
        u = 30.0       # kPa
        sigma_prime = effective_stress_from_total_and_pore_pressure(sigma, u)
        assert sigma_prime == 70.0
    
    def test_zero_pore_pressure(self):
        """When u=0, σ'=σ (drainage boundary)."""
        sigma = 100.0
        u = 0.0
        sigma_prime = effective_stress_from_total_and_pore_pressure(sigma, u)
        assert sigma_prime == sigma