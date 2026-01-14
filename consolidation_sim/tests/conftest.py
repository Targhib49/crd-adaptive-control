"""
Shared fixtures for all tests.

This file contains pytest fixtures that can be used across all test files.
"""

import pytest
from pathlib import Path
from consolidation_sim.core.materials import SoilParameters


@pytest.fixture
def bandung_clay():
    """
    Bandung clay soil (your primary research soil).
    
    Returns:
        SoilParameters: Bandung clay with your actual research parameters
    """
    return SoilParameters.from_kPa(
        name='Bandung Clay',
        e0=1.84,
        sigma0_kPa=10.0,
        k0=3.93e-9,
        Cc=0.55,
        Ck=0.41,
        H0=0.02,
        compression_model='linear'
    )


@pytest.fixture
def soft_clay():
    """
    Soft clay for parametric tests (higher void ratio, lower stiffness).
    
    Returns:
        SoilParameters: Soft clay parameters
    """
    return SoilParameters.from_kPa(
        name='Soft Clay',
        e0=2.0,
        sigma0_kPa=10.0,
        k0=2e-10,
        Cc=0.6,
        Ck=2.0,
        H0=0.02,
        compression_model='linear'
    )


@pytest.fixture
def medium_clay():
    """
    Medium clay for parametric tests.
    
    Returns:
        SoilParameters: Medium clay parameters
    """
    return SoilParameters.from_kPa(
        name='Medium Clay',
        e0=1.5,
        sigma0_kPa=20.0,
        k0=5.0e-10,
        Cc=0.4,
        Ck=1.5,
        H0=0.02,
        compression_model='linear'
    )


@pytest.fixture
def stiff_clay():
    """
    Stiff clay for parametric tests (lower void ratio, higher stiffness).
    
    Returns:
        SoilParameters: Stiff clay parameters
    """
    return SoilParameters.from_kPa(
        name='Stiff Clay',
        e0=1.0,
        sigma0_kPa=50.0,
        k0=1.0e-9,
        Cc=0.3,
        Ck=1.0,
        H0=0.02,
        compression_model='linear'
    )


@pytest.fixture
def kaolin_OC():
    """
    Overconsolidated kaolin with Harris model (from Wang et al. 2024).
    
    Returns:
        SoilParameters: Kaolin OC with Harris function parameters
    """
    return SoilParameters.from_kPa(
        name='Kaolin (Overconsolidated)',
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


@pytest.fixture
def temp_yaml_file(tmp_path):
    """
    Create temporary YAML file for testing YAML loading.
    
    Args:
        tmp_path: pytest's temporary directory fixture
        
    Returns:
        Path: Path to temporary YAML file
    """
    yaml_content = """soils:
  test_soil:
    name: Test Soil
    e0: 1.5
    sigma0_kPa: 20.0
    k0: 5.0e-10
    Cc: 0.4
    Ck: 1.5
    H0: 0.02
    compression_model: linear
    
  test_oc_soil:
    name: Test OC Soil
    e0: 1.3
    sigma0_kPa: 15.0
    k0: 1.0e-9
    Cc: 0.0
    Ck: 1.0
    H0: 0.02
    compression_model: harris
    harris_A: 0.7
    harris_B: 0.03
    harris_C: 2.5
"""
    yaml_file = tmp_path / "test_soils.yaml"
    yaml_file.write_text(yaml_content)
    return yaml_file


@pytest.fixture
def sample_simulation_config(tmp_path):
    """
    Create sample simulation configuration YAML.
    
    Args:
        tmp_path: pytest's temporary directory fixture
        
    Returns:
        Path: Path to temporary config file
    """
    config_content = """
simulation:
  I: 100
  delta_alpha: 1.0e-6
  target_strain: 0.4
  
solver:
  max_iterations: 10000
  tolerance: 1.0e-6
  
output:
  save_trajectory: true
  save_interval: 100
"""
    config_file = tmp_path / "test_config.yaml"
    config_file.write_text(config_content)
    return config_file