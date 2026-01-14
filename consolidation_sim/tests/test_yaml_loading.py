"""
Additional tests for YAML loading functionality.

Add these tests to your existing test_materials.py file.
"""

import pytest
from pathlib import Path
from consolidation_sim.core.materials import (
    SoilParameters, 
    load_soils_yaml,
    load_soil_from_dict
)


class TestYAMLLoading:
    """Test YAML database loading functionality."""
    
    def test_from_yaml_loads_soil(self, temp_yaml_file):
        """Should load soil from YAML file."""
        soil = SoilParameters.from_yaml('test_soil', temp_yaml_file)
        
        assert soil.name == 'Test Soil'
        assert soil.e0 == 1.5
        assert soil.sigma0_Pa == 20000.0  # Converted from kPa
        assert soil.k0 == 5.0e-10
        assert soil.Cc == 0.4
        assert soil.Ck == 1.5
        assert soil.H0 == 0.02
        assert soil.compression_model == 'linear'
    
    def test_from_yaml_loads_oc_soil(self, temp_yaml_file):
        """Should load overconsolidated soil with Harris parameters."""
        soil = SoilParameters.from_yaml('test_oc_soil', temp_yaml_file)
        
        assert soil.compression_model == 'harris'
        assert soil.harris_A == 0.7
        assert soil.harris_B == 0.03
        assert soil.harris_C == 2.5
    
    def test_from_yaml_missing_soil_raises(self, temp_yaml_file):
        """Should raise ValueError if soil not found in database."""
        with pytest.raises(ValueError, match="not found in database"):
            SoilParameters.from_yaml('nonexistent_soil', temp_yaml_file)
    
    def test_from_yaml_missing_file_raises(self):
        """Should raise FileNotFoundError if YAML file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            SoilParameters.from_yaml('test_soil', Path('/nonexistent/path.yaml'))
    
    def test_list_available_soils(self, temp_yaml_file):
        """Should list all soils in database."""
        soils = SoilParameters.list_available_soils(temp_yaml_file)
        
        assert 'test_soil' in soils
        assert 'test_oc_soil' in soils
        assert len(soils) == 2
    
    def test_list_available_soils_missing_file_returns_empty(self):
        """Should return empty list if YAML file doesn't exist."""
        soils = SoilParameters.list_available_soils(Path('/nonexistent/path.yaml'))
        assert soils == []


class TestFromDict:
    """Test dictionary-based soil creation."""
    
    def test_from_dict_with_sigma0_kPa(self):
        """Should convert sigma0_kPa to Pa."""
        params = {
            'name': 'Test Soil',
            'e0': 1.5,
            'sigma0_kPa': 10.0,
            'k0': 1e-9,
            'Cc': 0.5,
            'Ck': 1.0,
            'H0': 0.02
        }
        soil = SoilParameters.from_dict(params)
        
        assert soil.sigma0_Pa == 10000.0
        assert soil.name == 'Test Soil'
    
    def test_from_dict_with_sigma0_Pa(self):
        """Should accept sigma0_Pa directly."""
        params = {
            'name': 'Test Soil',
            'e0': 1.5,
            'sigma0_Pa': 15000.0,
            'k0': 1e-9,
            'Cc': 0.5,
            'Ck': 1.0,
            'H0': 0.02
        }
        soil = SoilParameters.from_dict(params)
        
        assert soil.sigma0_Pa == 15000.0
    
    def test_from_dict_with_sigma0_legacy(self):
        """Should accept 'sigma0' and rename to sigma0_Pa."""
        params = {
            'name': 'Test Soil',
            'e0': 1.5,
            'sigma0': 12000.0,
            'k0': 1e-9,
            'Cc': 0.5,
            'Ck': 1.0,
            'H0': 0.02
        }
        soil = SoilParameters.from_dict(params)
        
        assert soil.sigma0_Pa == 12000.0
    
    def test_from_dict_missing_sigma_raises(self):
        """Should raise if no stress parameter provided."""
        params = {
            'name': 'Test Soil',
            'e0': 1.5,
            'k0': 1e-9,
            'Cc': 0.5,
            'Ck': 1.0,
            'H0': 0.02
        }
        
        with pytest.raises(ValueError, match="Must provide either"):
            SoilParameters.from_dict(params)
    
    def test_from_dict_doesnt_modify_original(self):
        """Should not modify the original dictionary."""
        params = {
            'name': 'Test Soil',
            'e0': 1.5,
            'sigma0_kPa': 10.0,
            'k0': 1e-9,
            'Cc': 0.5,
            'Ck': 1.0,
            'H0': 0.02
        }
        original_params = params.copy()
        
        soil = SoilParameters.from_dict(params)
        
        assert params == original_params  # Should not be modified


class TestLoadSoilsYAML:
    """Test batch loading of soils from YAML."""
    
    def test_load_soils_yaml(self, temp_yaml_file):
        """Should load all soils from YAML file."""
        soils = load_soils_yaml(temp_yaml_file)
        
        assert 'test_soil' in soils
        assert 'test_oc_soil' in soils
        assert len(soils) == 2
        
        # Check that they're SoilParameters objects
        assert isinstance(soils['test_soil'], SoilParameters)
        assert isinstance(soils['test_oc_soil'], SoilParameters)
    
    def test_load_soils_yaml_missing_file_raises(self):
        """Should raise if YAML file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            load_soils_yaml(Path('/nonexistent/path.yaml'))
    
    def test_load_soil_from_dict_legacy(self):
        """Test legacy load_soil_from_dict function."""
        params = {
            'name': 'Test Soil',
            'e0': 1.5,
            'sigma0_kPa': 10.0,
            'k0': 1e-9,
            'Cc': 0.5,
            'Ck': 1.0,
            'H0': 0.02
        }
        
        soil = load_soil_from_dict(params)
        
        assert isinstance(soil, SoilParameters)
        assert soil.sigma0_Pa == 10000.0


class TestToDict:
    """Test exporting soil to dictionary."""
    
    def test_to_dict_exports_all_fields(self, bandung_clay):
        """Should export all soil properties."""
        soil_dict = bandung_clay.to_dict()
        
        assert 'name' in soil_dict
        assert 'e0' in soil_dict
        assert 'sigma0_kPa' in soil_dict
        assert 'sigma0_Pa' in soil_dict
        assert 'k0' in soil_dict
        assert 'Cc' in soil_dict
        assert 'Ck' in soil_dict
        assert 'H0' in soil_dict
        assert 'gamma_w' in soil_dict
        assert 'compression_model' in soil_dict
    
    def test_to_dict_includes_harris_params(self, kaolin_OC):
        """Should include Harris parameters for OC soils."""
        soil_dict = kaolin_OC.to_dict()
        
        assert soil_dict['harris_A'] is not None
        assert soil_dict['harris_B'] is not None
        assert soil_dict['harris_C'] is not None
    
    def test_to_dict_roundtrip(self, bandung_clay):
        """Should be able to recreate soil from exported dict."""
        soil_dict = bandung_clay.to_dict()
        
        # Remove sigma0_kPa (keep sigma0_Pa)
        soil_dict.pop('sigma0_kPa')
        
        new_soil = SoilParameters.from_dict(soil_dict)
        
        assert new_soil.name == bandung_clay.name
        assert new_soil.e0 == bandung_clay.e0
        assert new_soil.sigma0_Pa == bandung_clay.sigma0_Pa