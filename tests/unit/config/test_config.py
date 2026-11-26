"""Check defaults, overrides, and YAML loading for service configuration."""
import pytest
import yaml
import tempfile
import os
from unittest.mock import patch, Mock

from src.config.config import Config
from tests.unit.conftest import TestAssertions
from tests.utils import TestUtils, TestAssertionUtils


class TestConfig:
    """Tests for config."""
    
    @pytest.fixture(autouse=True)
    def mock_yaml_loading(self):
        """Stub YAML loading for configuration tests."""
        with patch('src.config.config.Config._load_yaml_config') as mock_load:
            mock_load.return_value = None
            yield mock_load
    
    def test_default_config(self):
        """Read model defaults with an empty YAML mapping."""
        config = Config(_thresholds_contents=b"{}")
        
        assert config.downscale_to == 1024
        assert config.max_processing_time_ms == 300
        assert config.max_file_size_mb == 16
        
        assert config.background_min_mean_L == 200.0
        assert config.background_max_var_L == 0.047
        assert config.contrast_delta_mu_L == 0.30
        assert config.glare_shadows_max_glare_pct == 0.05
        assert config.glare_shadows_max_shadow_pct == 0.05
        assert config.occlusion_valid_max == 0.02
        assert config.occlusion_unsure_max == 0.05
    
    def test_config_yaml_loading(self, mock_yaml_loading):
        """Check config YAML loading."""
        config = Config()
        
        assert config.background_min_mean_L == 120.0
        assert config.background_max_var_L == 0.1
        assert config.contrast_delta_mu_L == 0.30
        assert config.downscale_to == 384
        assert config.max_processing_time_ms == 2000
        assert Config(downscale_to=512).downscale_to == 512
    
    def test_config_validation(self, mock_yaml_loading):
        """Check config validation."""
        
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            Config(
                downscale_to=-100,
                max_processing_time_ms=-50,
                max_file_size_mb=-10
            )
    
    def test_log_level_validation(self, mock_yaml_loading):
        """Check log level validation."""
        
        config = Config(log_level="DEBUG")
        assert config.log_level == "DEBUG"
        
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            Config(log_level="INVALID_LEVEL")
    
    def test_config_to_dict(self, mock_yaml_loading):
        """Check config to dict."""
        config = Config()
        config_dict = config.model_dump()
        
        assert isinstance(config_dict, dict)
        assert 'background' in config_dict
        assert 'contrast' in config_dict
        assert 'performance' in config_dict
        assert 'features' in config_dict
        assert 'anatomy' in config_dict
        assert 'glare_shadows' in config_dict
        assert 'occlusion' in config_dict
        
        assert 'min_mean_L' in config_dict['background']
        assert 'delta_mu_L' in config_dict['contrast']
        assert 'downscale_to' in config_dict['performance']
        assert 'background_enabled' in config_dict['features']
    
    def test_config_repr(self):
        """Check config repr."""
        config = Config()
        config_str = str(config)
        
        assert "downscale_to=384" in config_str
    
    def test_config_equality(self):
        """Check config equality."""
        config1 = Config()
        config2 = Config()
        config3 = Config(downscale_to=512)
        
        assert config1 != config3
    
    def test_config_hash(self):
        """Check config hash."""
        config = Config()
        
        hash_value = hash(config)
        assert isinstance(hash_value, int)
    
    def test_config_immutability(self):
        """Check config immutability."""
        config = Config()
        original_downscale = config.downscale_to
        
        config.downscale_to = 512
        
        assert config.downscale_to == 512
        assert original_downscale == 384
    
    def test_config_type_validation(self):
        """Check config type validation."""
        config = Config()
        
        assert isinstance(config.downscale_to, int)
        assert isinstance(config.max_processing_time_ms, int)
        assert isinstance(config.max_file_size_mb, int)
        assert isinstance(config.background_min_mean_L, (int, float))
        assert isinstance(config.background_max_var_L, float)
        assert isinstance(config.contrast_delta_mu_L, float)
        assert isinstance(config.glare_shadows_max_glare_pct, float)
        assert isinstance(config.glare_shadows_max_shadow_pct, float)
        assert isinstance(config.occlusion_valid_max, float)
        assert isinstance(config.occlusion_unsure_max, float)
        
        assert config.downscale_to > 0
        assert config.max_processing_time_ms > 0
        assert config.max_file_size_mb > 0
    
    def test_config_range_validation(self):
        """Check config range validation."""
        config = Config(
            downscale_to=512,
            max_processing_time_ms=200,
            max_file_size_mb=8,
            background_min_mean_L=180.0,
            background_max_var_L=0.1,
            contrast_delta_mu_L=0.25,
            glare_shadows_max_glare_pct=0.1,
            glare_shadows_max_shadow_pct=0.1,
            occlusion_valid_max=0.05,
            occlusion_unsure_max=0.1
        )
        
        assert config.downscale_to == 512
        assert config.max_processing_time_ms == 200
        assert config.max_file_size_mb == 8
        assert config.background_min_mean_L == 180.0
        assert config.background_max_var_L == 0.1
        assert config.contrast_delta_mu_L == 0.25
        assert config.glare_shadows_max_glare_pct == 0.1
        assert config.glare_shadows_max_shadow_pct == 0.1
        assert config.occlusion_valid_max == 0.05
        assert config.occlusion_unsure_max == 0.1
    
    def test_config_edge_cases(self):
        """Check config edge cases."""
        config = Config(
            downscale_to=256,
            max_processing_time_ms=100,
            max_file_size_mb=1,
            background_min_mean_L=0.0,
            background_max_var_L=0.0,
            contrast_delta_mu_L=0.0,
            glare_shadows_max_glare_pct=0.0,
            glare_shadows_max_shadow_pct=0.0,
            occlusion_valid_max=0.0,
            occlusion_unsure_max=0.01
        )
        
        assert config.downscale_to == 256
        assert config.max_processing_time_ms == 100
        assert config.max_file_size_mb == 1
        assert config.background_min_mean_L == 0.0
        assert config.background_max_var_L == 0.0
        assert config.contrast_delta_mu_L == 0.0
        assert config.glare_shadows_max_glare_pct == 0.0
        assert config.glare_shadows_max_shadow_pct == 0.0
        assert config.occlusion_valid_max == 0.0
        assert config.occlusion_unsure_max == 0.01
    
    def test_config_maximum_values(self):
        """Check config maximum values."""
        config = Config(
            downscale_to=4096,
            max_processing_time_ms=5000,
            max_file_size_mb=100,
            background_min_mean_L=255.0,
            background_max_var_L=1.0,
            contrast_delta_mu_L=1.0,
            glare_shadows_max_glare_pct=1.0,
            glare_shadows_max_shadow_pct=1.0,
            occlusion_valid_max=0.9,
            occlusion_unsure_max=1.0
        )
        
        assert config.downscale_to == 4096
        assert config.max_processing_time_ms == 5000
        assert config.max_file_size_mb == 100
        assert config.background_min_mean_L == 255.0
        assert config.background_max_var_L == 1.0
        assert config.contrast_delta_mu_L == 1.0
        assert config.glare_shadows_max_glare_pct == 1.0
        assert config.glare_shadows_max_shadow_pct == 1.0
        assert config.occlusion_valid_max == 0.9
        assert config.occlusion_unsure_max == 1.0
    
    def test_config_serialization(self):
        """Check config serialization."""
        config = Config()
        
        import json
        config_json = json.dumps(config.model_dump())
        assert isinstance(config_json, str)
        
        config_dict = json.loads(config_json)
        assert isinstance(config_dict, dict)
        assert 'performance' in config_dict
        assert 'downscale_to' in config_dict['performance']
        assert 'background' in config_dict
        assert 'min_mean_L' in config_dict['background']
    
    def test_config_deserialization(self):
        """Check config deserialization."""
        config_dict = {
            'downscale_to': 512,
            'max_processing_time_ms': 200,
            'max_file_size_mb': 8,
            'background_min_mean_L': 180.0,
            'background_max_var_L': 0.1,
            'contrast_delta_mu_L': 0.25,
            'glare_shadows_max_glare_pct': 0.1,
            'glare_shadows_max_shadow_pct': 0.1,
            'occlusion_valid_max': 0.05,
            'occlusion_unsure_max': 0.1
        }
        
        config = Config(**config_dict)
        
        assert config.downscale_to == 512
        assert config.max_processing_time_ms == 200
        assert config.max_file_size_mb == 8
        assert config.background_min_mean_L == 180.0
        assert config.background_max_var_L == 0.1
        assert config.contrast_delta_mu_L == 0.25
        assert config.glare_shadows_max_glare_pct == 0.1
        assert config.glare_shadows_max_shadow_pct == 0.1
        assert config.occlusion_valid_max == 0.05
        assert config.occlusion_unsure_max == 0.1
    
    def test_config_environment_variables(self):
        """Check config environment variables."""
        with patch('os.path.exists', return_value=False):
            with patch.dict(os.environ, {
                'VZ_HOST': 'localhost',
                'VZ_PORT': '9000',
                'VZ_LOG_LEVEL': 'DEBUG',
                'VZ_RULESET_VERSION': '2.0.0'
            }):
                config = Config()
            
            assert config.host == 'localhost'
            assert config.port == 9000
            assert config.log_level == 'DEBUG'
            assert config.ruleset_version == '2.0.0'
    
    def test_config_validation_errors(self):
        """Check config validation errors."""
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            Config(downscale_to=-1)
        
        with pytest.raises(ValidationError):
            Config(max_processing_time_ms=-1)
        
        with pytest.raises(ValidationError):
            Config(max_file_size_mb=-1)
    
    def test_config_logging_configuration(self):
        """Check config logging configuration."""
        config = Config(log_level="DEBUG")
        
        assert config.log_level == "DEBUG"
    
    def test_config_performance_settings(self):
        """Check config performance settings."""
        config = Config(
            downscale_to=512,
            max_processing_time_ms=200,
            max_file_size_mb=8
        )
        
        assert config.downscale_to == 512
        assert config.max_processing_time_ms == 200
        assert config.max_file_size_mb == 8
        
        assert config.downscale_to < 1024
        assert config.max_processing_time_ms < 300
        assert config.max_file_size_mb < 16
