"""Check valid and invalid settings for thresholds and service options."""
import pytest
from pydantic import ValidationError

from src.config.config import (
    BackgroundConfig,
    ContrastConfig,
    GlareShadowsConfig,
    OcclusionConfig,
    AnatomyConfig,
    FeaturesConfig,
    PerformanceConfig
)


class TestBackgroundConfigValidation:
    """Tests for background config validation."""
    
    def test_valid_background_config(self):
        """Check valid background config."""
        config = BackgroundConfig(
            min_mean_L=200.0,
            max_var_L=0.047,
            max_uniformity_mse=0.2
        )
        assert config.min_mean_L == 200.0
        assert config.max_var_L == 0.047
        assert config.max_uniformity_mse == 0.2
    
    def test_min_mean_L_range_validation(self):
        """Check the accepted range for minimum mean lightness."""
        config = BackgroundConfig(min_mean_L=0.0)
        assert config.min_mean_L == 0.0
        
        config = BackgroundConfig(min_mean_L=255.0)
        assert config.min_mean_L == 255.0
        
        config = BackgroundConfig(min_mean_L=128.5)
        assert config.min_mean_L == 128.5
        
        with pytest.raises(ValidationError) as exc_info:
            BackgroundConfig(min_mean_L=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            BackgroundConfig(min_mean_L=255.1)
        assert "less than or equal to 255" in str(exc_info.value)
    
    def test_max_var_L_range_validation(self):
        """Check max var l range validation."""
        config = BackgroundConfig(max_var_L=0.0)
        assert config.max_var_L == 0.0
        
        config = BackgroundConfig(max_var_L=1.0)
        assert config.max_var_L == 1.0
        
        config = BackgroundConfig(max_var_L=0.5)
        assert config.max_var_L == 0.5
        
        with pytest.raises(ValidationError) as exc_info:
            BackgroundConfig(max_var_L=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            BackgroundConfig(max_var_L=1.1)
        assert "less than or equal to 1" in str(exc_info.value)
    
    def test_max_uniformity_mse_range_validation(self):
        """Check max uniformity MSE range validation."""
        config = BackgroundConfig(max_uniformity_mse=0.0)
        assert config.max_uniformity_mse == 0.0
        
        config = BackgroundConfig(max_uniformity_mse=1.0)
        assert config.max_uniformity_mse == 1.0
        
        with pytest.raises(ValidationError) as exc_info:
            BackgroundConfig(max_uniformity_mse=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            BackgroundConfig(max_uniformity_mse=1.1)
        assert "less than or equal to 1" in str(exc_info.value)
    
    def test_assignment_validation(self):
        """Check assignment validation."""
        config = BackgroundConfig()
        
        config.min_mean_L = 100.0
        assert config.min_mean_L == 100.0
        
        with pytest.raises(ValidationError) as exc_info:
            config.min_mean_L = -1.0
        assert "greater than or equal to 0" in str(exc_info.value)


class TestContrastConfigValidation:
    """Tests for contrast config validation."""
    
    def test_valid_contrast_config(self):
        """Check valid contrast config."""
        config = ContrastConfig(delta_mu_L=0.30)
        assert config.delta_mu_L == 0.30
    
    def test_delta_mu_L_range_validation(self):
        """Check delta mu l range validation."""
        config = ContrastConfig(delta_mu_L=0.0)
        assert config.delta_mu_L == 0.0
        
        config = ContrastConfig(delta_mu_L=1.0)
        assert config.delta_mu_L == 1.0
        
        config = ContrastConfig(delta_mu_L=0.5)
        assert config.delta_mu_L == 0.5
        
        with pytest.raises(ValidationError) as exc_info:
            ContrastConfig(delta_mu_L=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            ContrastConfig(delta_mu_L=1.1)
        assert "less than or equal to 1" in str(exc_info.value)
    
    def test_assignment_validation(self):
        """Check assignment validation."""
        config = ContrastConfig()
        
        config.delta_mu_L = 0.25
        assert config.delta_mu_L == 0.25
        
        with pytest.raises(ValidationError):
            config.delta_mu_L = 1.5


class TestGlareShadowsConfigValidation:
    """Tests for glare shadows config validation."""
    
    def test_valid_glare_shadows_config(self):
        """Check valid glare shadows config."""
        config = GlareShadowsConfig(
            max_glare_pct=0.05,
            max_shadow_pct=0.05
        )
        assert config.max_glare_pct == 0.05
        assert config.max_shadow_pct == 0.05
    
    def test_max_glare_pct_range_validation(self):
        """Check max glare pct range validation."""
        config = GlareShadowsConfig(max_glare_pct=0.0)
        assert config.max_glare_pct == 0.0
        
        config = GlareShadowsConfig(max_glare_pct=1.0)
        assert config.max_glare_pct == 1.0
        
        with pytest.raises(ValidationError) as exc_info:
            GlareShadowsConfig(max_glare_pct=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            GlareShadowsConfig(max_glare_pct=1.1)
        assert "less than or equal to 1" in str(exc_info.value)
    
    def test_max_shadow_pct_range_validation(self):
        """Check max shadow pct range validation."""
        config = GlareShadowsConfig(max_shadow_pct=0.0)
        assert config.max_shadow_pct == 0.0
        
        config = GlareShadowsConfig(max_shadow_pct=1.0)
        assert config.max_shadow_pct == 1.0
        
        with pytest.raises(ValidationError) as exc_info:
            GlareShadowsConfig(max_shadow_pct=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            GlareShadowsConfig(max_shadow_pct=1.1)
        assert "less than or equal to 1" in str(exc_info.value)
    
    def test_assignment_validation(self):
        """Check assignment validation."""
        config = GlareShadowsConfig()
        
        config.max_glare_pct = 0.1
        config.max_shadow_pct = 0.1
        assert config.max_glare_pct == 0.1
        assert config.max_shadow_pct == 0.1
        
        with pytest.raises(ValidationError):
            config.max_glare_pct = 1.5


class TestOcclusionConfigValidation:
    """Tests for occlusion config validation."""
    
    def test_valid_occlusion_config(self):
        """Check valid occlusion config."""
        config = OcclusionConfig(
            valid_max=0.02,
            unsure_max=0.05,
            min_component_area_ratio=0.01,
            edge_ignore_ratio=0.1
        )
        assert config.valid_max == 0.02
        assert config.unsure_max == 0.05
        assert config.min_component_area_ratio == 0.01
        assert config.edge_ignore_ratio == 0.1
    
    def test_valid_max_range_validation(self):
        """Check valid max range validation."""
        config = OcclusionConfig(valid_max=0.0)
        assert config.valid_max == 0.0
        
        config = OcclusionConfig(valid_max=0.9, unsure_max=1.0)
        assert config.valid_max == 0.9
        
        with pytest.raises(ValidationError) as exc_info:
            OcclusionConfig(valid_max=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            OcclusionConfig(valid_max=1.1, unsure_max=1.2)
        assert "less than or equal to 1" in str(exc_info.value)
    
    def test_unsure_max_range_validation(self):
        """Check unsure max range validation."""
        config = OcclusionConfig(valid_max=0.01, unsure_max=0.02)
        assert config.unsure_max == 0.02
        
        config = OcclusionConfig(valid_max=0.01, unsure_max=0.99)
        assert config.unsure_max == 0.99
        
        with pytest.raises(ValidationError) as exc_info:
            OcclusionConfig(valid_max=0.01, unsure_max=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            OcclusionConfig(valid_max=0.01, unsure_max=1.1)
        assert "less than or equal to 1" in str(exc_info.value)
    
    def test_unsure_max_greater_than_valid_max_validation(self):
        """Check that the Unsure cutoff is greater than the Valid cutoff."""
        config = OcclusionConfig(valid_max=0.02, unsure_max=0.05)
        assert config.valid_max == 0.02
        assert config.unsure_max == 0.05
        
        with pytest.raises(ValidationError) as exc_info:
            OcclusionConfig(valid_max=0.05, unsure_max=0.05)
        assert "unsure_max must be greater than valid_max" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            OcclusionConfig(valid_max=0.05, unsure_max=0.02)
        assert "unsure_max must be greater than valid_max" in str(exc_info.value)
    
    def test_min_component_area_ratio_range_validation(self):
        """Check min component area ratio range validation."""
        config = OcclusionConfig(min_component_area_ratio=0.0)
        assert config.min_component_area_ratio == 0.0
        
        config = OcclusionConfig(min_component_area_ratio=1.0)
        assert config.min_component_area_ratio == 1.0
        
        with pytest.raises(ValidationError) as exc_info:
            OcclusionConfig(min_component_area_ratio=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            OcclusionConfig(min_component_area_ratio=1.1)
        assert "less than or equal to 1" in str(exc_info.value)
    
    def test_edge_ignore_ratio_range_validation(self):
        """Check edge ignore ratio range validation."""
        config = OcclusionConfig(edge_ignore_ratio=0.0)
        assert config.edge_ignore_ratio == 0.0
        
        config = OcclusionConfig(edge_ignore_ratio=1.0)
        assert config.edge_ignore_ratio == 1.0
        
        with pytest.raises(ValidationError) as exc_info:
            OcclusionConfig(edge_ignore_ratio=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            OcclusionConfig(edge_ignore_ratio=1.1)
        assert "less than or equal to 1" in str(exc_info.value)
    
    def test_assignment_validation(self):
        """Check assignment validation."""
        config = OcclusionConfig(valid_max=0.02, unsure_max=0.05)
        
        config.valid_max = 0.01
        config.unsure_max = 0.03
        assert config.valid_max == 0.01
        assert config.unsure_max == 0.03
        
        with pytest.raises(ValidationError):
            config.unsure_max = 0.005


class TestAnatomyConfigValidation:
    """Tests for anatomy config validation."""
    
    def test_valid_anatomy_config(self):
        """Check valid anatomy config."""
        config = AnatomyConfig(
            min_pose_confidence=0.5,
            min_hand_confidence=0.7,
            max_hands_count=2
        )
        assert config.min_pose_confidence == 0.5
        assert config.min_hand_confidence == 0.7
        assert config.max_hands_count == 2
    
    def test_min_pose_confidence_range_validation(self):
        """Check min pose confidence range validation."""
        config = AnatomyConfig(min_pose_confidence=0.0)
        assert config.min_pose_confidence == 0.0
        
        config = AnatomyConfig(min_pose_confidence=1.0)
        assert config.min_pose_confidence == 1.0
        
        with pytest.raises(ValidationError) as exc_info:
            AnatomyConfig(min_pose_confidence=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            AnatomyConfig(min_pose_confidence=1.1)
        assert "less than or equal to 1" in str(exc_info.value)
    
    def test_min_hand_confidence_range_validation(self):
        """Check min hand confidence range validation."""
        config = AnatomyConfig(min_hand_confidence=0.0)
        assert config.min_hand_confidence == 0.0
        
        config = AnatomyConfig(min_hand_confidence=1.0)
        assert config.min_hand_confidence == 1.0
        
        with pytest.raises(ValidationError) as exc_info:
            AnatomyConfig(min_hand_confidence=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            AnatomyConfig(min_hand_confidence=1.1)
        assert "less than or equal to 1" in str(exc_info.value)
    
    def test_max_hands_count_range_validation(self):
        """Check max hands count range validation."""
        config = AnatomyConfig(max_hands_count=0)
        assert config.max_hands_count == 0
        
        config = AnatomyConfig(max_hands_count=10)
        assert config.max_hands_count == 10
        
        with pytest.raises(ValidationError) as exc_info:
            AnatomyConfig(max_hands_count=-1)
        assert "greater than or equal to 0" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            AnatomyConfig(max_hands_count=11)
        assert "less than or equal to 10" in str(exc_info.value)
    
    def test_assignment_validation(self):
        """Check assignment validation."""
        config = AnatomyConfig()
        
        config.min_pose_confidence = 0.8
        config.min_hand_confidence = 0.9
        config.max_hands_count = 1
        assert config.min_pose_confidence == 0.8
        assert config.min_hand_confidence == 0.9
        assert config.max_hands_count == 1
        
        with pytest.raises(ValidationError):
            config.max_hands_count = 15


class TestFeaturesConfigValidation:
    """Tests for features config validation."""
    
    def test_valid_features_config(self):
        """Check valid features config."""
        config = FeaturesConfig(
            background_enabled=True,
            contrast_enabled=True,
            glare_shadows_enabled=True,
            occlusion_enabled=True,
            anatomy_enabled=True,
            anatomy_strict=False,
            deep_enabled=False,
            vlm_enabled=False,
            artifacts_enabled=False
        )
        assert config.background_enabled is True
        assert config.contrast_enabled is True
        assert config.glare_shadows_enabled is True
        assert config.occlusion_enabled is True
        assert config.anatomy_enabled is True
        assert config.anatomy_strict is False
        assert config.deep_enabled is False
        assert config.vlm_enabled is False
        assert config.artifacts_enabled is False
    
    def test_boolean_validation(self):
        """Check boolean validation."""
        config = FeaturesConfig(background_enabled=True)
        assert config.background_enabled is True
        
        config = FeaturesConfig(background_enabled=False)
        assert config.background_enabled is False
        
        config = FeaturesConfig(background_enabled="true")
        assert config.background_enabled is True
        
        config = FeaturesConfig(background_enabled="false")
        assert config.background_enabled is False
    
    def test_assignment_validation(self):
        """Check assignment validation."""
        config = FeaturesConfig()
        
        config.background_enabled = True
        config.anatomy_strict = True
        assert config.background_enabled is True
        assert config.anatomy_strict is True
        
        config.background_enabled = "yes"
        assert config.background_enabled is True


class TestPerformanceConfigValidation:
    """Tests for performance config validation."""
    
    def test_valid_performance_config(self):
        """Check valid performance config."""
        config = PerformanceConfig(
            max_file_size_mb=16,
            downscale_to=1024,
            max_processing_time_ms=300
        )
        assert config.max_file_size_mb == 16
        assert config.downscale_to == 1024
        assert config.max_processing_time_ms == 300
    
    def test_max_file_size_mb_range_validation(self):
        """Check max file size MB range validation."""
        config = PerformanceConfig(max_file_size_mb=1)
        assert config.max_file_size_mb == 1
        
        config = PerformanceConfig(max_file_size_mb=100)
        assert config.max_file_size_mb == 100
        
        config = PerformanceConfig(max_file_size_mb=50)
        assert config.max_file_size_mb == 50
        
        with pytest.raises(ValidationError) as exc_info:
            PerformanceConfig(max_file_size_mb=0)
        assert "greater than or equal to 1" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            PerformanceConfig(max_file_size_mb=101)
        assert "less than or equal to 100" in str(exc_info.value)
    
    def test_downscale_to_range_validation(self):
        """Check downscale to range validation."""
        config = PerformanceConfig(downscale_to=256)
        assert config.downscale_to == 256
        
        config = PerformanceConfig(downscale_to=4096)
        assert config.downscale_to == 4096
        
        config = PerformanceConfig(downscale_to=1024)
        assert config.downscale_to == 1024
        
        with pytest.raises(ValidationError) as exc_info:
            PerformanceConfig(downscale_to=255)
        assert "greater than or equal to 256" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            PerformanceConfig(downscale_to=4097)
        assert "less than or equal to 4096" in str(exc_info.value)
    
    def test_max_processing_time_ms_range_validation(self):
        """Check max processing time ms range validation."""
        config = PerformanceConfig(max_processing_time_ms=100)
        assert config.max_processing_time_ms == 100
        
        config = PerformanceConfig(max_processing_time_ms=5000)
        assert config.max_processing_time_ms == 5000
        
        config = PerformanceConfig(max_processing_time_ms=1000)
        assert config.max_processing_time_ms == 1000
        
        with pytest.raises(ValidationError) as exc_info:
            PerformanceConfig(max_processing_time_ms=99)
        assert "greater than or equal to 100" in str(exc_info.value)
        
        with pytest.raises(ValidationError) as exc_info:
            PerformanceConfig(max_processing_time_ms=5001)
        assert "less than or equal to 5000" in str(exc_info.value)
    
    def test_assignment_validation(self):
        """Check assignment validation."""
        config = PerformanceConfig()
        
        config.max_file_size_mb = 32
        config.downscale_to = 512
        config.max_processing_time_ms = 500
        assert config.max_file_size_mb == 32
        assert config.downscale_to == 512
        assert config.max_processing_time_ms == 500
        
        with pytest.raises(ValidationError):
            config.downscale_to = 128


class TestConfigValidationIntegration:
    """Tests for config validation integration."""
    
    def test_nested_config_validation(self):
        """Check nested config validation."""
        from src.config.config import Config
        
        config = Config()
        assert config.background.min_mean_L == 120.0
        assert config.performance.downscale_to == 384
        
        config.downscale_to = 512
        assert config.performance.downscale_to == 512
        
        config.background.min_mean_L = 150.0
        assert config.background.min_mean_L == 150.0
        
        with pytest.raises(ValidationError):
            config.downscale_to = 128
        
        with pytest.raises(ValidationError):
            config.background.min_mean_L = 300.0
    
    def test_config_serialization_with_validation(self):
        """Check config serialization with validation."""
        from src.config.config import Config
        
        config = Config()
        
        config_dict = config.model_dump()
        assert 'background' in config_dict
        assert 'performance' in config_dict
        assert config_dict['background']['min_mean_L'] == 120.0
        assert config_dict['performance']['downscale_to'] == 384
        
        config2 = Config(**config_dict)
        assert config2.background.min_mean_L == 120.0
        assert config2.performance.downscale_to == 384
        
        invalid_dict = config_dict.copy()
        invalid_dict['performance']['downscale_to'] = 128
        
        with pytest.raises(ValidationError):
            Config(**invalid_dict)
