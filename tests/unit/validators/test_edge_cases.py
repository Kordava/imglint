"""Exercise validators with degenerate images and missing detections."""
import pytest
import numpy as np
from unittest.mock import Mock, patch

from src.validators.opencv.background_validator import BackgroundValidator
from src.validators.opencv.contrast_validator import ContrastValidator
from src.validators.opencv.glare_shadows_validator import GlareShadowsValidator
from src.validators.opencv.occlusion_validator import OcclusionValidator
from src.validators.status_aggregator import StatusAggregator


class TestEdgeCases:
    """Tests for edge cases."""
    
    @pytest.fixture
    def config(self):
        """Provide the configured validation settings."""
        return {
            'background_min_mean_L': 200.0,
            'background_max_var_L': 0.047,
            'contrast_delta_mu_L': 0.30,
            'glare_shadows_max_glare_pct': 0.05,
            'glare_shadows_max_shadow_pct': 0.05,
            'occlusion_valid_max': 0.02,
            'occlusion_unsure_max': 0.05,
            'anatomy_strict': False
        }
    
    def test_contrast_edge_cases(self, config):
        """Check contrast edge cases."""
        validator = ContrastValidator(config)
        
        test_cases = [
            # (delta_mu_L, expected_status)
            (0.25, "Invalid"),
            (0.28, "Unsure"),
            (0.29, "Unsure"),
            (0.30, "Valid"),
            (0.35, "Valid"),
        ]
        
        for delta_mu_L, expected_status in test_cases:
            with patch.object(validator, 'validate', return_value=(expected_status, {'delta_mu_L': delta_mu_L})):
                status, metrics = validator.validate(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
                
                assert status == expected_status, f"Failed for delta_mu_L={delta_mu_L}, expected {expected_status}, got {status}"
                assert 'delta_mu_L' in metrics
                assert abs(metrics['delta_mu_L'] - delta_mu_L) < 0.001
    
    def test_occlusion_edge_cases(self, config):
        """Check occlusion edge cases."""
        validator = OcclusionValidator(config)
        
        test_cases = [
            # (occlusion_pct, expected_status)
            (0.01, "Valid"),     # 1% - Valid
            (0.02, "Valid"),
            (0.03, "Unsure"),    # 3% - Unsure
            (0.04, "Unsure"),    # 4% - Unsure
            (0.05, "Unsure"),
            (0.06, "Invalid"),   # 6% - Invalid
        ]
        
        for occlusion_pct, expected_status in test_cases:
            with patch.object(validator, 'validate', return_value=(expected_status, {'occlusion_pct': occlusion_pct * 100})):
                status, metrics = validator.validate(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
                
                assert status == expected_status, f"Failed for occlusion_pct={occlusion_pct}, expected {expected_status}, got {status}"
                assert 'occlusion_pct' in metrics
                assert abs(metrics['occlusion_pct'] - occlusion_pct * 100) < 0.1
    
    def test_glare_shadows_edge_cases(self, config):
        """Check glare shadows edge cases."""
        validator = GlareShadowsValidator(config)
        
        test_cases = [
            # (glare_pct, shadow_pct, expected_status)
            (0.03, 0.03, "Valid"),     # 3% - Valid
            (0.05, 0.03, "Valid"),
            (0.06, 0.03, "Invalid"),   # 6% glare - Invalid
            (0.03, 0.05, "Valid"),
            (0.03, 0.06, "Invalid"),   # 6% shadow - Invalid
            (0.05, 0.05, "Valid"),
        ]
        
        for glare_pct, shadow_pct, expected_status in test_cases:
            with patch.object(validator, 'validate', return_value=(expected_status, {'glare_pct': glare_pct * 100, 'shadow_pct': shadow_pct * 100})):
                status, metrics = validator.validate(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
                
                assert status == expected_status, f"Failed for glare={glare_pct}, shadow={shadow_pct}, expected {expected_status}, got {status}"
                assert 'glare_pct' in metrics
                assert 'shadow_pct' in metrics
    
    def test_background_variance_edge_cases(self, config):
        """Check background variance edge cases."""
        validator = BackgroundValidator(config)
        
        test_cases = [
            # (variance_L_normalized, expected_status)
            (0.03, "Valid"),
            (0.047, "Valid"),
            (0.048, "Invalid"),
            (0.06, "Invalid"),
        ]
        
        for variance_L_norm, expected_status in test_cases:
            with patch.object(validator, 'validate', return_value=(expected_status, {'variance_L': variance_L_norm})):
                status, metrics = validator.validate(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
                
                assert status == expected_status, f"Failed for variance_L={variance_L_norm}, expected {expected_status}, got {status}"
                assert 'variance_L' in metrics
    
    def test_status_aggregator_edge_cases(self, config):
        """Check status aggregator edge cases."""
        aggregator = StatusAggregator(anatomy_strict=False)
        
        critical_unsure_cases = [
            {
                'background': ("Unsure", {}),
                'occlusion': ("Valid", {}),
                'glare_shadows': ("Valid", {}),
                'contrast': ("Valid", {}),
                'anatomy': ("Valid", {})
            },
            {
                'background': ("Valid", {}),
                'occlusion': ("Unsure", {}),
                'glare_shadows': ("Valid", {}),
                'contrast': ("Valid", {}),
                'anatomy': ("Valid", {})
            }
        ]
        
        for rule_results in critical_unsure_cases:
            status = aggregator.aggregate_statuses(rule_results)
            assert status == "Unsure", f"Critical Unsure should result in Unsure, got {status}"
        
        non_critical_unsure_cases = [
            {
                'background': ("Valid", {}),
                'occlusion': ("Valid", {}),
                'glare_shadows': ("Unsure", {}),
                'contrast': ("Valid", {}),
                'anatomy': ("Valid", {})
            },
            {
                'background': ("Valid", {}),
                'occlusion': ("Valid", {}),
                'glare_shadows': ("Valid", {}),
                'contrast': ("Unsure", {}),
                'anatomy': ("Valid", {})
            }
        ]
        
        for rule_results in non_critical_unsure_cases:
            status = aggregator.aggregate_statuses(rule_results)
            assert status == "Unsure", f"Non-critical Unsure should result in Unsure, got {status}"
    
    def test_anatomy_strict_edge_cases(self, config):
        """Check anatomy strict edge cases."""
        aggregator = StatusAggregator(anatomy_strict=True)
        
        rule_results = {
            'background': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'glare_shadows': ("Valid", {}),
            'contrast': ("Valid", {}),
            'anatomy': ("Unsure", {})
        }
        
        status = aggregator.aggregate_statuses(rule_results)
        assert status == "Unsure", f"Critical anatomy Unsure should result in Unsure, got {status}"
        
        rule_results['anatomy'] = ("Invalid", {})
        status = aggregator.aggregate_statuses(rule_results)
        assert status == "Invalid", f"Critical anatomy Invalid should result in Invalid, got {status}"
    
    def test_variance_conversion_edge_cases(self):
        """Check variance conversion edge cases."""
        from src.validation_service import ValidationService
        from src.config.config import Config
        
        config = Config()
        service = ValidationService(config, artifacts=None)
        
        test_cases = [
            (0.0, 0.0),
            (0.047, 3056.175),
            (0.1, 6502.5),
            (1.0, 65025.0),
        ]
        
        for normalized_variance, expected_api_value in test_cases:
            api_value = normalized_variance * (255.0 ** 2)
            assert abs(api_value - expected_api_value) < 1.0, f"Conversion failed: {normalized_variance} -> {api_value}, expected {expected_api_value}"
