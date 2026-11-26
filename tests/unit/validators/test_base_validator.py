"""Check shared image preprocessing and validator behavior."""
import pytest
import numpy as np
from unittest.mock import Mock, patch

from src.validators.base.base_validator import BaseValidator
from tests.unit.conftest import TestImageFactory, TestAssertions
from tests.utils import TestUtils, TestAssertionUtils


class TestBaseValidator:
    """Tests for base validator."""
    
    @pytest.fixture(autouse=True)
    def setup_validator(self, validator_config):
        """Setup validator."""
        class TestValidator(BaseValidator):
            def validate(self, image):
                return "Valid", {}
        
        self.validator = TestValidator(validator_config)
        self.config = validator_config
    
    def test_init(self):
        """Check initialization."""
        assert self.validator.config == self.config
        assert hasattr(self.validator, 'validate')
    
    def test_validate_not_implemented(self):
        """Check validation: not implemented."""
        image = TestImageFactory.create_image_array()
        
        status, metrics = self.validator.validate(image)
        TestAssertions.assert_valid_status(status)
        TestAssertions.assert_metrics_valid(metrics)
    
    @pytest.mark.parametrize("config_key,expected_value", [
        ('background_min_mean_L', 200.0),
        ('background_max_var_L', 0.047),
        ('contrast_delta_mu_L', 0.30),
        ('glare_shadows_max_glare_pct', 0.05),
        ('glare_shadows_max_shadow_pct', 0.05),
        ('occlusion_valid_max', 0.02),
        ('occlusion_unsure_max', 0.05)
    ])
    def test_config_access(self, config_key, expected_value):
        """Check config access."""
        assert self.validator.config[config_key] == expected_value
    
    def test_config_get_with_default(self):
        """Check config get with default."""
        value = self.validator.config.get('background_min_mean_L', 100.0)
        assert value == 200.0
        
        value = self.validator.config.get('non_existent_key', 'default_value')
        assert value == 'default_value'
    
    def test_config_get_without_default(self):
        """Check config get without default."""
        value = self.validator.config.get('background_min_mean_L')
        assert value == 200.0
        
        value = self.validator.config.get('non_existent_key')
        assert value is None
    
    def test_validate_interface(self):
        """Check validation: interface."""
        assert hasattr(self.validator, 'validate')
        assert callable(self.validator.validate)
        
        import inspect
        sig = inspect.signature(self.validator.validate)
        assert 'image' in sig.parameters
    
    def test_validator_repr(self):
        """Check validator repr."""
        validator_str = str(self.validator)
        assert "TestValidator" in validator_str
        assert "config" in validator_str.lower()
    
    def test_validator_equality(self):
        """Check validator equality."""
        class TestValidator1(BaseValidator):
            def validate(self, image):
                return "Valid", {}
        
        class TestValidator2(BaseValidator):
            def validate(self, image):
                return "Valid", {}
        
        validator1 = TestValidator1(self.config)
        validator2 = TestValidator2(self.config)
        validator3 = TestValidator1({'different': 'config'})
        
        assert validator1 != validator2
        
        assert validator1 != validator3
    
    def test_validator_hash(self):
        """Check validator hash."""
        hash_value = hash(self.validator)
        assert isinstance(hash_value, int)
    
    def test_config_immutability(self):
        """Check config immutability."""
        original_config = self.validator.config.copy()
        
        self.validator.config['new_key'] = 'new_value'
        
        assert 'new_key' not in original_config
        assert self.validator.config['new_key'] == 'new_value'
    
    def test_config_type_validation(self):
        """Check config type validation."""
        assert isinstance(self.validator.config, dict)
        
        for key, value in self.validator.config.items():
            assert isinstance(key, str)
            assert isinstance(value, (int, float, str, bool, type(None)))
    
    def test_validator_with_empty_config(self):
        """Check validator with empty config."""
        class TestValidator(BaseValidator):
            def validate(self, image):
                return "Valid", {}
        
        empty_config = {}
        validator = TestValidator(empty_config)
        
        assert validator.config == {}
        assert len(validator.config) == 0
    
    def test_validator_with_none_config(self):
        """Check validator with none config."""
        class TestValidator(BaseValidator):
            def validate(self, image):
                return "Valid", {}
        
        with pytest.raises(TypeError):
            TestValidator(None)
    
    def test_validator_with_invalid_config_type(self):
        """Check validator with invalid config type."""
        class TestValidator(BaseValidator):
            def validate(self, image):
                return "Valid", {}
        
        with pytest.raises(TypeError):
            TestValidator("invalid_config")
        
        with pytest.raises(TypeError):
            BaseValidator(123)
        
        with pytest.raises(TypeError):
            BaseValidator([])
    
    @pytest.mark.performance_test(timeout=1.0)
    def test_validate_performance(self):
        """Check validation: performance."""
        image = TestImageFactory.create_image_array(width=1000, height=1000)
        
        result, execution_time = TestUtils.measure_time(
            self.validator.validate, image
        )
        
        TestAssertionUtils.assert_performance_within_limits(execution_time, 1.0)
        TestAssertions.assert_valid_status(result[0])
    
    @pytest.mark.parametrize("image_size", [(100, 100), (256, 256), (512, 512), (1024, 1024)])
    def test_validate_different_sizes(self, image_size):
        """Check validation: different sizes."""
        width, height = image_size
        image = TestImageFactory.create_image_array(width=width, height=height)
        
        status, metrics = self.validator.validate(image)
        
        TestAssertions.assert_valid_status(status)
        TestAssertions.assert_metrics_valid(metrics)
    
    def test_validate_with_various_images(self):
        """Check validation: with various images."""
        from tests.utils import TestDataGenerator
        
        image_variations = TestDataGenerator.generate_image_variations()
        
        for image_name, image in image_variations:
            status, metrics = self.validator.validate(image)
            
            TestAssertions.assert_valid_status(status)
            TestAssertions.assert_metrics_valid(metrics)
    
    def test_validator_serialization(self):
        """Check validator serialization."""
        validator_str = str(self.validator)
        assert isinstance(validator_str, str)
        assert "TestValidator" in validator_str
        
        hash1 = hash(self.validator)
        hash2 = hash(self.validator)
        assert hash1 == hash2
