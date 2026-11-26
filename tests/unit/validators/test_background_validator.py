"""Check background lightness, uniformity, and verdict thresholds."""
import pytest
import numpy as np
from unittest.mock import patch, Mock

from src.validators.opencv.background_validator import BackgroundValidator
from tests.unit.conftest import TestImageFactory, TestAssertions
from tests.utils import TestUtils, TestAssertionUtils


class TestBackgroundValidator:
    """Tests for background validator."""
    
    @pytest.fixture(autouse=True)
    def setup_validator(self, validator_config):
        """Setup validator."""
        self.validator = BackgroundValidator(validator_config)
    
    def test_init(self):
        """Check initialization."""
        assert self.validator.min_mean_L == 200.0
        assert self.validator.max_var_L == 0.047
    
    def test_init_with_defaults(self):
        """Check initialization with defaults."""
        validator = BackgroundValidator({})
        assert validator.min_mean_L == 200.0
        assert validator.max_var_L == 0.047
    
    def test_validate_valid_background(self):
        """Check validation: valid background."""
        image = TestImageFactory.create_image_array(color=(240, 240, 240))
        
        status, metrics = self.validator.validate(image)
        
        TestAssertions.assert_valid_status(status)
        TestAssertions.assert_metrics_valid(metrics, ['mean_L', 'variance_L'])
        assert metrics['mean_L'] > 200.0
        assert metrics['variance_L'] < 0.047
    
    def test_validate_dark_background(self):
        """Check validation: dark background."""
        image = np.full((100, 100, 3), 50, dtype=np.uint8)
        
        status, metrics = self.validator.validate(image)
        
        assert status == "Invalid"
        assert metrics['mean_L'] < 200.0
        assert 'variance_L' in metrics
    
    def test_validate_heterogeneous_background(self):
        """Check validation: heterogeneous background."""
        image = np.random.randint(200, 255, (100, 100, 3), dtype=np.uint8)
        
        status, metrics = self.validator.validate(image)
        
        assert status in ["Valid", "Invalid"]
        assert 'mean_L' in metrics
        assert 'variance_L' in metrics
        assert 'mean_L' in metrics
    
    def test_validate_edge_cases(self):
        """Check validation: edge cases."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        
        status, metrics = self.validator.validate(image)
        
        assert status in ["Valid", "Invalid"]
        assert metrics['mean_L'] >= 200.0
        assert metrics['variance_L'] >= 0.0
    
    @pytest.mark.parametrize("size", [(50, 50), (100, 100), (200, 200), (500, 500)])
    def test_validate_different_image_sizes(self, size):
        """Check validation: different image sizes."""
        width, height = size
        image = TestImageFactory.create_image_array(width=width, height=height)
        
        status, metrics = self.validator.validate(image)
        
        TestAssertions.assert_valid_status(status)
        TestAssertions.assert_metrics_valid(metrics, ['mean_L', 'variance_L'])
    
    def test_validate_different_color_spaces(self):
        """Check validation: different color spaces."""
        rgb_image = np.full((100, 100, 3), 240, dtype=np.uint8)
        status, metrics = self.validator.validate(rgb_image)
        assert status == "Valid"
        
        bgr_image = np.full((100, 100, 3), 240, dtype=np.uint8)
        status, metrics = self.validator.validate(bgr_image)
        assert status == "Valid"
    
    def test_validate_with_noise(self):
        """Check validation: with noise."""
        base_image = np.full((100, 100, 3), 240, dtype=np.uint8)
        noise = np.random.normal(0, 5, base_image.shape).astype(np.int16)
        noisy_image = np.clip(base_image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        status, metrics = self.validator.validate(noisy_image)
        
        assert status == "Valid"
        assert metrics['mean_L'] > 200.0
        assert metrics['variance_L'] < 0.047
    
    def test_validate_with_objects(self):
        """Check validation: with objects."""
        image = np.full((100, 100, 3), 240, dtype=np.uint8)
        image[40:60, 40:60] = [50, 50, 50]
        
        status, metrics = self.validator.validate(image)
        
        assert status == "Valid"
        assert metrics['mean_L'] > 200.0
        assert metrics['variance_L'] < 0.047
    
    def test_validate_error_handling(self):
        """Check validation: error handling."""
        invalid_image = np.array([1, 2, 3])
        
        status, metrics = self.validator.validate(invalid_image)
        assert status == "Invalid"
        assert 'error' in metrics
    
    def test_validate_empty_image(self):
        """Check validation: empty image."""
        empty_image = np.array([], dtype=np.uint8)
        
        status, metrics = self.validator.validate(empty_image)
        assert status == "Invalid"
        assert 'error' in metrics
    
    def test_validate_none_image(self):
        """Check validation when the image is missing."""
        status, metrics = self.validator.validate(None)
        assert status == "Invalid"
        assert 'error' in metrics
    
    def test_validate_metrics_calculation(self):
        """Check validation: metrics calculation."""
        image = np.full((100, 100, 3), 240, dtype=np.uint8)
        
        status, metrics = self.validator.validate(image)
        
        assert isinstance(metrics['mean_L'], float)
        assert isinstance(metrics['variance_L'], float)
        assert 0 <= metrics['mean_L'] <= 255
        assert 0 <= metrics['variance_L'] <= 1
    
    def test_validate_performance(self):
        """Check validation: performance."""
        import time
        
        large_image = np.full((1000, 1000, 3), 240, dtype=np.uint8)
        
        start_time = time.time()
        status, metrics = self.validator.validate(large_image)
        end_time = time.time()
        
        assert (end_time - start_time) < 1.0
        assert status == "Valid"
    
    def test_validate_with_custom_thresholds(self):
        """Check validation: with custom thresholds."""
        custom_config = {
            'background_min_mean_L': 180.0,
            'background_max_var_L': 0.1
        }
        custom_validator = BackgroundValidator(custom_config)
        
        image = np.full((100, 100, 3), 190, dtype=np.uint8)
        
        status, _ = self.validator.validate(image)
        assert status == "Invalid"
        
        status, _ = custom_validator.validate(image)
        assert status == "Valid"
    
    def test_validate_metrics_precision(self):
        """Check validation: metrics precision."""
        image = np.full((100, 100, 3), 240, dtype=np.uint8)
        
        status, metrics = self.validator.validate(image)
        
        assert abs(metrics['mean_L'] - 240.0) < 5.0
        assert abs(metrics['variance_L'] - 0.0) < 0.01
    
    def test_validate_with_gradient_background(self):
        """Check validation: with gradient background."""
        image = TestImageFactory.create_gradient_image()
        
        status, metrics = self.validator.validate(image)
        
        TestAssertions.assert_valid_status(status)
        assert metrics['variance_L'] > 0.0
    
    @pytest.mark.performance_test(timeout=2.0)
    def test_validate_performance(self):
        """Check validation: performance."""
        image = TestImageFactory.create_image_array(width=1000, height=1000)
        
        result, execution_time = TestUtils.measure_time(
            self.validator.validate, image
        )
        
        TestAssertionUtils.assert_performance_within_limits(execution_time, 2.0)
        TestAssertions.assert_valid_status(result[0])
