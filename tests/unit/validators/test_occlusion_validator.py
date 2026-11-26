"""Check clothing occlusion measurements and verdict thresholds."""
import pytest
import numpy as np

from src.validators.opencv.occlusion_validator import OcclusionValidator
from tests.unit.conftest import TestImageFactory, TestAssertions
from tests.utils import TestUtils, TestAssertionUtils


class TestOcclusionValidator:
    """Tests for occlusion validator."""
    
    @pytest.fixture(autouse=True)
    def setup_validator(self, validator_config, monkeypatch):
        """Supply masks through the producer used by ImageContext."""
        from src.validators.opencv.segmentation_helper import SegmentationHelper

        def full_clothes(_helper, image):
            return np.full(image.shape[:2], 255, dtype=np.uint8)

        def dark_hair(_helper, image):
            return np.all(image <= 110, axis=2).astype(np.uint8) * 255

        def empty_mask(_helper, image):
            return np.zeros(image.shape[:2], dtype=np.uint8)

        monkeypatch.setattr(SegmentationHelper, 'get_clothes_mask', full_clothes)
        monkeypatch.setattr(SegmentationHelper, 'get_hair_mask', dark_hair)
        monkeypatch.setattr(SegmentationHelper, 'get_hands_mask', empty_mask)
        monkeypatch.setattr(SegmentationHelper, 'get_items_mask', empty_mask)
        self.validator = OcclusionValidator({**validator_config, 'occlusion_edge_ignore_ratio': 0})

    def test_init(self):
        """Check initialization."""
        assert self.validator.valid_max == 0.02
        assert self.validator.unsure_max == 0.05
    
    def test_init_with_defaults(self):
        """Check initialization with defaults."""
        validator = OcclusionValidator({})
        assert validator.valid_max == 0.02
        assert validator.unsure_max == 0.05
    
    def test_validate_no_occlusion(self):
        """Check validation: no occlusion."""
        image = TestImageFactory.create_image_array(width=100, height=100, color=(200, 200, 200))
        
        status, metrics = self.validator.validate(image)
        
        TestAssertions.assert_valid_status(status)
        TestAssertions.assert_metrics_valid(metrics, ['occlusion_pct'])
        assert metrics['occlusion_pct'] == 0.0
    
    def test_validate_minimal_occlusion(self):
        """Check validation: minimal occlusion."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:1, :] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)

        assert status == "Valid"
        assert metrics["occlusion_pct"] == pytest.approx(1.0)
    

    def test_validate_moderate_occlusion(self):
        """Check validation: moderate occlusion."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:3, :] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)

        assert status == "Unsure"
        assert metrics["occlusion_pct"] == pytest.approx(3.0)
    

    def test_validate_high_occlusion(self):
        """Check validation: high occlusion."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:10, :] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)

        assert status == "Invalid"
        assert metrics["occlusion_pct"] == pytest.approx(10.0)
    

    def test_validate_edge_case_valid(self):
        """Check validation at the Valid boundary."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:2, :] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)

        assert status == "Valid"
        assert metrics["occlusion_pct"] == pytest.approx(2.0)
    

    def test_validate_edge_case_unsure(self):
        """Check validation at the Unsure boundary."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:5, :] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)

        assert status == "Unsure"
        assert metrics["occlusion_pct"] == pytest.approx(5.0)
    

    @pytest.mark.parametrize("size", [(50, 50), (100, 100), (200, 200), (500, 500)])
    def test_validate_different_image_sizes(self, size):
        """Check validation: different image sizes."""
        width, height = size
        image = TestImageFactory.create_image_array(width=width, height=height, color=(200, 200, 200))
        image[:height//50, :] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)

        assert status == "Valid"
        assert metrics["occlusion_pct"] == pytest.approx(2.0)
    

    def test_validate_multiple_occlusions(self):
        """Check validation: multiple occlusions."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[20:25, 20:25] = [100, 100, 100]
        image[70:75, 70:75] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)

        assert status == "Valid"
        assert metrics["occlusion_pct"] == pytest.approx(0.5)
    

    def test_validate_circular_occlusion(self):
        """Check validation: circular occlusion."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        center = (50, 50)
        radius = 5
        y, x = np.ogrid[:100, :100]
        mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
        image[mask] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)

        assert status == "Valid"
        assert metrics["occlusion_pct"] == pytest.approx(0.81)
    

    def test_validate_linear_occlusion(self):
        """Check validation: linear occlusion."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:, 20:25] = [100, 100, 100]
        image[:, 70:75] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)

        assert status == "Invalid"
        assert metrics["occlusion_pct"] == pytest.approx(10.0)
    

    def test_validate_with_noise(self):
        """Check validation: with noise."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        noise = np.random.default_rng(0).normal(0, 10, image.shape).astype(np.int16)
        noisy_image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        status, metrics = self.validator.validate(noisy_image)
        
        assert status == "Valid"
        assert metrics['occlusion_pct'] < 0.02
    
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
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:10, :] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)
        
        assert isinstance(metrics['occlusion_pct'], float)
        assert metrics['occlusion_pct'] == 10.0
    
    @pytest.mark.performance_test(timeout=2.0)
    def test_validate_performance(self):
        """Check validation: performance."""
        image = TestImageFactory.create_image_array(width=1000, height=1000, color=(200, 200, 200))
        image[:50, :] = [100, 100, 100]
        
        result, execution_time = TestUtils.measure_time(
            self.validator.validate, image
        )
        
        TestAssertionUtils.assert_performance_within_limits(execution_time, 2.0)
        assert result[0] == 'Unsure'
        assert result[1]['occlusion_pct'] == 5.0
    
    def test_validate_with_custom_thresholds(self):
        """Check validation: with custom thresholds."""
        custom_config = {
            'occlusion_valid_max': 0.05,
            'occlusion_unsure_max': 0.10,
            'occlusion_edge_ignore_ratio': 0,
        }
        custom_validator = OcclusionValidator(custom_config)
        
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:3, :] = [100, 100, 100]
        
        status1, metrics1 = self.validator.validate(image)
        status2, metrics2 = custom_validator.validate(image)
        
        assert status1 == "Unsure"
        assert status2 == "Valid"
        assert metrics1["occlusion_pct"] == metrics2["occlusion_pct"] == 3.0
    
    def test_validate_metrics_precision(self):
        """Check validation: metrics precision."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:5, :] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)
        
        assert metrics['occlusion_pct'] == 5.0
    
    def test_validate_gradient_occlusion(self):
        """Check validation: gradient occlusion."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        for i in range(10):
            image[i, :] = [200 - i*10, 200 - i*10, 200 - i*10]
        
        status, metrics = self.validator.validate(image)

        assert status == "Valid"
        assert metrics["occlusion_pct"] == pytest.approx(1.0)
    

    def test_validate_symmetric_occlusion(self):
        """Check validation: symmetric occlusion."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:2, :] = [100, 100, 100]
        image[98:, :] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)

        assert status == "Unsure"
        assert metrics["occlusion_pct"] == pytest.approx(4.0)
    

    def test_validate_corner_occlusion(self):
        """Check validation: corner occlusion."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:5, :5] = [100, 100, 100]
        image[95:, 95:] = [100, 100, 100]
        
        status, metrics = self.validator.validate(image)

        assert status == "Valid"
        assert metrics["occlusion_pct"] == pytest.approx(0.5)
    

    def test_validate_with_various_images(self):
        """Check validation: with various images."""
        from tests.utils import TestDataGenerator
        
        image_variations = TestDataGenerator.generate_image_variations()
        
        for _, image in image_variations:
            status, metrics = self.validator.validate(image)
            
            TestAssertions.assert_valid_status(status)
            assert 0.0 <= metrics["occlusion_pct"] <= 100.0
    
    @pytest.mark.parametrize("threshold, expected_status", [
        (0.01, "Invalid"), (0.02, "Unsure"), (0.05, "Valid"), (0.10, "Valid"),
    ])
    def test_validate_with_different_thresholds(self, threshold, expected_status):
        """Check validation: with different thresholds."""
        custom_config = {
            'occlusion_valid_max': threshold,
            'occlusion_unsure_max': threshold * 2,
            'occlusion_edge_ignore_ratio': 0,
        }
        custom_validator = OcclusionValidator(custom_config)
        
        image = TestImageFactory.create_image_array(width=100, height=100, color=(200, 200, 200))
        image[:3, :] = [100, 100, 100]
        
        status, metrics = custom_validator.validate(image)
        
        assert status == expected_status
        assert metrics["occlusion_pct"] == 3.0
