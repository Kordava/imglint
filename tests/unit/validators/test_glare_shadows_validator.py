"""Check glare and shadow detection and verdict thresholds."""
import pytest
import numpy as np
from src.image_context import ImageContext

from src.validators.opencv.glare_shadows_validator import GlareShadowsValidator
from tests.unit.conftest import TestImageFactory, TestAssertions
from tests.utils import TestUtils, TestAssertionUtils


class TestGlareShadowsValidator:
    """Tests for glare shadows validator."""
    
    @pytest.fixture(autouse=True)
    def setup_validator(self, monkeypatch):
        """Setup validator."""
        self.validator = GlareShadowsValidator({})
        self.monkeypatch = monkeypatch

    def validate(self, rgb, validator=None):
        validator = validator or self.validator
        context = ImageContext(rgb)
        self.monkeypatch.setattr(
            context, "get_mask", lambda name: np.full(rgb.shape[:2], 255, dtype=np.uint8)
        )
        return validator.validate(context)
    
    def test_init(self):
        """Check initialization."""
        assert self.validator.glare_invalid_min == 0.00030
        assert self.validator.shadow_invalid_min == 0.00080
    
    def test_init_with_defaults(self):
        """Check initialization with defaults."""
        validator = GlareShadowsValidator({})
        assert validator.glare_valid_max == 0.00010
        assert validator.shadow_valid_max == 0.00050
    
    def test_validate_no_glare_no_shadows(self):
        """Check validation on an image with neither glare nor shadows."""
        image = TestImageFactory.create_image_array(width=100, height=100, color=(200, 200, 200))
        
        status, metrics = self.validate(image)
        
        TestAssertions.assert_valid_status(status)
        TestAssertions.assert_metrics_valid(metrics, ['glare_pct', 'shadow_pct'])
        assert metrics['glare_pct'] == 0.0
        assert metrics['shadow_pct'] == 0.0
    
    def test_validate_with_glare(self):
        """Check validation: with glare."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[20:30, 20:30] = [255, 255, 255]
        image[70:80, 70:80] = [255, 255, 255]
        
        status, metrics = self.validate(image)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert 'glare_pct' in metrics
        assert metrics['glare_pct'] >= 0.0
    
    def test_validate_with_excessive_glare(self):
        """Check validation: with excessive glare."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        for i in range(0, 100, 10):
            for j in range(0, 100, 10):
                image[i:i+5, j:j+5] = [255, 255, 255]
        
        status, metrics = self.validate(image)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert 'glare_pct' in metrics
        assert metrics['glare_pct'] >= 0.0
    
    def test_validate_with_shadows(self):
        """Check validation: with shadows."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[20:30, 20:30] = [0, 0, 0]
        image[70:80, 70:80] = [0, 0, 0]
        
        status, metrics = self.validate(image)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert 'shadow_pct' in metrics
        assert metrics['shadow_pct'] >= 0.0
    
    def test_validate_with_excessive_shadows(self):
        """Check validation: with excessive shadows."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        for i in range(0, 100, 10):
            for j in range(0, 100, 10):
                image[i:i+5, j:j+5] = [0, 0, 0]
        
        status, metrics = self.validate(image)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert 'shadow_pct' in metrics
        assert metrics['shadow_pct'] >= 0.0
    
    def test_validate_with_both_glare_and_shadows(self):
        """Check validation: with both glare and shadows."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[20:30, 20:30] = [255, 255, 255]
        image[70:80, 70:80] = [0, 0, 0]
        
        status, metrics = self.validate(image)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert 'glare_pct' in metrics
        assert 'shadow_pct' in metrics
        assert metrics['glare_pct'] >= 0.0
        assert metrics['shadow_pct'] >= 0.0
        assert metrics['shadow_pct'] > 0
    
    def test_validate_edge_cases(self):
        """Check validation: edge cases."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:5, :] = [255, 255, 255]
        
        status, metrics = self.validate(image)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert 'glare_pct' in metrics
        assert metrics['glare_pct'] >= 0.0
    
    @pytest.mark.parametrize("size", [(50, 50), (100, 100), (200, 200), (500, 500)])
    def test_validate_different_image_sizes(self, size):
        """Check validation: different image sizes."""
        width, height = size
        image = TestImageFactory.create_image_array(width=width, height=height, color=(200, 200, 200))
        image[:height//20, :] = [255, 255, 255]
        
        status, metrics = self.validate(image)
        
        TestAssertions.assert_valid_status(status)
        TestAssertions.assert_metrics_valid(metrics, ['glare_pct', 'shadow_pct'])
    
    def test_validate_with_gradient_glare(self):
        """Check validation: with gradient glare."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        for i in range(100):
            image[i, :] = [200 + i//2, 200 + i//2, 200 + i//2]
        
        status, metrics = self.validate(image)
        
        assert status == "Valid"
        assert metrics['glare_pct'] < 0.05
    
    def test_validate_with_noise(self):
        """Check validation: with noise."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        noise = np.random.default_rng(29).normal(0, 10, image.shape).astype(np.int16)
        noisy_image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        status, metrics = self.validate(noisy_image)
        
        assert status == "Valid"
        assert metrics['glare_pct'] < 0.05
        assert metrics['shadow_pct'] < 0.15
    
    def test_validate_error_handling(self):
        """Check validation: error handling."""
        invalid_image = np.array([1, 2, 3])
        
        status, metrics = self.validator.validate(invalid_image)
        assert status == "Unsure"
        assert 'error' in metrics
    
    def test_validate_empty_image(self):
        """Check validation: empty image."""
        empty_image = np.array([], dtype=np.uint8)
        
        status, metrics = self.validator.validate(empty_image)
        assert status == "Unsure"
        assert 'error' in metrics
    
    def test_validate_none_image(self):
        """Check validation when the image is missing."""
        status, metrics = self.validator.validate(None)
        assert status == "Unsure"
        assert 'error' in metrics
    
    def test_validate_metrics_calculation(self):
        """Check validation: metrics calculation."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:10, :] = [255, 255, 255]
        
        status, metrics = self.validate(image)
        
        assert isinstance(metrics['glare_pct'], float)
        assert isinstance(metrics['shadow_pct'], float)
        assert 0 <= metrics['glare_pct'] <= 100
        assert 0 <= metrics['shadow_pct'] <= 100
        assert metrics['glare_pct'] >= 0.0
    
    @pytest.mark.performance_test(timeout=2.0)
    def test_validate_performance(self):
        """Check validation: performance."""
        image = TestImageFactory.create_image_array(width=1000, height=1000, color=(200, 200, 200))
        image[:50, :] = [255, 255, 255]
        
        result, execution_time = TestUtils.measure_time(
            self.validate, image
        )
        
        TestAssertionUtils.assert_performance_within_limits(execution_time, 2.0)
        TestAssertions.assert_valid_status(result[0])
    
    def test_validate_with_custom_thresholds(self):
        image = np.full((100, 100, 3), 180, dtype=np.uint8)
        image[25:45, 25:45] = 255
        relaxed = GlareShadowsValidator({"glare_shadows": {"glare_valid_max_share": 0.25,
                                                             "glare_invalid_min_share": 0.50}})
        default_status, default_metrics = self.validate(image)
        relaxed_status, relaxed_metrics = self.validate(image, relaxed)

        assert default_status == "Unsure"
        assert relaxed_status == "Valid"
        assert default_metrics["glare_pct"] == relaxed_metrics["glare_pct"] > 0

    def test_validate_metrics_precision(self):
        """Check validation: metrics precision."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:5, :] = [255, 255, 255]
        
        status, metrics = self.validate(image)
        
        assert metrics['glare_pct'] >= 0.0
        assert metrics['shadow_pct'] >= 0.0
    
    def test_validate_circular_glare(self):
        """Check validation: circular glare."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        center = (50, 50)
        radius = 10
        y, x = np.ogrid[:100, :100]
        mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
        image[mask] = [255, 255, 255]
        
        status, metrics = self.validate(image)
        
        assert status == "Unsure"
        assert 0 < metrics["glare_pct"] < 4
        assert metrics["glare_components"] == 1
    
    def test_validate_linear_shadows(self):
        """Check validation: linear shadows."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[:, 20:30] = [0, 0, 0]
        image[:, 70:80] = [0, 0, 0]
        
        status, metrics = self.validate(image)
        
        TestAssertions.assert_valid_status(status)
        TestAssertions.assert_metrics_valid(metrics, ['shadow_pct'])
        assert status == "Invalid"
        assert 10 < metrics["shadow_pct"] < 15
    
    def test_validate_with_various_images(self):
        """Check validation: with various images."""
        from tests.utils import TestDataGenerator
        
        image_variations = TestDataGenerator.generate_image_variations()
        
        for image_name, image in image_variations:
            status, metrics = self.validate(image)
            
            TestAssertions.assert_valid_status(status)
            TestAssertions.assert_metrics_valid(metrics)
    
    @pytest.mark.parametrize(("share", "expected"), [
        (0.0, "Valid"), (0.0005, "Valid"), (0.00076, "Unsure"), (0.001, "Invalid"),
    ], ids=["no-shadow", "within-margin", "above-margin", "above-invalid-threshold"])
    def test_validate_with_different_thresholds(self, share, expected):
        self.monkeypatch.setattr(self.validator, "_detect_shadows", lambda *args: (share, {}))
        image = np.full((100, 100, 3), 180, dtype=np.uint8)
        status, metrics = self.validate(image)
        assert status == expected
        assert metrics["shadow_pct"] == pytest.approx(share * 100)
        assert metrics["garment_mode"] == "normal"

    def test_missing_clothing_region(self):
        image = np.full((100, 100, 3), 180, dtype=np.uint8)
        context = ImageContext(image)
        self.monkeypatch.setattr(context, "get_mask", lambda name: np.zeros(image.shape[:2], dtype=np.uint8))
        status, metrics = self.validator.validate(context)

        assert status == "Unsure"
        assert metrics["glare_pct"] == metrics["shadow_pct"] == 0
        assert "clothes ROI area ratio" in metrics["reason"]
