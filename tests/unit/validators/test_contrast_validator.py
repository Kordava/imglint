"""Check the clothing boundary measurement and its verdict thresholds."""

from contextlib import ExitStack, closing

import numpy as np
import pytest

from src.image_context import ImageContext
from src.validators.opencv.contrast_validator import ContrastValidator

P50 = "contrast_border_deltaE_p50"
P90 = "contrast_border_deltaE_p90"


def clothing_image(size=(100, 100), clothing=0, background=255):
    height, width = size
    mask = np.zeros(size, dtype=np.uint8)
    mask[height // 4:3 * height // 4, width // 4:3 * width // 4] = 255
    rgb = np.full((height, width, 3), background, dtype=np.uint8)
    rgb[mask > 0] = clothing
    return rgb, mask


class TestContrastValidator:
    @pytest.fixture(autouse=True)
    def setup_validator(self):
        with ExitStack() as resources:
            self.resources = resources
            self.validator = self.create_validator({})
            yield

    def create_validator(self, config):
        return self.resources.enter_context(closing(ContrastValidator(config)))

    def measure(self, monkeypatch, rgb, mask, validator=None):
        validator = validator or self.validator
        monkeypatch.setattr(validator, "_get_clothing_roi", lambda image, context: mask)
        return validator.validate(ImageContext(rgb))

    def test_init(self):
        validator = self.create_validator({"contrast_p50_invalid_max": 20, "contrast_p50_valid_min": 24})
        assert (validator.p50_invalid_max, validator.p50_valid_min) == (20, 24)

    def test_init_with_defaults(self):
        assert (self.validator.p50_invalid_max, self.validator.p50_valid_min) == (10, 12)

    def test_validate_high_contrast(self, monkeypatch):
        status, metrics = self.measure(monkeypatch, *clothing_image())
        assert status == "Valid"
        assert metrics[P50] == 255.0
        assert metrics[P90] == 255.0

    def test_validate_low_contrast(self, monkeypatch):
        status, metrics = self.measure(monkeypatch, *clothing_image(clothing=190, background=200))
        assert status == "Invalid"
        assert metrics[P50] == 10.0

    def test_validate_no_contrast(self, monkeypatch):
        status, metrics = self.measure(monkeypatch, *clothing_image(clothing=180, background=180))
        assert status == "Invalid"
        assert metrics[P50] == metrics[P90] == 0

    @pytest.mark.parametrize(("distance", "expected"), [
        (9.5, "Invalid"), (10, "Invalid"), (11, "Unsure"), (12, "Valid"),
    ])
    def test_validate_edge_case_threshold(self, monkeypatch, distance, expected):
        monkeypatch.setattr(self.validator, "_compute_border_contrast",
                            lambda image, mask, context: {P50: distance, P90: distance + 1})
        status, metrics = self.measure(monkeypatch, *clothing_image())
        assert status == expected
        assert metrics[P50] == distance

    @pytest.mark.parametrize("size", [(50, 50), (100, 100), (200, 200), (500, 500)])
    def test_validate_different_image_sizes(self, monkeypatch, size):
        status, metrics = self.measure(monkeypatch, *clothing_image(size))
        assert status == "Valid"
        assert metrics[P50] == 255.0

    def test_validate_multiple_objects(self, monkeypatch):
        rgb = np.full((100, 100, 3), 255, dtype=np.uint8)
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        mask[20:35, 20:35] = mask[65:80, 65:80] = 255
        rgb[mask > 0] = 0
        status, metrics = self.measure(monkeypatch, rgb, mask)
        assert status == "Valid"
        assert metrics["roi_area_ratio"] == pytest.approx(0.045)
        assert metrics[P50] == 255.0

    def test_validate_gradient_contrast(self, monkeypatch):
        rgb, mask = clothing_image()
        rgb[:, :50][mask[:, :50] > 0] = 128
        _, metrics = self.measure(monkeypatch, rgb, mask)
        assert 12 < metrics[P50] < metrics[P90] <= 255

    def test_validate_with_noise(self, monkeypatch):
        rgb, mask = clothing_image(clothing=20, background=235)
        rng = np.random.default_rng(17)
        noisy = (rgb.astype(np.int16) + rng.integers(-5, 6, size=rgb.shape)).astype(np.uint8)
        status, metrics = self.measure(monkeypatch, noisy, mask)
        assert status == "Valid"
        assert 200 < metrics[P50] <= metrics[P90] < 255

    def test_validate_error_handling(self, monkeypatch):
        context = ImageContext(clothing_image()[0])

        def unavailable():
            raise RuntimeError("color conversion unavailable")

        monkeypatch.setattr(context, "get_image", unavailable)
        status, metrics = self.validator.validate(context)
        assert status == "Unsure"
        assert "color conversion unavailable" in metrics["error"]

    def test_validate_empty_image(self, monkeypatch):
        rgb, empty_mask = clothing_image()
        empty_mask.fill(0)
        status, metrics = self.measure(monkeypatch, rgb, empty_mask)
        assert status == "Unsure"
        assert metrics["roi_area_ratio"] == 0
        assert "ROI too small" in metrics["reason"]

    def test_validate_none_image(self):
        status, metrics = self.validator.validate(None)
        assert status == "Unsure"
        assert metrics["error"]

    def test_validate_metrics_calculation(self, monkeypatch):
        _, metrics = self.measure(monkeypatch, *clothing_image())
        assert isinstance(metrics[P50], float)
        assert isinstance(metrics[P90], float)
        assert metrics["roi_area_ratio"] == pytest.approx(0.25)

    def test_validate_performance(self, monkeypatch):
        status, metrics = self.measure(monkeypatch, *clothing_image((1000, 1000)))
        assert status == "Valid"
        assert np.isfinite(metrics[P50]) and metrics[P50] > 0

    def test_validate_with_custom_thresholds(self, monkeypatch):
        original = self.measure(monkeypatch, *clothing_image(clothing=190, background=200))
        custom = self.create_validator({"contrast_p50_invalid_max": 1, "contrast_p50_valid_min": 2})
        adjusted = self.measure(monkeypatch, *clothing_image(clothing=190, background=200), validator=custom)
        assert original[0] == "Invalid"
        assert adjusted[0] == "Valid"
        assert original[1] == adjusted[1]

    def test_validate_metrics_precision(self, monkeypatch):
        _, metrics = self.measure(monkeypatch, *clothing_image(clothing=128))
        assert metrics[P50] == 118.0
        assert metrics[P90] == 118.0

    def test_validate_symmetric_contrast(self, monkeypatch):
        status, forward = self.measure(monkeypatch, *clothing_image())
        reverse_status, reverse = self.measure(monkeypatch, *clothing_image(clothing=255, background=0))
        assert status == reverse_status == "Valid"
        assert forward[P50] == pytest.approx(reverse[P50])
        assert forward[P90] == pytest.approx(reverse[P90])

    def test_validate_circular_contrast(self, monkeypatch):
        rows, columns = np.ogrid[:100, :100]
        circle = (rows - 50) ** 2 + (columns - 50) ** 2 <= 20 ** 2
        rgb = np.full((100, 100, 3), 255, dtype=np.uint8)
        rgb[circle] = 0
        status, metrics = self.measure(monkeypatch, rgb, circle.astype(np.uint8) * 255)
        assert status == "Valid"
        assert metrics[P50] == 255.0

    def test_validate_with_various_images(self, monkeypatch):
        values = []
        for clothing in (180, 120, 60):
            _, metrics = self.measure(monkeypatch, *clothing_image(clothing=clothing))
            values.append(metrics[P50])
        assert 12 < values[0] < values[1] < values[2] < 255

    @pytest.mark.parametrize(("invalid_max", "valid_min", "expected"), [
        (50, 100, "Valid"), (100, 130, "Unsure"), (118, 130, "Invalid"), (120, 140, "Invalid"),
    ], ids=["valid", "unsure", "invalid-boundary", "invalid"])
    def test_validate_with_different_thresholds(self, monkeypatch, invalid_max, valid_min, expected):
        custom = self.create_validator({"contrast_p50_invalid_max": invalid_max, "contrast_p50_valid_min": valid_min})
        status, metrics = self.measure(monkeypatch, *clothing_image(clothing=128), validator=custom)
        assert status == expected
        assert metrics[P50] == 118.0
