"""Exercise image decoding, validator inputs, and repeated upload behavior."""

from concurrent.futures import ThreadPoolExecutor
from math import isfinite

import numpy as np
import pytest

from src.image_context import ImageContext
from tests.utils import TestImageFactory


class TestRobustness:
    def test_exif_orientation_handling(self, validate_jpeg, exif_rotated_image_factory, validation_service):
        plain = exif_rotated_image_factory(orientation=1).getvalue()
        rotated = exif_rotated_image_factory(orientation=6).getvalue()
        assert validation_service._bytes_to_image(plain).shape == (300, 200, 3)
        assert validation_service._bytes_to_image(rotated).shape == (200, 300, 3)
        result = validate_jpeg(rotated)
        assert result["background"]["mean_L"] > 0
        assert isinstance(result["anatomy"]["pose_detected"], bool)

    def test_small_image_handling(self, validate_jpeg, small_image_factory):
        result = validate_jpeg(small_image_factory().getvalue())
        assert result["background"]["mean_L"] > 0
        assert 0 <= result["contrast"]["delta_mu_L"] <= 1

    def test_large_image_handling(self, validate_jpeg):
        jpeg = TestImageFactory.create_image_bytes(width=1800, height=1400)
        result = validate_jpeg(jpeg)
        assert result["background"]["mean_L"] == 255
        assert isfinite(result["processing_time_ms"]) and result["processing_time_ms"] > 0

    def test_monotonic_background_with_noise(self, validate_jpeg, encode_jpeg):
        rng = np.random.default_rng(26)
        pattern = rng.integers(-6, 7, size=(100, 100, 1))
        rgb = np.broadcast_to((210 + pattern).astype(np.uint8), (100, 100, 3))
        background = validate_jpeg(encode_jpeg(rgb))["background"]
        assert background["status"] == "Valid"
        assert 0 < background["variance_L"] < 100

    def test_extreme_contrast_scenarios(self, client, validate_jpeg, encode_jpeg, monkeypatch):
        validator = client.app.state.validation_service.contrast_validator
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[25:75, 25:75] = 255
        monkeypatch.setattr(validator, "_get_clothing_roi", lambda image, context: mask)

        flat = np.full((100, 100, 3), 255, dtype=np.uint8)
        contrasted = flat.copy()
        contrasted[mask > 0] = 0

        low = validate_jpeg(encode_jpeg(flat))["contrast"]
        high = validate_jpeg(encode_jpeg(contrasted))["contrast"]
        assert low["status"] == "Invalid"
        assert high["status"] == "Valid"
        assert set(low) == set(high) == {"status", "delta_mu_L"}

    def test_extreme_glare_shadows_scenarios(self, validate_jpeg, encode_jpeg, monkeypatch):
        original_get_mask = ImageContext.get_mask

        def person_mask(context, name, **kwargs):
            if name == "person":
                return np.full(context.get_image().shape[:2], 255, dtype=np.uint8)
            return original_get_mask(context, name, **kwargs)

        monkeypatch.setattr(ImageContext, "get_mask", person_mask)
        flat = np.full((100, 100, 3), 180, dtype=np.uint8)
        bright = flat.copy()
        bright[20:45, 20:45] = 255
        dark = flat.copy()
        dark[20:45, 20:45] = 0

        control = validate_jpeg(encode_jpeg(flat))["glare_shadows"]
        glare = validate_jpeg(encode_jpeg(bright))["glare_shadows"]
        shadow = validate_jpeg(encode_jpeg(dark))["glare_shadows"]
        assert control["status"] == "Valid" and control["glare_pct"] == control["shadow_pct"] == 0
        assert glare["glare_pct"] > 1 and glare["shadow_pct"] == 0
        assert shadow["shadow_pct"] > 1 and shadow["glare_pct"] == 0

    def test_extreme_occlusion_scenarios(self, validate_jpeg, catalog_jpeg):
        occlusion = validate_jpeg(catalog_jpeg)["occlusion"]
        assert occlusion["status"] == "Invalid"
        assert 50 < occlusion["hair_pct"] <= occlusion["occlusion_pct"] <= 100
        assert occlusion["items_pct"] > 0

    def test_corrupted_image_handling(self, client):
        response = client.post("/validate", files={"image": ("broken.jpg", b"\xff\xd8\xff", "image/jpeg")})
        assert response.status_code == 400
        assert response.json()["error_code"] == "INVALID_IMAGE"

    def test_memory_intensive_operations(self, validate_jpeg):
        source = TestImageFactory.create_image_bytes(width=2000, height=2000)
        results = [validate_jpeg(source) for _ in range(2)]
        assert all(result["background"]["mean_L"] == 255 for result in results)
        assert results[0]["background"] == results[1]["background"]

    def test_concurrent_requests(self, validate_jpeg):
        images = [TestImageFactory.create_image_bytes(color=(gray, gray, gray)) for gray in (50, 170, 240)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(validate_jpeg, images, timeout=30))
        assert len({result["trace_id"] for result in results}) == 3
        means = [result["background"]["mean_L"] for result in results]
        assert 0 < means[0] < means[1] < means[2]

    def test_edge_case_image_dimensions(self, validate_jpeg, small_image_factory):
        for size in ((8, 8), (8, 64), (64, 8), (64, 64)):
            result = validate_jpeg(small_image_factory(size).getvalue())
            assert result["background"]["mean_L"] > 0
            assert result["presence"]["status"] == "Invalid"
