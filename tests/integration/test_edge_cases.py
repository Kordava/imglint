"""Check unusual uploads against the running service and controlled rule inputs."""

from math import isfinite

import numpy as np
import pytest
import requests

from tests.utils import TestImageFactory


BASE_URL = "http://localhost:8002"


def upload(jpeg):
    response = requests.post(
        f"{BASE_URL}/validate", files={"image": ("test.jpg", jpeg, "image/jpeg")}, timeout=15
    )
    assert response.status_code == 200, response.text
    return response.json()


class TestIntegrationEdgeCases:
    @pytest.fixture
    def sample_image_bytes(self, encode_jpeg):
        rng = np.random.default_rng(41)
        return encode_jpeg(rng.integers(0, 256, (100, 100, 3), dtype=np.uint8))

    def test_variance_L_units_in_response(self, sample_image_bytes):
        variance = upload(sample_image_bytes)["background"]["variance_L"]
        assert 0 <= variance <= 255**2

    def test_percentages_in_response(self, sample_image_bytes):
        body = upload(sample_image_bytes)
        glare = body["glare_shadows"]
        for value in (glare["glare_pct"], glare["shadow_pct"], body["occlusion"]["occlusion_pct"]):
            assert 0 <= value <= 100

    def test_response_metadata_fields(self, sample_image_bytes):
        body = upload(sample_image_bytes)
        assert body["trace_id"].startswith("trace_")
        assert body["ruleset_version"] and len(body["ruleset_checksum"]) == 16
        assert body["status"] in {"Valid", "Invalid", "Unsure"}
        assert isfinite(body["processing_time_ms"]) and body["processing_time_ms"] > 0

    def test_error_format_unified(self):
        response = requests.post(
            f"{BASE_URL}/validate", files={"image": ("test.txt", b"not an image", "text/plain")},
            timeout=10,
        )
        assert response.status_code == 400
        body = response.json()
        assert body["error_code"] == "INVALID_IMAGE"
        assert body["message"] == "Unable to decode image"
        assert body["details"] == {}

    def test_contrast_edge_case(self, sample_image_bytes):
        contrast = upload(sample_image_bytes)["contrast"]
        assert contrast["status"] in {"Valid", "Unsure"}
        assert 0 <= contrast["delta_mu_L"] <= 1

    def test_occlusion_unsure_bin(self, client, validate_jpeg, flat_bg_image_factory, monkeypatch):
        validator = client.app.state.validation_service.occlusion_validator
        monkeypatch.setattr(validator, "edge_ignore_ratio", 0)
        region = np.full((100, 100), 255, dtype=np.uint8)
        hands = np.zeros_like(region)
        hands[:3, :] = 255
        empty = np.zeros_like(region)
        masks = {"clothes": region, "hands": hands, "hair": empty, "items": empty}
        monkeypatch.setattr(validator, "_get_mask", lambda context, name: masks[name])
        jpeg = flat_bg_image_factory(noise=0, size=(100, 100)).getvalue()
        occlusion = validate_jpeg(jpeg)["occlusion"]
        assert occlusion["occlusion_pct"] == 3.0
        assert occlusion["status"] == "Unsure"

    def test_metrics_endpoint(self, sample_image_bytes):
        before = requests.get(f"{BASE_URL}/metrics", timeout=5)
        assert before.status_code == 200, before.text
        upload(sample_image_bytes)
        after = requests.get(f"{BASE_URL}/metrics", timeout=5)
        assert after.status_code == 200, after.text
        previous, current = before.json(), after.json()
        assert current["total_requests"] - previous["total_requests"] == 1
        assert current["successful_requests"] - previous["successful_requests"] == 1
        assert current["failed_requests"] == previous["failed_requests"]
        assert isfinite(current["avg_processing_time_ms"]) and current["avg_processing_time_ms"] > 0
        assert 0 <= current["error_rate"] <= 1
        assert set(current["status_counts"]) == {"Valid", "Invalid", "Unsure"}

    def test_api_integration(self):
        health = requests.get(f"{BASE_URL}/health", timeout=5)
        assert health.status_code == 200
        assert health.json()["status"] == "unknown"
        config_response = requests.get(f"{BASE_URL}/config", timeout=5)
        assert config_response.status_code == 200
        config = config_response.json()

        jpeg = TestImageFactory.create_image_bytes(width=200, height=200, color=(240, 240, 240))
        body = upload(jpeg)
        assert body["ruleset_version"] == config["ruleset_version"]
        assert body["ruleset_checksum"] == config["ruleset_checksum"]
        assert body["presence"]["status"] == body["status"] == "Invalid"
        assert body["background"]["variance_L"] == 0
