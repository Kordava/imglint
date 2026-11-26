"""Exercise the running ImgLint application over HTTP."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from math import isfinite

import pytest
import requests
from PIL import Image

from tests.utils import TestImageFactory


BASE_URL = "http://localhost:8002"
VERDICTS = {"Valid", "Invalid", "Unsure"}
RULES = ("background", "contrast", "glare_shadows", "occlusion", "anatomy", "presence", "hands_in_pocket")


def assert_validation(response):
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] in VERDICTS
    assert all(body[rule]["status"] in VERDICTS for rule in RULES)
    assert isfinite(body["processing_time_ms"]) and body["processing_time_ms"] > 0
    return body


def upload(jpeg, filename="input.jpg", content_type="image/jpeg", timeout=20):
    return requests.post(
        f"{BASE_URL}/validate", files={"image": (filename, jpeg, content_type)}, timeout=timeout
    )


def jpeg(width=512, height=512, color=(255, 255, 255)):
    return TestImageFactory.create_image_bytes(width=width, height=height, color=color)


class TestAPIIntegration:
    def test_health_endpoint(self):
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "unknown"
        assert body["service"] == "Image Validation Service"
        assert body["version"] == "1.0.0"
        for feature in ("background_validation", "contrast_validation",
                        "glare_shadows_validation", "occlusion_validation"):
            assert body["features"][feature] is True

    def test_validate_endpoint_simple_image(self):
        body = assert_validation(upload(jpeg()))
        assert body["background"]["mean_L"] == pytest.approx(255.0)

    def test_validate_endpoint_with_objects(self):
        image = TestImageFactory.create_image_with_objects(width=512, height=512)
        stream = BytesIO()
        Image.fromarray(image).save(stream, format="JPEG")
        image_bytes = stream.getvalue()
        body = assert_validation(upload(image_bytes))
        assert body["background"]["mean_L"] > 0
        assert body["contrast"]["delta_mu_L"] >= 0

    @pytest.mark.parametrize("size", [(100, 100), (512, 512), (1024, 1024)])
    def test_validate_endpoint_different_sizes(self, size):
        assert_validation(upload(jpeg(*size)))

    def test_validate_endpoint_performance(self):
        assert_validation(upload(jpeg(2000, 2000), timeout=30))

    def test_validate_endpoint_error_handling(self):
        response = upload(b"not an image")
        assert response.status_code == 400
        body = response.json()
        assert body["error_code"] == "INVALID_IMAGE"
        assert body["message"] == "Unable to decode image"
        assert body["details"] == {}

    def test_validate_endpoint_missing_file(self):
        response = requests.post(f"{BASE_URL}/validate", timeout=10)
        assert response.status_code == 422
        body = response.json()
        assert body["error_code"] == "INVALID_IMAGE"
        assert body["message"] == "Invalid request parameters"
        assert body["details"] == {
            "validation_errors": [{"loc": ["body", "image"], "type": "missing", "msg": "Field required"}]
        }

    def test_validate_endpoint_wrong_content_type(self):
        assert_validation(upload(jpeg(), filename="input.txt", content_type="text/plain"))

    def test_validate_endpoint_large_file(self):
        assert_validation(upload(jpeg(4000, 4000), timeout=60))

    def test_validate_endpoint_multiple_requests(self):
        for gray in (210, 230, 250):
            body = assert_validation(upload(jpeg(color=(gray, gray, gray))))
            assert body["image_id"]

    def test_validate_endpoint_concurrent_requests(self):
        images = [jpeg(color=(gray, gray, gray)) for gray in (50, 170, 240)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            bodies = [assert_validation(response) for response in pool.map(upload, images, timeout=30)]
        assert len({body["trace_id"] for body in bodies}) == len(images)

    def test_validate_endpoint_response_format(self):
        body = assert_validation(upload(jpeg()))
        assert isinstance(body["image_id"], str) and body["image_id"]
        assert isinstance(body["trace_id"], str) and body["trace_id"].startswith("trace_")
        assert isinstance(body["ruleset_version"], str) and body["ruleset_version"]
        assert len(body["ruleset_checksum"]) == 16

    def test_validate_endpoint_with_various_images(self):
        for width, height, gray in ((512, 512, 240), (512, 512, 50), (256, 256, 200), (1024, 1024, 255)):
            assert_validation(upload(jpeg(width, height, color=(gray, gray, gray))))
