"""Check timing and deltas in the service's HTTP metrics."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import isfinite

from tests.utils import TestImageFactory


def metrics(client):
    response = client.get("/metrics")
    assert response.status_code == 200, response.text
    return response.json()


class TestMetricsPerformance:
    def test_metrics_endpoint_structure(self, client):
        body = metrics(client)
        for count in ("total_requests", "successful_requests", "failed_requests"):
            assert type(body[count]) is int and body[count] >= 0
        assert isfinite(body["avg_processing_time_ms"])
        assert 0 <= body["error_rate"] <= 1
        assert set(body["status_counts"]) == {"Valid", "Invalid", "Unsure"}

    def test_metrics_after_multiple_requests(self, client, validate_jpeg, catalog_jpeg):
        before = metrics(client)
        for _ in range(3):
            validate_jpeg(catalog_jpeg)
        after = metrics(client)
        assert after["total_requests"] - before["total_requests"] == 3
        assert after["successful_requests"] - before["successful_requests"] == 3
        assert after["failed_requests"] == before["failed_requests"]

    def test_processing_time_metrics(self, client, validate_jpeg, catalog_jpeg):
        before = metrics(client)
        response = validate_jpeg(catalog_jpeg)
        after = metrics(client)
        time_before = before["avg_processing_time_ms"] * before["total_requests"]
        time_after = after["avg_processing_time_ms"] * after["total_requests"]
        assert 0 < response["processing_time_ms"] == time_after - time_before

    def test_status_distribution_metrics(self, client, validate_jpeg, catalog_jpeg):
        before = metrics(client)["status_counts"]
        bodies = [validate_jpeg(jpeg) for jpeg in (catalog_jpeg, TestImageFactory.create_image_bytes())]
        after = metrics(client)["status_counts"]
        expected = Counter(body["status"] for body in bodies)
        assert bodies[0]["status"] == "Invalid"
        assert {status: after[status] - before[status] for status in before} == {
            status: expected[status] for status in before
        }

    def test_processing_time_within_limits(self, validate_jpeg, catalog_jpeg):
        duration = validate_jpeg(catalog_jpeg)["processing_time_ms"]
        assert isfinite(duration) and duration > 0

    def test_metrics_json_format(self, client):
        response = client.get("/metrics")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
        assert set(response.json()) == {
            "total_requests", "successful_requests", "failed_requests",
            "avg_processing_time_ms", "error_rate", "status_counts",
        }

    def test_error_rate_metrics(self, client):
        before = metrics(client)
        response = client.post("/validate", files={"image": ("invalid.txt", b"not image", "text/plain")})
        assert response.status_code == 400
        assert response.json()["error_code"] == "INVALID_IMAGE"
        after = metrics(client)
        assert after == before
        assert after["successful_requests"] == before["successful_requests"]

    def test_health_metrics(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        performance = response.json()["performance"]
        assert isfinite(performance["recent_avg_time_ms"]) and performance["recent_avg_time_ms"] >= 0
        assert 0 <= performance["error_rate"] <= 1

    def test_metrics_consistency(self, client, validate_jpeg, catalog_jpeg):
        validate_jpeg(catalog_jpeg)
        first = metrics(client)
        assert first == metrics(client)
        assert first["total_requests"] == first["successful_requests"] + first["failed_requests"]
        assert sum(first["status_counts"].values()) == first["successful_requests"]

    def test_performance_under_load(self, client, validate_jpeg):
        images = [TestImageFactory.create_image_bytes(color=(gray, gray, gray)) for gray in (160, 180, 200)]
        before = metrics(client)
        with ThreadPoolExecutor(max_workers=3) as pool:
            bodies = list(pool.map(validate_jpeg, images, timeout=20))
        assert all(isfinite(body["processing_time_ms"]) and body["processing_time_ms"] > 0 for body in bodies)
        assert metrics(client)["successful_requests"] - before["successful_requests"] == len(images)
