"""Check repeatability, malformed uploads, and the published API contract."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
import base64
import os

import httpx
import pytest
import json
import jsonschema
import pathlib
from datetime import datetime, timedelta
import numpy as np
import yaml

from src.api.app import create_app
from src.config import config as settings, hot_reload


def assert_error_response(client, response, route, status_code, message):
    assert response.status_code == status_code, response.text
    body = response.json()
    assert set(body) == {"error_code", "message", "details", "timestamp", "trace_id"}
    assert body["error_code"] == "INVALID_IMAGE"
    assert body["message"] == message
    assert body["trace_id"]
    assert datetime.fromisoformat(body["timestamp"]).utcoffset() == timedelta(0)

    schema_path = pathlib.Path(__file__).resolve().parents[2] / "error_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.Draft7Validator(schema, format_checker=jsonschema.FormatChecker()).validate(body)

    openapi_response = client.get("/openapi.json")
    assert openapi_response.status_code == 200
    openapi = openapi_response.json()
    operation = openapi["paths"][route]["post"]
    content = operation["responses"][str(status_code)]["content"]
    response_schema = content["application/json"]["schema"]
    assert response_schema["$ref"] == "#/components/schemas/ValidationError"
    jsonschema.Draft202012Validator(
        {**response_schema, "components": openapi["components"]}
    ).validate(body)
    return body["details"]


def stable_result(result):
    varying_fields = {"timestamp", "trace_id", "image_id", "processing_time_ms"}
    return {key: value for key, value in result.items() if key not in varying_fields}


class TestRobustnessFinal:
    """Tests for robustness final."""
    
    def test_contrast_monotonic(self, client, validate_jpeg, encode_jpeg, monkeypatch):
        validator = client.app.state.validation_service.contrast_validator
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[25:75, 25:75] = 255
        monkeypatch.setattr(validator, "_get_clothing_roi", lambda image, context: mask)
        results = []
        for intensity in (255, 238, 127):
            rgb = np.full((100, 100, 3), 255, dtype=np.uint8)
            rgb[mask > 0] = intensity
            results.append(validate_jpeg(encode_jpeg(rgb))["contrast"]["status"])
        assert results == ["Invalid", "Unsure", "Valid"]

    def test_occlusion_monotonic(self, client, validate_jpeg, flat_bg_image_factory, monkeypatch):
        validator = client.app.state.validation_service.occlusion_validator
        monkeypatch.setattr(validator, "edge_ignore_ratio", 0)
        jpeg = flat_bg_image_factory(noise=0, size=(100, 100)).getvalue()
        for rows, expected in ((1, "Valid"), (3, "Unsure"), (6, "Invalid")):
            clothes = np.full((100, 100), 255, dtype=np.uint8)
            empty = np.zeros_like(clothes)
            hands = empty.copy()
            hands[:rows, :] = 255
            masks = {"clothes": clothes, "hands": hands, "hair": empty, "items": empty}
            monkeypatch.setattr(validator, "_get_mask", lambda context, name: masks[name])
            occlusion = validate_jpeg(jpeg)["occlusion"]
            assert occlusion["status"] == expected
            assert occlusion["occlusion_pct"] == occlusion["hands_pct"] == rows

    def test_glare_shadows_monotonic(self, client, validate_jpeg, flat_bg_image_factory, monkeypatch):
        validator = client.app.state.validation_service.glare_shadows_validator
        mask = np.full((100, 100), 255, dtype=np.uint8)
        monkeypatch.setattr(validator, "_get_clothes_mask", lambda image, person: mask)
        jpeg = flat_bg_image_factory(mean_L=180, noise=0, size=(100, 100)).getvalue()
        for share, expected in ((0.0, "Valid"), (0.00076, "Unsure"), (0.002, "Invalid")):
            monkeypatch.setattr(validator, "_detect_shadows", lambda *args: (share, {}))
            shadows = validate_jpeg(jpeg)["glare_shadows"]
            assert shadows["status"] == expected
            assert shadows["shadow_pct"] == pytest.approx(share * 100)

    def test_idempotent_same_input(self, validate_jpeg, catalog_jpeg):
        first = validate_jpeg(catalog_jpeg)
        second = validate_jpeg(catalog_jpeg)
        assert first["trace_id"] != second["trace_id"]
        assert stable_result(first) == stable_result(second)

    def test_deterministic_with_seed(self, validate_jpeg, encode_jpeg):
        def generated_jpeg(seed):
            rng = np.random.default_rng(seed)
            noise = rng.integers(-8, 9, size=(100, 100, 1))
            rgb = np.broadcast_to((200 + noise).astype(np.uint8), (100, 100, 3))
            return encode_jpeg(rgb)

        first, second = generated_jpeg(17), generated_jpeg(17)
        assert first == second
        assert stable_result(validate_jpeg(first)) == stable_result(validate_jpeg(second))

    def test_error_invalid_mime(self, client, catalog_jpeg):
        route = "/validate"
        good = client.post(route, files={"image": ("image.txt", catalog_jpeg, "text/plain")})
        assert good.status_code == 200 and good.json()["status"] == "Invalid"
        bad = client.post(route, files={"image": ("image.jpg", b"not a JPEG", "image/jpeg")})
        assert assert_error_response(client, bad, route, 400, "Unable to decode image") == {}

    @pytest.mark.parametrize("route", ["/validate", "/validate/cascade"])
    def test_error_truncated_jpeg(self, client, route):
        """Return a structured error when the JPEG decoder rejects truncated bytes."""
        truncated_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01"

        response = client.post(route, files={"image": ("x.jpg", truncated_jpeg, "image/jpeg")})
        assert assert_error_response(client, response, route, 400, "Unable to decode image") == {}

    @pytest.mark.parametrize("route", ["/validate", "/validate/cascade"])
    def test_error_empty_file(self, client, route):
        """Return a structured error when the decoder rejects an empty buffer."""
        response = client.post(route, files={"image": ("empty.jpg", b"", "image/jpeg")})
        assert assert_error_response(client, response, route, 400, "Unable to decode image") == {}
    
    def test_error_file_too_large(self, validate_jpeg):
        from pydantic import ValidationError
        from src.config.config import PerformanceConfig
        from tests.utils import TestImageFactory

        with pytest.raises(ValidationError) as error:
            PerformanceConfig(max_file_size_mb=0)
        assert error.value.errors()[0]["loc"] == ("max_file_size_mb",)

        jpeg = TestImageFactory.create_image_bytes(width=1500, height=1500)
        result = validate_jpeg(jpeg)
        assert result["background"]["mean_L"] == 255
        assert result["processing_time_ms"] > 0

    def test_error_too_small_image(self, validate_jpeg, small_image_factory):
        result = validate_jpeg(small_image_factory((8, 8)).getvalue())
        assert result["background"]["mean_L"] > 0
        assert result["presence"]["status"] == "Invalid"

    def test_response_matches_api_schema(self, client):
        """Check each validation endpoint against its documented response."""
        image = (pathlib.Path(__file__).resolve().parents[2] / "examples" / "catalog.jpg").read_bytes()
        openapi_response = client.get("/openapi.json")
        assert openapi_response.status_code == 200
        openapi = openapi_response.json()
        components = openapi["components"]

        for route in ("/validate", "/validate/cascade"):
            response = client.post(route, files={"image": ("catalog.jpg", image, "image/jpeg")})
            assert response.status_code == 200, route
            body = response.json()
            content = openapi["paths"][route]["post"]["responses"]["200"]["content"]
            response_schema = content["application/json"]["schema"]
            model_name = response_schema["$ref"].rsplit("/", 1)[-1]
            assert body.keys() == components["schemas"][model_name]["properties"].keys(), route
            jsonschema.Draft202012Validator({**response_schema, "components": components}).validate(body)

    def test_error_matches_error_schema(self, client):
        """Validate the error when a correctly named upload contains non-image data."""
        route = "/validate"
        response = client.post(route, files={"image": ("invalid.txt", b"not image", "text/plain")})
        assert assert_error_response(client, response, route, 400, "Unable to decode image") == {}

    @pytest.mark.parametrize(
        ("route", "request_args", "location", "error_type"),
        [
            ("/validate", {}, ["body", "image"], "missing"),
            ("/validate/cascade", {}, ["body", "image"], "missing"),
            ("/validate/batch", {"json": {}}, ["body", "images"], "missing"),
            ("/validate/batch", {"json": {"images": [83476291]}}, ["body", "images", 0], "string_type"),
            (
                "/validate/batch",
                {"content": b"{", "headers": {"content-type": "application/json"}},
                ["body", 1],
                "json_invalid",
            ),
        ],
    )
    def test_request_errors_match_error_schema(self, client, route, request_args, location, error_type):
        """Publish structured 422 responses without rejected inputs or validation context."""
        response = client.post(route, **request_args)
        details = assert_error_response(client, response, route, 422, "Invalid request parameters")

        assert set(details) == {"validation_errors"}
        error, = details["validation_errors"]
        assert set(error) == {"loc", "type", "msg"}
        assert error["loc"] == location
        assert error["type"] == error_type
        assert isinstance(error["msg"], str) and error["msg"]
        assert "83476291" not in response.text
    
    def test_metadata_presence(self, client, validate_jpeg, catalog_jpeg):
        first = validate_jpeg(catalog_jpeg, route="/validate")
        cascade = validate_jpeg(catalog_jpeg, route="/validate/cascade")
        config = client.get("/config").json()
        assert first["trace_id"] != cascade["trace_id"]
        for result in (first, cascade):
            assert datetime.fromisoformat(result["timestamp"])
            assert result["image_id"]
            assert result["trace_id"].startswith("trace_")
            assert result["ruleset_checksum"] == config["ruleset_checksum"]
            assert result["ruleset_version"] == config["ruleset_version"]
            assert isfinite(result["processing_time_ms"]) and result["processing_time_ms"] > 0

    def test_metrics_after_requests(self, client, validate_jpeg, catalog_jpeg):
        before = client.get("/metrics").json()
        for route in ("/validate", "/validate/cascade"):
            assert validate_jpeg(catalog_jpeg, route=route)["status"] == "Invalid"
        after = client.get("/metrics").json()
        for key in ("total_requests", "successful_requests"):
            assert after[key] - before[key] == 2
        assert after["status_counts"]["Invalid"] - before["status_counts"]["Invalid"] == 2

    def test_config_missing_key_error(self):
        config = settings.Config(_thresholds_contents=b"performance: {downscale_to: 512}")
        assert config.performance.downscale_to == 512
        assert config.performance.max_file_size_mb == 16

    def test_hot_reload_affects_checksum(self, tmp_path, monkeypatch, caplog):
        """Use each published ruleset consistently and recover from bad edits."""
        original = settings.THRESHOLDS_PATH.read_bytes()
        image = (settings.THRESHOLDS_PATH.parent / "examples/catalog.jpg").read_bytes()
        rules_path = tmp_path / "thresholds.yaml"
        rules_path.write_bytes(original)
        timestamp = rules_path.stat().st_mtime_ns

        def replace_rules(contents):
            pending = tmp_path / "thresholds.next.yaml"
            pending.write_bytes(contents)
            os.utime(pending, ns=(timestamp, timestamp))
            pending.replace(rules_path)

        monkeypatch.setattr(settings, "THRESHOLDS_PATH", rules_path)
        monkeypatch.setattr(hot_reload, "POLL_INTERVAL", 0.05)
        monkeypatch.setenv("VZ_HOT_RELOAD_ENABLED", "true")
        app = create_app(settings.Config())

        async def wait_until(condition):
            async def observe():
                while not condition():
                    await asyncio.sleep(0.02)

            await asyncio.wait_for(observe(), timeout=5)

        async def exercise():
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    active = app.state.validation_service
                    initial = (await client.get("/config")).json()
                    assert initial["hot_reload_enabled"] is True
                    initial_checksum = initial["ruleset_checksum"]
                    assert len(initial_checksum) == 16

                    async def validate(checksum, background_status):
                        for route in ("/validate", "/validate/cascade"):
                            response = await client.post(
                                route, files={"image": ("catalog.jpg", image, "image/jpeg")}
                            )
                            assert response.status_code == 200, response.text
                            result = response.json()
                            assert result["background"]["status"] == background_status
                            assert result["ruleset_checksum"] == checksum

                    await validate(initial_checksum, "Valid")
                    rules = yaml.safe_load(original)
                    rules["background"]["min_mean_L"] = 255
                    changed = yaml.safe_dump(rules, sort_keys=False).encode()
                    replace_rules(changed)
                    await wait_until(lambda: app.state.validation_service is not active)
                    active = app.state.validation_service
                    checksum = (await client.get("/config")).json()["ruleset_checksum"]
                    assert checksum != initial_checksum
                    assert (await client.get("/metrics")).json()["total_requests"] == 2
                    await validate(checksum, "Invalid")

                    encoded = base64.b64encode(image).decode()
                    response = await client.post("/validate/batch", json={"images": [encoded] * 2})
                    assert response.status_code == 200, response.text
                    results = response.json()["results"]
                    assert len(results) == 2
                    assert {result["ruleset_checksum"] for result in results} == {checksum}
                    assert {result["background"]["status"] for result in results} == {"Invalid"}

                    caplog.clear()
                    replace_rules(b"# Equivalent rules\n" + changed)
                    # Wait for a real reload attempt after the equivalent edit.
                    await wait_until(
                        lambda: any(
                            record.message == "Built validator queue with 7 validators"
                            for record in caplog.records
                        )
                    )
                    for invalid in (b"background: [", b"background: {min_mean_L: 256}", None):
                        caplog.clear()
                        if invalid is None:
                            rules_path.unlink()
                        else:
                            replace_rules(invalid)
                        await wait_until(
                            lambda: any(record.name == hot_reload.__name__ for record in caplog.records)
                        )
                        assert app.state.validation_service is active
                        assert (await client.get("/config")).json()["ruleset_checksum"] == checksum
                        await validate(checksum, "Invalid")

                    replace_rules(original)
                    await wait_until(lambda: app.state.validation_service is not active)
                    assert (await client.get("/config")).json()["ruleset_checksum"] == initial_checksum
                    await validate(initial_checksum, "Valid")
                    assert (await client.get("/metrics")).json()["total_requests"] == 14

        caplog.set_level("INFO", logger="src.validators.configurable_cascade_validator")
        asyncio.run(exercise())

    def test_edge_case_boundaries(self, client, validate_jpeg, flat_bg_image_factory, monkeypatch):
        validator = client.app.state.validation_service.contrast_validator
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[25:75, 25:75] = 255
        monkeypatch.setattr(validator, "_get_clothing_roi", lambda image, context: mask)
        jpeg = flat_bg_image_factory(noise=0, size=(100, 100)).getvalue()
        for p50, expected in ((10, "Invalid"), (11, "Unsure"), (12, "Valid")):
            monkeypatch.setattr(validator, "_compute_border_contrast", lambda *args: {
                "contrast_border_deltaE_p50": p50, "contrast_border_deltaE_p90": p50 + 1,
            })
            assert validate_jpeg(jpeg)["contrast"]["status"] == expected

    def test_concurrent_requests_stability(self, validate_jpeg, catalog_jpeg):
        baseline = stable_result(validate_jpeg(catalog_jpeg))
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(validate_jpeg, [catalog_jpeg] * 3, timeout=30))
        assert all(stable_result(result) == baseline for result in results)
        assert len({result["trace_id"] for result in results}) == len(results)
