"""Check the units and schema of responses from the validation application."""

from datetime import datetime
import json
from math import isfinite
from pathlib import Path
from unittest.mock import Mock

import jsonschema
import pytest
from pydantic import ValidationError

from src.config.config import PerformanceConfig

ROOT = Path(__file__).resolve().parents[2]


class TestUnitsAndSchemas:
    def test_background_variance_units(self, client, validate_jpeg, catalog_jpeg, monkeypatch):
        validator = client.app.state.validation_service.background_validator
        validate_background = Mock(wraps=validator.validate)

        def capture(*args, **kwargs):
            result = validate_background(*args, **kwargs)
            capture.metrics = result[1]
            return result

        monkeypatch.setattr(validator, "validate", capture)
        variance = validate_jpeg(catalog_jpeg)["background"]["variance_L"]
        assert variance > 0
        assert variance == pytest.approx(capture.metrics["variance_L"] * 255**2)
        validate_background.assert_called_once()

    def test_percentages_units(self, validate_jpeg, catalog_jpeg):
        result = validate_jpeg(catalog_jpeg)
        occlusion = result["occlusion"]
        glare = result["glare_shadows"]
        assert 0 < occlusion["occlusion_pct"] <= 100
        for value in (glare["glare_pct"], glare["shadow_pct"], occlusion["hands_pct"],
                      occlusion["hair_pct"], occlusion["items_pct"]):
            assert isinstance(value, (int, float)) and 0 <= value <= 100

    def test_luminance_units(self, validate_jpeg, flat_bg_image_factory):
        white = validate_jpeg(flat_bg_image_factory(mean_L=255, noise=0).getvalue())
        black = validate_jpeg(flat_bg_image_factory(mean_L=0, noise=0).getvalue())
        assert white["background"]["mean_L"] == 255.0
        assert black["background"]["mean_L"] == 0.0

    def test_contrast_units(self, validate_jpeg, catalog_jpeg):
        contrast = validate_jpeg(catalog_jpeg)["contrast"]
        assert set(contrast) == {"status", "delta_mu_L"}
        assert isinstance(contrast["delta_mu_L"], (int, float))
        assert 0 <= contrast["delta_mu_L"] <= 1

    def test_anatomy_units(self, validate_jpeg, catalog_jpeg):
        anatomy = validate_jpeg(catalog_jpeg)["anatomy"]
        for key in ("pose_confidence", "symmetry_score"):
            assert isinstance(anatomy[key], (int, float)) and 0 <= anatomy[key] <= 1
        assert type(anatomy["fingers_visible_count"]) is int
        assert 0 <= anatomy["fingers_visible_count"] <= 10

    def test_response_conforms_to_api_schema(self, client, catalog_jpeg):
        """Validate the documented example and the response for the included JPEG."""
        schema = json.loads((ROOT / "api_schema.json").read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator(schema)
        validator.check_schema(schema)
        validator.validate(json.loads((ROOT / "examples" / "catalog-response.json").read_text(encoding="utf-8")))

        response = client.post("/validate", files={"image": ("catalog.jpg", catalog_jpeg, "image/jpeg")})
        assert response.status_code == 200
        body = response.json()
        assert body.keys() == schema["properties"].keys()
        validator.validate(body)

    def test_error_schema_unsupported_format(self, client):
        schema = json.loads((ROOT / "error_schema.json").read_text(encoding="utf-8"))
        response = client.post("/validate", files={"image": ("x.txt", b"not an image", "text/plain")})
        assert response.status_code == 400
        body = response.json()
        jsonschema.Draft7Validator(schema, format_checker=jsonschema.FormatChecker()).validate(body)
        assert body["error_code"] == "INVALID_IMAGE"
        assert body["message"] == "Unable to decode image"

    def test_error_schema_file_too_large(self):
        assert PerformanceConfig(max_file_size_mb=100).max_file_size_mb == 100
        with pytest.raises(ValidationError) as error:
            PerformanceConfig(max_file_size_mb=101)
        assert error.value.errors()[0]["loc"] == ("max_file_size_mb",)

    def test_metadata_presence(self, client, validate_jpeg, catalog_jpeg):
        body = validate_jpeg(catalog_jpeg)
        config = client.get("/config").json()
        assert datetime.fromisoformat(body["timestamp"])
        assert body["image_id"] and body["trace_id"].startswith("trace_")
        assert body["ruleset_checksum"] == config["ruleset_checksum"]
        assert body["ruleset_version"] == config["ruleset_version"]
        assert isfinite(body["processing_time_ms"]) and body["processing_time_ms"] > 0
        assert body["status"] == "Invalid"

    def test_metrics_counters_increase(self, client, validate_jpeg, catalog_jpeg):
        before = client.get("/metrics").json()
        for _ in range(3):
            assert validate_jpeg(catalog_jpeg)["status"] == "Invalid"
        after = client.get("/metrics").json()
        assert after["total_requests"] - before["total_requests"] == 3
        assert after["successful_requests"] - before["successful_requests"] == 3
        assert after["status_counts"]["Invalid"] - before["status_counts"]["Invalid"] == 3

    def test_exif_orientation_handling(self, validate_jpeg, exif_rotated_image_factory, validation_service):
        jpeg = exif_rotated_image_factory(orientation=6).getvalue()
        assert validation_service._bytes_to_image(jpeg).shape == (200, 300, 3)
        assert validate_jpeg(jpeg)["background"]["mean_L"] > 0

    def test_small_image_handling(self, validate_jpeg, small_image_factory):
        result = validate_jpeg(small_image_factory(size=(64, 48)).getvalue())
        assert result["background"]["mean_L"] > 0
        assert result["presence"]["status"] == "Invalid"
        assert result["processing_time_ms"] > 0

    def test_monotonic_background_with_noise(self, validate_jpeg, flat_bg_image_factory):
        uniform = validate_jpeg(flat_bg_image_factory(mean_L=220, noise=0).getvalue())
        textured = validate_jpeg(flat_bg_image_factory(mean_L=220, noise=8).getvalue())
        assert uniform["background"]["variance_L"] == 0
        assert 0 < textured["background"]["variance_L"] < 1000
        assert abs(textured["background"]["mean_L"] - uniform["background"]["mean_L"]) < 10
