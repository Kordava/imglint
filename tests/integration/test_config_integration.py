"""Check the settings published by the service and the files it loads."""

import re

import pytest
from pydantic import ValidationError

from src.config.config import Config, THRESHOLDS_PATH


class TestConfigIntegration:
    def test_config_endpoint_returns_valid_config(self, client):
        response = client.get("/config")
        assert response.status_code == 200
        body = response.json()
        assert isinstance(body["anatomy_strict"], bool)
        assert isinstance(body["hot_reload_enabled"], bool)
        assert body["ruleset_version"]
        assert re.fullmatch(r"[a-f0-9]{16}", body["ruleset_checksum"])

    def test_ruleset_version_and_checksum_consistency(self, client, validate_jpeg, catalog_jpeg):
        config = client.get("/config").json()
        result = validate_jpeg(catalog_jpeg)
        assert result["ruleset_version"] == config["ruleset_version"]
        assert result["ruleset_checksum"] == config["ruleset_checksum"]

    def test_config_loading_from_thresholds_yaml(self, client):
        settings = client.app.state.validation_service.config
        assert settings.thresholds_contents == THRESHOLDS_PATH.read_bytes()
        assert settings.background.min_mean_L == 120
        assert settings.performance.downscale_to == 384

    def test_hot_reload_status_endpoint(self, client):
        response = client.get("/config")
        assert response.status_code == 200
        assert response.json()["hot_reload_enabled"] is client.app.state.validation_service.config.hot_reload_enabled

    def test_config_validation_errors(self):
        with pytest.raises(ValidationError) as exc:
            Config(_thresholds_contents=b"background: {min_mean_L: -1}")
        assert exc.value.errors()[0]["loc"] == ("min_mean_L",)

    def test_config_consistency_across_requests(self, client, validate_jpeg, catalog_jpeg):
        before = client.get("/config")
        validate_jpeg(catalog_jpeg)
        after = client.get("/config")
        assert before.status_code == after.status_code == 200
        assert before.json() == after.json()

    def test_config_schema_validation(self, client):
        openapi = client.get("/openapi.json").json()
        assert "200" in openapi["paths"]["/config"]["get"]["responses"]
        response = client.get("/config")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
        assert set(response.json()) == {"anatomy_strict", "hot_reload_enabled", "ruleset_version", "ruleset_checksum"}

    def test_config_performance_limits(self, client):
        performance = client.app.state.validation_service.config.performance
        assert performance.max_processing_time_ms == 2000
        assert performance.max_file_size_mb == 16
        assert performance.downscale_to == 384

    def test_config_feature_flags(self, client):
        features = client.app.state.validation_service.config.features
        assert client.get("/config").json()["anatomy_strict"] is features.anatomy_strict
        assert features.background_enabled and features.contrast_enabled

    def test_config_occlusion_bins_consistency(self, client):
        occlusion = client.app.state.validation_service.config.occlusion
        assert 0 <= occlusion.valid_max_pct == 0.02 < occlusion.invalid_min_pct == 0.03 <= 1
