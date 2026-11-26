"""Fixtures for integration tests of the configured validation service."""
import pytest
from src.config.config import Config
from src.validation_service import ValidationService
from tests.utils import TestImageFactory, TestDataFactory, TestAssertions, TestUtils, TestAssertionUtils

__all__ = ['TestImageFactory', 'TestDataFactory', 'TestAssertions', 'TestUtils', 'TestAssertionUtils']

@pytest.fixture(scope="session")
def config():
    """Provide the configured validation settings."""
    return Config()

@pytest.fixture(scope="session")
def validation_service(config):
    """Provide a validation service using the test configuration."""
    return ValidationService(config, artifacts=None)

@pytest.fixture
def temp_files():
    """Track temporary paths for cleanup after the test."""
    files = []
    yield files
    for f in files:
        if f and TestUtils.file_exists(f):
            TestUtils.delete_file(f)

@pytest.fixture(scope="session")
def validator_config():
    """Provide the validator config used by the tests."""
    return {
        'background_min_mean_L': 200.0,
        'background_max_var_L': 0.047,
        'contrast_delta_mu_L': 0.30,
        'glare_shadows_max_glare_pct': 0.05,
        'glare_shadows_max_shadow_pct': 0.05,
        'occlusion_valid_max': 0.02,
        'occlusion_unsure_max': 0.05
    }

def pytest_configure(config):
    config.addinivalue_line("markers", "integration_test: mark test as an integration test")
    config.addinivalue_line("markers", "performance_test(timeout): mark test as a performance test with a timeout in seconds")
    config.addinivalue_line("markers", "api_test: mark test as an API integration test")


@pytest.fixture
def catalog_jpeg():
    """Read the JPEG shipped with the portfolio."""
    from pathlib import Path

    return (Path(__file__).resolve().parents[2] / "examples" / "catalog.jpg").read_bytes()


@pytest.fixture
def validate_jpeg(client):
    """Submit encoded bytes to the in-process validation endpoint."""
    def validate(jpeg, *, route="/validate", filename="test.jpg"):
        response = client.post(route, files={"image": (filename, jpeg, "image/jpeg")})
        assert response.status_code == 200, response.text
        return response.json()

    return validate


@pytest.fixture
def encode_jpeg():
    """Encode a synthetic RGB array for HTTP tests."""
    from io import BytesIO
    from PIL import Image

    def encode(rgb):
        data = BytesIO()
        Image.fromarray(rgb).save(data, format="JPEG")
        return data.getvalue()

    return encode
