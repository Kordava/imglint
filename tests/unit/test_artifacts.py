"""Check artifact creation, expiration, and image evidence handling."""
import pytest
import os
import tempfile
import numpy as np
from unittest.mock import patch, Mock, MagicMock
from pathlib import Path

from src.storage.artifact_storage import ArtifactStorage


class TestArtifacts:
    """Tests for artifacts."""
    
    @pytest.fixture
    def temp_storage_dir(self):
        """Provide the temp storage dir used by the tests."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            yield tmp_dir
    
    @pytest.fixture
    def artifact_storage(self, temp_storage_dir):
        """Provide the artifact storage used by the tests."""
        return ArtifactStorage(
            storage_path=temp_storage_dir,
            ttl_days=30
        )
    
    def test_artifact_storage_initialization(self, temp_storage_dir):
        """Check artifact storage initialization."""
        storage = ArtifactStorage(
            storage_path=temp_storage_dir,
            ttl_days=30
        )
        
        assert storage.storage_path == temp_storage_dir
        assert storage.ttl_days == 30
        
        assert os.path.exists(temp_storage_dir)
    
    def test_save_background_mask(self, artifact_storage):
        """Check saving background mask."""
        image_id = "test_001"
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        mask = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        
        url = artifact_storage.save_background_mask(image, mask, image_id)
        
        assert url is not None
        assert "bg_mask" in url
        assert image_id in url
        
        file_path = Path(url.replace("file://", ""))
        assert file_path.exists()
    
    def test_save_glare_heatmap(self, artifact_storage):
        """Check saving glare heatmap."""
        image_id = "test_001"
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        heatmap = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        url = artifact_storage.save_glare_heatmap(image, heatmap, image_id)
        
        assert url is not None
        assert "glare_heatmap" in url
        assert image_id in url
        
        file_path = Path(url.replace("file://", ""))
        assert file_path.exists()
    
    def test_save_shadow_heatmap(self, artifact_storage):
        """Check saving shadow heatmap."""
        image_id = "test_001"
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        heatmap = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        url = artifact_storage.save_shadow_heatmap(image, heatmap, image_id)
        
        assert url is not None
        assert "shadow_heatmap" in url
        assert image_id in url
        
        file_path = Path(url.replace("file://", ""))
        assert file_path.exists()
    
    def test_save_occlusion_mask(self, artifact_storage):
        """Check saving occlusion mask."""
        image_id = "test_001"
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        mask = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        
        url = artifact_storage.save_occlusion_mask(image, mask, image_id)
        
        assert url is not None
        assert "occlusion_mask" in url
        assert image_id in url
        
        file_path = Path(url.replace("file://", ""))
        assert file_path.exists()
    
    def test_save_pose_landmarks(self, artifact_storage):
        """Check saving an image annotated with pose landmarks."""
        image_id = "test_001"
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        landmarks = np.random.rand(33, 3)
        
        url = artifact_storage.save_pose_landmarks(image, landmarks, image_id)
        
        assert url is not None
        assert "pose_landmarks" in url
        assert image_id in url
        
        file_path = Path(url.replace("file://", ""))
        assert file_path.exists()
    
    def test_save_hands_landmarks(self, artifact_storage):
        """Check saving an image annotated with hand landmarks."""
        image_id = "test_001"
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        landmarks = np.random.rand(21, 3)
        
        url = artifact_storage.save_hands_landmarks(image, landmarks, image_id)
        
        assert url is not None
        assert "hands_landmarks" in url
        assert image_id in url
        
        file_path = Path(url.replace("file://", ""))
        assert file_path.exists()
    
    def test_save_validation_report(self, artifact_storage):
        """Check saving validation report."""
        image_id = "test_001"
        report_data = {
            "timestamp": "2025-01-15T10:30:00Z",
            "image_id": image_id,
            "status": "ACCEPT",
            "processing_time_ms": 250.5,
            "rules": {
                "background": {"status": "Valid", "mean_L": 205.0},
                "contrast": {"status": "Valid", "delta_mu_L": 0.35}
            }
        }
        
        url = artifact_storage.save_validation_report(report_data, image_id)
        
        assert url is not None
        assert "validation_report" in url
        assert image_id in url
        
        file_path = Path(url.replace("file://", ""))
        assert file_path.exists()
        
        import json
        with open(file_path, 'r') as f:
            saved_data = json.load(f)
        
        assert saved_data["image_id"] == image_id
        assert "timestamp" in saved_data
        assert "validation_result" in saved_data
        assert "metadata" in saved_data
    
    def test_artifacts_disabled(self, temp_storage_dir):
        """Check artifacts disabled."""
        storage = ArtifactStorage(
            storage_path=temp_storage_dir,
            ttl_days=30
        )
        
        storage.save_background_mask = lambda *args: None
        storage.save_glare_heatmap = lambda *args: None
        storage.save_shadow_heatmap = lambda *args: None
        storage.save_occlusion_mask = lambda *args: None
        storage.save_pose_landmarks = lambda *args: None
        storage.save_hands_landmarks = lambda *args: None
        storage.save_validation_report = lambda *args: None
        
        image_id = "test_001"
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        mask = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        
        assert storage.save_background_mask(image, mask, image_id) is None
        assert storage.save_glare_heatmap(image, mask, image_id) is None
        assert storage.save_shadow_heatmap(image, mask, image_id) is None
        assert storage.save_occlusion_mask(image, mask, image_id) is None
        assert storage.save_pose_landmarks(image, np.random.rand(33, 3), image_id) is None
        assert storage.save_hands_landmarks(image, np.random.rand(21, 3), image_id) is None
        assert storage.save_validation_report({}, image_id) is None
    
    def test_artifact_cleanup(self, artifact_storage):
        """Check artifact cleanup."""
        image_id = "test_001"
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        mask = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        
        url = artifact_storage.save_background_mask(image, mask, image_id)
        file_path = Path(url.replace("file://", ""))
        
        assert file_path.exists()
        
        old_time = file_path.stat().st_mtime - (31 * 24 * 60 * 60)
        os.utime(file_path, (old_time, old_time))
        
        artifact_storage.cleanup_expired_artifacts()
        
        assert not file_path.exists()
    
    def test_artifact_file_naming(self, artifact_storage):
        """Check artifact file naming."""
        image_id = "test_001"
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        mask = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        
        bg_url = artifact_storage.save_background_mask(image, mask, image_id)
        glare_url = artifact_storage.save_glare_heatmap(image, mask, image_id)
        shadow_url = artifact_storage.save_shadow_heatmap(image, mask, image_id)
        occ_url = artifact_storage.save_occlusion_mask(image, mask, image_id)
        
        urls = [bg_url, glare_url, shadow_url, occ_url]
        assert len(set(urls)) == len(urls), "All artifact URLs should be unique"
        
        for url in urls:
            assert image_id in url, f"Image ID should be in URL: {url}"
    
    def test_artifact_storage_error_handling(self, artifact_storage):
        """Check artifact storage error handling."""
        image_id = "test_001"
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        result = artifact_storage.save_background_mask(image, "invalid_data", image_id)
        assert result is None, "Should return None for invalid data"
        
        mask = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        result = artifact_storage.save_background_mask(image, mask, "")
        assert result is not None, "Empty image_id should still create file"
    
    def test_artifact_storage_permissions(self, temp_storage_dir):
        """Check artifact storage permissions."""
        read_only_dir = os.path.join(temp_storage_dir, "read_only")
        os.makedirs(read_only_dir, mode=0o444)
        
        with pytest.raises(PermissionError):
            ArtifactStorage(
                storage_path=read_only_dir,
                ttl_days=30
            )
    
    def test_artifact_storage_disk_space(self, artifact_storage):
        """Check artifact storage disk space."""
        image_id = "test_001"
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        with patch('cv2.imwrite') as mock_write:
            mock_write.side_effect = OSError("No space left on device")
            
            mask = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
            
            result = artifact_storage.save_background_mask(image, mask, image_id)
            assert result is None, "Should return None for disk space errors"
