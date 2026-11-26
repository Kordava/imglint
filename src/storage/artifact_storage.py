"""Write masks, heatmaps, and reports, and expire older artifacts."""

import os
import cv2
import numpy as np
import uuid
import logging
from typing import Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import json


class ArtifactStorage:
    """Filesystem storage for validation evidence and reports."""
    
    def __init__(self, storage_path: str = "artifacts", ttl_days: int = 30):
        self.storage_path = storage_path
        self.ttl_days = ttl_days
        self.logger = logging.getLogger(__name__)
        self.ensure_storage_directory()
    
    def ensure_storage_directory(self):
        """Create the artifact directory if it is missing."""
        os.makedirs(self.storage_path, exist_ok=True)
        os.makedirs(os.path.join(self.storage_path, "masks"), exist_ok=True)
        os.makedirs(os.path.join(self.storage_path, "heatmaps"), exist_ok=True)
        os.makedirs(os.path.join(self.storage_path, "reports"), exist_ok=True)
    
    def save_background_mask(self, image: np.ndarray, background_mask: np.ndarray, 
                            image_id: str) -> Optional[str]:
        """Write the background mask as an image."""
        try:
            filename = f"bg_mask_{image_id}_{uuid.uuid4().hex[:8]}.png"
            filepath = os.path.join(self.storage_path, "masks", filename)
            
            cv2.imwrite(filepath, background_mask)
            
            return f"file://{filepath}"
        except Exception as e:
            self.logger.error(f"Error saving background mask: {e}")
            return None
    
    def save_clothes_mask(self, image: np.ndarray, clothes_mask: np.ndarray, 
                         image_id: str) -> Optional[str]:
        """Write the clothing mask as an image."""
        try:
            filename = f"clothes_mask_{image_id}_{uuid.uuid4().hex[:8]}.png"
            filepath = os.path.join(self.storage_path, "masks", filename)
            
            cv2.imwrite(filepath, clothes_mask)
            
            return f"file://{filepath}"
        except Exception as e:
            self.logger.error(f"Error saving clothes mask: {e}")
            return None
    
    def save_occlusion_mask(self, image: np.ndarray, occlusion_mask: np.ndarray, 
                           image_id: str) -> Optional[str]:
        """Write the occlusion mask as an image."""
        try:
            filename = f"occlusion_mask_{image_id}_{uuid.uuid4().hex[:8]}.png"
            filepath = os.path.join(self.storage_path, "masks", filename)
            
            cv2.imwrite(filepath, occlusion_mask)
            
            return f"file://{filepath}"
        except Exception as e:
            self.logger.error(f"Error saving occlusion mask: {e}")
            return None
    
    def save_glare_heatmap(self, image: np.ndarray, glare_heatmap: np.ndarray, 
                          image_id: str) -> Optional[str]:
        """Write the glare heatmap as an image."""
        try:
            filename = f"glare_heatmap_{image_id}_{uuid.uuid4().hex[:8]}.png"
            filepath = os.path.join(self.storage_path, "heatmaps", filename)
            
            colored_heatmap = cv2.applyColorMap(glare_heatmap, cv2.COLORMAP_JET)
            cv2.imwrite(filepath, colored_heatmap)
            
            return f"file://{filepath}"
        except Exception as e:
            self.logger.error(f"Error saving glare heatmap: {e}")
            return None
    
    def save_shadow_heatmap(self, image: np.ndarray, shadow_heatmap: np.ndarray, 
                           image_id: str) -> Optional[str]:
        """Write the shadow heatmap as an image."""
        try:
            filename = f"shadow_heatmap_{image_id}_{uuid.uuid4().hex[:8]}.png"
            filepath = os.path.join(self.storage_path, "heatmaps", filename)
            
            colored_heatmap = cv2.applyColorMap(shadow_heatmap, cv2.COLORMAP_VIRIDIS)
            cv2.imwrite(filepath, colored_heatmap)
            
            return f"file://{filepath}"
        except Exception as e:
            self.logger.error(f"Error saving shadow heatmap: {e}")
            return None
    
    def save_pose_landmarks(self, image: np.ndarray, landmarks_image: np.ndarray, 
                          image_id: str) -> Optional[str]:
        """Save an image annotated with pose landmarks."""
        try:
            filename = f"pose_landmarks_{image_id}_{uuid.uuid4().hex[:8]}.png"
            filepath = os.path.join(self.storage_path, "masks", filename)
            
            cv2.imwrite(filepath, landmarks_image)
            
            return f"file://{filepath}"
        except Exception as e:
            self.logger.error(f"Error saving pose landmarks: {e}")
            return None
    
    def save_hands_landmarks(self, image: np.ndarray, landmarks_image: np.ndarray, 
                           image_id: str) -> Optional[str]:
        """Save an image annotated with hand landmarks."""
        try:
            filename = f"hands_landmarks_{image_id}_{uuid.uuid4().hex[:8]}.png"
            filepath = os.path.join(self.storage_path, "masks", filename)
            
            cv2.imwrite(filepath, landmarks_image)
            
            return f"file://{filepath}"
        except Exception as e:
            self.logger.error(f"Error saving hands landmarks: {e}")
            return None
    
    def save_validation_report(self, validation_result: Dict[str, Any], 
                             image_id: str) -> Optional[str]:
        """Write a detailed validation report."""
        try:
            filename = f"validation_report_{image_id}_{uuid.uuid4().hex[:8]}.json"
            filepath = os.path.join(self.storage_path, "reports", filename)
            
            report = {
                "image_id": image_id,
                "timestamp": datetime.utcnow().isoformat(),
                "validation_result": validation_result,
                "metadata": {
                    "storage_path": self.storage_path,
                    "ttl_days": self.ttl_days,
                    "created_at": datetime.utcnow().isoformat()
                }
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            
            return f"file://{filepath}"
        except Exception as e:
            self.logger.error(f"Error saving validation report: {e}")
            return None
    
    def cleanup_expired_artifacts(self):
        """Remove artifacts whose retention period has elapsed."""
        try:
            cutoff_time = datetime.now() - timedelta(days=self.ttl_days)
            
            for root, dirs, files in os.walk(self.storage_path):
                for file in files:
                    filepath = os.path.join(root, file)
                    file_time = datetime.fromtimestamp(os.path.getmtime(filepath))
                    
                    if file_time < cutoff_time:
                        os.remove(filepath)
        except Exception as e:
            self.logger.error(f"Error cleaning up artifacts: {e}")
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """Report the size and file count of the artifact store."""
        try:
            total_files = 0
            total_size = 0
            
            for root, dirs, files in os.walk(self.storage_path):
                for file in files:
                    filepath = os.path.join(root, file)
                    total_files += 1
                    total_size += os.path.getsize(filepath)
            
            return {
                "total_files": total_files,
                "total_size_bytes": total_size,
                "total_size_mb": total_size / (1024 * 1024),
                "storage_path": self.storage_path,
                "ttl_days": self.ttl_days
            }
        except Exception as e:
            return {"error": str(e)}


# artifact_storage = ArtifactStorage()






