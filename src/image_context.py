"""Cache color conversions, resized images, masks, and landmarks for a request."""

import cv2
import numpy as np
from typing import Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class ImageContext:
    """Image data and lazily computed intermediates shared by validators."""
    
    def __init__(self, rgb_image: np.ndarray, downscale_to: Optional[int] = None):
        """Store the image and initialize per-request caches."""
        self.rgb = rgb_image
        self.downscale_to = downscale_to
        
        self._gray = None
        self._lab = None
        self._hsv = None
        self._downscaled = None
        
        self._masks = {}
        
        self._original_shape = rgb_image.shape[:2]
        self._scale_factor = 1.0
        
        self._segmentation_helper = None
    
    def get_image(self) -> np.ndarray:
        """Return the BGR image used by OpenCV."""
        return cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR)
    
    @property
    def shape(self) -> Tuple[int, int, int]:
        """Return the image dimensions."""
        return self.rgb.shape
    
    def get_gray(self) -> np.ndarray:
        """Return the cached grayscale conversion."""
        if self._gray is None:
            self._gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        return self._gray
    
    def get_lab(self) -> np.ndarray:
        """Return the cached LAB conversion."""
        if self._lab is None:
            self._lab = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2LAB)
        return self._lab
    
    def get_hsv(self) -> np.ndarray:
        """Return the cached HSV conversion."""
        if self._hsv is None:
            self._hsv = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2HSV)
        return self._hsv
    
    def get_downscaled(self) -> np.ndarray:
        """Return the cached resized image."""
        if self._downscaled is None:
            self._downscaled = self._compute_downscaled()
        return self._downscaled
    
    def get_downscaled_for_metrics(self, metric_type: str = 'general') -> np.ndarray:
        """Choose the cached image size for the given metric."""
        return self.get_downscaled()
    
    def _get_aggressive_downscaled(self) -> np.ndarray:
        """Downscale the image further for fast metrics."""
        cache_key = "aggressive_downscaled"
        if cache_key not in self._masks:
            h, w = self.rgb.shape[:2]
            max_dim = max(h, w)
            
            target_size = 256
            
            if max_dim <= target_size:
                self._masks[cache_key] = self.rgb
            else:
                scale = target_size / max_dim
                new_w = int(w * scale)
                new_h = int(h * scale)
                self._masks[cache_key] = cv2.resize(
                    self.rgb, (new_w, new_h), interpolation=cv2.INTER_AREA
                )
        
        return self._masks[cache_key]
    
    def _compute_downscaled(self) -> np.ndarray:
        """Resize the image while preserving its aspect ratio."""
        if self.downscale_to is None:
            return self.rgb
        
        h, w = self.rgb.shape[:2]
        max_dim = max(h, w)
        
        if max_dim <= self.downscale_to:
            self._scale_factor = 1.0
            return self.rgb
        
        scale = self.downscale_to / max_dim
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        self._scale_factor = scale
        
        return cv2.resize(self.rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    def get_mask(self, mask_name: str, *, strict: bool = False) -> np.ndarray:
        """Return a named mask, allowing strict callers to bypass error fallbacks."""
        if mask_name in self._masks:
            return self._masks[mask_name]

        fallback_key = ('mask_fallback', mask_name)
        if not strict and fallback_key in self._masks:
            return self._masks[fallback_key]

        if self._segmentation_helper is None:
            from .validators.opencv.segmentation_helper import SegmentationHelper
            self._segmentation_helper = SegmentationHelper()

        try:
            mask = self._compute_mask(mask_name)
        except Exception as e:
            if strict:
                raise
            logger.error(f"Error computing mask {mask_name}: {e}")
            fallback = np.zeros(self.rgb.shape[:2], dtype=np.uint8)
            self._masks[fallback_key] = fallback
            return fallback

        self._masks[mask_name] = mask
        self._masks.pop(fallback_key, None)
        return mask

    def _compute_mask(self, mask_name: str) -> np.ndarray:
        """Build the requested mask with the segmentation helper."""
        if mask_name == 'person':
            return self._segmentation_helper.get_person_mask(self.rgb)
        if mask_name == 'clothes':
            return self._segmentation_helper.get_clothes_mask(self.rgb)
        if mask_name == 'hands':
            return self._segmentation_helper.get_hands_mask(self.rgb)
        if mask_name == 'hair':
            return self._segmentation_helper.get_hair_mask(self.rgb)
        if mask_name == 'items':
            return self._segmentation_helper.get_items_mask(self.rgb)
        if mask_name == 'background':
            return self._segmentation_helper.get_background_mask(self.rgb)

        logger.warning(f"Unknown mask name: {mask_name}")
        return np.zeros(self.rgb.shape[:2], dtype=np.uint8)

    def get_blurred(self, kernel_size: Tuple[int, int] = (5, 5), sigma: float = 0) -> np.ndarray:
        """Return a Gaussian-blurred image from the cache."""
        cache_key = f"blurred_{kernel_size[0]}_{kernel_size[1]}_{sigma}"
        if cache_key not in self._masks:
            gray = self.get_gray()
            self._masks[cache_key] = cv2.GaussianBlur(gray, kernel_size, sigma)
        return self._masks[cache_key]
    
    def get_roi_mask(self, base_mask_name: str, roi_type: str = 'clothes') -> np.ndarray:
        """Build a region-of-interest mask from the selected base mask."""
        cache_key = f"roi_{base_mask_name}_{roi_type}"
        if cache_key not in self._masks:
            base_mask = self.get_mask(base_mask_name)
            roi_mask = self.get_mask(roi_type)
            
            self._masks[cache_key] = cv2.bitwise_and(base_mask, roi_mask)
        
        return self._masks[cache_key]
    
    def get_roi_analysis_image(self, roi_type: str = 'clothes', metric_type: str = 'general') -> Tuple[np.ndarray, np.ndarray]:
        """Return the image and matching mask for region analysis."""
        cache_key = f"roi_analysis_{roi_type}_{metric_type}"
        if cache_key not in self._masks:
            image = self.get_downscaled()
            
            roi_mask = self.get_mask(roi_type)
            
            if image.shape[:2] != roi_mask.shape[:2]:
                roi_mask = cv2.resize(
                    roi_mask, (image.shape[1], image.shape[0]), 
                    interpolation=cv2.INTER_NEAREST
                )
            
            self._masks[cache_key] = (image, roi_mask)
        
        return self._masks[cache_key]
    
    def scale_metric(self, metric_value: float, metric_type: str = 'area') -> float:
        """Adjust a measurement for the image scale."""
        if metric_type == 'area':
            return metric_value / (self._scale_factor ** 2)
        elif metric_type == 'length':
            return metric_value / self._scale_factor
        elif metric_type == 'density':
            return metric_value
        else:
            return metric_value
    
    def get_pose_landmarks(self) -> Dict[str, Any]:
        """Return the detected pose landmarks."""
        cache_key = "pose_landmarks"
        if cache_key not in self._masks:
            if self._segmentation_helper is None:
                from .validators.opencv.segmentation_helper import SegmentationHelper
                self._segmentation_helper = SegmentationHelper()
            
            self._masks[cache_key] = self._segmentation_helper.get_pose_landmarks(self.rgb)
        
        return self._masks[cache_key]
    
    def get_component_analysis(self, mask_name: str, min_area_ratio: float = 0.02) -> Dict[str, Any]:
        """Describe the connected components of a mask."""
        cache_key = f"components_{mask_name}_{min_area_ratio}"
        if cache_key not in self._masks:
            mask = self.get_mask(mask_name)
            
            if self._segmentation_helper is None:
                from .validators.opencv.segmentation_helper import SegmentationHelper
                self._segmentation_helper = SegmentationHelper()
            
            self._masks[cache_key] = self._segmentation_helper.get_component_analysis(mask, min_area_ratio)
        
        return self._masks[cache_key]
    
    def close(self):
        """Release native resources owned by this instance."""
        if self._segmentation_helper is not None:
            self._segmentation_helper.close()
            self._segmentation_helper = None
    
    def __repr__(self):
        """Return a compact description for debugging."""
        return f"ImageContext(shape={self.rgb.shape}, scale_factor={self._scale_factor:.3f}, masks={len(self._masks)})"
