"""Select the background, measure lightness and uniformity, and apply configured thresholds."""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional, Union
from ..base.base_validator import BaseValidator
from .segmentation_helper import SegmentationHelper



class BackgroundValidator(BaseValidator):
    """Check background lightness and uniformity."""
    
    def __init__(self, config: Dict[str, Any], artifacts=None):
        super().__init__(config)
        self.background_enabled = config.get('background_enabled', True)
        self.min_mean_L = config.get('background_min_mean_L', 200.0)
        self.max_var_L = config.get('background_max_var_L', 0.047)
        self.artifacts_enabled = config.get('artifacts_enabled', False)
        self.artifacts = artifacts
        self.segmentation_helper = SegmentationHelper()
    
    def validate(self, image: Union[np.ndarray, 'ImageContext']) -> Tuple[str, Dict[str, Any]]:
        """Measure background lightness and uniformity and return their verdict."""
        try:
            if not self.background_enabled:
                return "Valid", {
                    'mean_L': 255.0,
                    'variance_L': 0.0,
                    'uniformity_mse': 0.0,
                    'background_area_ratio': 1.0,
                    'evidence_url': None
                }

            with self._image_context(image) as ctx:
                downscaled_image = ctx.get_downscaled_for_metrics('background')

                background_mask = ctx.get_mask('background')

                lab_image = cv2.cvtColor(downscaled_image, cv2.COLOR_RGB2LAB)
                L_channel = lab_image[:, :, 0]

                if L_channel.shape[:2] != background_mask.shape[:2]:
                    background_mask = cv2.resize(
                        background_mask, (L_channel.shape[1], L_channel.shape[0]),
                        interpolation=cv2.INTER_NEAREST
                    )

                background_pixels = L_channel[background_mask > 0]

                if len(background_pixels) == 0:
                    return "Invalid", {'error': 'No background detected'}

                mean_L = np.mean(background_pixels)

                variance_L = np.var(background_pixels) / (255.0 ** 2)  # Normalize variance to the unit interval.

                uniformity_mse = self._calculate_uniformity(background_pixels)

                status = self._determine_status(mean_L, variance_L, uniformity_mse)

                evidence_url = None
                if self.artifacts_enabled and self.artifacts:
                    evidence_url = self.artifacts.save_background_mask(image, background_mask, "bg_validation")

                metrics = {
                    'mean_L': float(mean_L),
                    'variance_L': float(variance_L),
                    'uniformity_mse': float(uniformity_mse),
                    'background_area_ratio': float(np.sum(background_mask > 0) / (image.shape[0] * image.shape[1])),
                    'evidence_url': evidence_url
                }

                return status, metrics

        except Exception as e:
            return "Invalid", {'error': str(e)}
    
    def _determine_status(self, mean_L: float, variance_L: float, uniformity_mse: float = 0.0) -> str:
        """Apply the configured thresholds to the measured values."""
        if mean_L < self.min_mean_L:
            return "Invalid"
        
        if variance_L > self.max_var_L:
            return "Invalid"
        
        if uniformity_mse > 0.05:
            return "Unsure"
        
        return "Valid"
    
    def _calculate_uniformity(self, background_pixels: np.ndarray) -> float:
        """Measure background variation as mean squared error from the median."""
        if len(background_pixels) == 0:
            return 1.0
        
        median_value = np.median(background_pixels)
        mse = np.mean((background_pixels - median_value) ** 2) / (255.0 ** 2)
        return float(mse)
    
    def _get_background_mask(self, image: np.ndarray) -> np.ndarray:
        """Build a mask for the image background."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        background_mask = cv2.bitwise_not(thresh)
        
        return background_mask
