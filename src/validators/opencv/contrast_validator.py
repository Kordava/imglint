"""Estimate the clothing region and measure color contrast along its boundary."""

import cv2
import numpy as np
import logging
from typing import Dict, Any, Tuple, Union, Optional
from ..base.base_mediapipe_validator import MediaPipeBaseValidator
from ..utils.validation_helpers import (
    guard_roi_or_unsure,
    create_unsure_response,
    handle_validation_exception
)


class ContrastValidator(MediaPipeBaseValidator):
    """Measure contrast between a clothing region and its surroundings."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.logger = logging.getLogger(__name__)
        
        self.p50_valid_min = config.get('contrast_p50_valid_min', 12)
        self.p50_invalid_max = config.get('contrast_p50_invalid_max', 10)
        self.roi_min_area_ratio = config.get('contrast_roi_min_area_ratio', 0.02)
        
        self.contrast_enabled = config.get('contrast_enabled', True)
    
    def validate(self, image_context) -> Tuple[str, Dict[str, Any]]:
        """Measure contrast around the clothing region and return a verdict."""
        try:
            if not self.contrast_enabled:
                return "Valid", {
                    'contrast_border_deltaE_p50': self.p50_valid_min,
                    'contrast_border_deltaE_p90': self.p50_valid_min * 2,
                    'roi_area_ratio': 1.0
                }
            
            image = image_context.get_image()
            h, w = image.shape[:2]
            total_area = h * w
            
            metrics = {
                'contrast_border_deltaE_p50': 0.0,
                'contrast_border_deltaE_p90': 0.0,
                'roi_area_ratio': 0.0
            }
            
            clothing_roi = self._get_clothing_roi(image, image_context)
            
            is_valid_roi, roi_area_ratio = guard_roi_or_unsure(
                clothing_roi, 
                self.roi_min_area_ratio, 
                "clothing ROI too small for contrast validation",
                self.logger
            )
            
            metrics['roi_area_ratio'] = float(roi_area_ratio)
            
            if not is_valid_roi:
                return create_unsure_response(
                    "clothing ROI too small for contrast validation",
                    **metrics
                )
            
            contrast_metrics = self._compute_border_contrast(image, clothing_roi, image_context)
            
            if contrast_metrics is None:
                return create_unsure_response(
                    "failed to compute border contrast",
                    **metrics
                )
            
            metrics.update(contrast_metrics)
            
            status = self._determine_status(metrics['contrast_border_deltaE_p50'])
            
            
            return status, metrics
            
        except Exception as e:
            return handle_validation_exception(
                e, 
                "contrast", 
                self.logger,
                {
                    'contrast_border_deltaE_p50': 0.0,
                    'contrast_border_deltaE_p90': 0.0,
                    'roi_area_ratio': 0.0
                }
            )
    
    def _get_clothing_roi(self, image: np.ndarray, image_context) -> Optional[np.ndarray]:
        """Approximate the clothing region from pose landmarks."""
        try:
            landmarks = self.get_pose_landmarks(image_context)
            
            if landmarks is None:
                h, w = image.shape[:2]
                roi = np.zeros((h, w), dtype=np.uint8)
                center_x, center_y = w // 2, h // 2
                roi_size = min(w, h) // 3
                cv2.rectangle(roi, 
                            (center_x - roi_size, center_y - roi_size),
                            (center_x + roi_size, center_y + roi_size),
                            255, -1)
                return roi
            
            h, w = image.shape[:2]
            
            roi_points = []
            
            torso_indices = [11, 12, 23, 24]  # Shoulders and hips.
            for idx in torso_indices:
                if idx < len(landmarks):
                    lm = landmarks[idx]
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    roi_points.append((x, y))
            
            arm_indices = [13, 14, 15, 16]  # Elbows and wrists.
            for idx in arm_indices:
                if idx < len(landmarks):
                    lm = landmarks[idx]
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    roi_points.append((x, y))
            
            if len(roi_points) < 3:
                # Fall back to the center of the frame when no usable points remain.
                h, w = image.shape[:2]
                roi = np.zeros((h, w), dtype=np.uint8)
                center_x, center_y = w // 2, h // 2
                roi_size = min(w, h) // 3
                cv2.rectangle(roi, 
                            (center_x - roi_size, center_y - roi_size),
                            (center_x + roi_size, center_y + roi_size),
                            255, -1)
                return roi
            
            roi = np.zeros((h, w), dtype=np.uint8)
            
            points = np.array(roi_points)
            x_min, y_min = np.min(points, axis=0)
            x_max, y_max = np.max(points, axis=0)
            
            margin = min(w, h) // 10
            x_min = max(0, x_min - margin)
            y_min = max(0, y_min - margin)
            x_max = min(w, x_max + margin)
            y_max = min(h, y_max + margin)
            
            cv2.rectangle(roi, (x_min, y_min), (x_max, y_max), 255, -1)
            
            return roi
            
        except Exception as e:
            self.logger.error(f"Error getting clothing ROI: {str(e)}")
            return None
    
    def _compute_border_contrast(self, image: np.ndarray, clothing_roi: np.ndarray, image_context) -> Optional[Dict[str, float]]:
        """Measure color contrast along the clothing boundary."""
        try:
            lab_image = image_context.get_lab()
            
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            roi_dilated = cv2.dilate(clothing_roi, kernel, iterations=1)
            roi_eroded = cv2.erode(clothing_roi, kernel, iterations=1)
            border_mask = roi_dilated - roi_eroded
            
            border_pixels = np.where(border_mask > 0)
            
            if len(border_pixels[0]) == 0:
                return None
            
            border_lab = lab_image[border_pixels]
            
            clothing_pixels = []
            background_pixels = []
            
            for i, (y, x) in enumerate(zip(border_pixels[0], border_pixels[1])):
                if clothing_roi[y, x] > 0:
                    clothing_pixels.append(border_lab[i])
                else:
                    background_pixels.append(border_lab[i])
            
            if len(clothing_pixels) == 0 or len(background_pixels) == 0:
                return None
            
            clothing_mean = np.mean(clothing_pixels, axis=0)
            background_mean = np.mean(background_pixels, axis=0)
            
            delta_e_values = []
            for i, (y, x) in enumerate(zip(border_pixels[0], border_pixels[1])):
                pixel_lab = border_lab[i]
                if clothing_roi[y, x] > 0:
                    delta_e = self._compute_delta_e(pixel_lab, background_mean)
                else:
                    delta_e = self._compute_delta_e(pixel_lab, clothing_mean)
                delta_e_values.append(delta_e)
            
            delta_e_values = np.array(delta_e_values)
            p50 = np.percentile(delta_e_values, 50)
            p90 = np.percentile(delta_e_values, 90)
            
            return {
                'contrast_border_deltaE_p50': float(p50),
                'contrast_border_deltaE_p90': float(p90)
            }
            
        except Exception as e:
            self.logger.error(f"Error computing border contrast: {str(e)}")
            return None
    
    def _compute_delta_e(self, lab1: np.ndarray, lab2: np.ndarray) -> float:
        """Compute the color distance between two LAB colors."""
        delta_l = lab1[0] - lab2[0]
        delta_a = lab1[1] - lab2[1]
        delta_b = lab1[2] - lab2[2]
        
        delta_e = np.sqrt(delta_l**2 + delta_a**2 + delta_b**2)
        return delta_e
    
    def _determine_status(self, p50_delta_e: float) -> str:
        """Apply the configured thresholds to the measured values."""
        # p50 ≥ 12 → Valid
        # p50 ≤ 10 → Invalid
        
        if p50_delta_e >= self.p50_valid_min:
            return "Valid"
        
        if p50_delta_e <= self.p50_invalid_max:
            return "Invalid"
        
        return "Unsure"
