"""Locate clothing and measure how much of it is obscured by hands, hair, and accessories."""

import logging

import cv2
import numpy as np
from typing import Dict, Any, Tuple, Union
from ..base.base_validator import BaseValidator
from .segmentation_helper import SegmentationHelper
from ..utils.validation_helpers import (
    guard_roi_or_unsure,
    create_unsure_response,
)


logger = logging.getLogger(__name__)


class OcclusionValidator(BaseValidator):
    """Measure clothing occlusion by hands, hair, and other objects."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.occlusion_enabled = config.get('occlusion_enabled', True)
        self.valid_max = config.get('occlusion_valid_max', 0.02)
        self.unsure_max = config.get('occlusion_unsure_max', 0.05)
        self.min_component_area_ratio = config.get('occlusion_min_component_area_ratio', 0.02)
        self.edge_ignore_ratio = config.get('occlusion_edge_ignore_ratio', 0.01)
        self.segmentation_helper = SegmentationHelper()
    
    def validate(self, image: Union[np.ndarray, 'ImageContext']) -> Tuple[str, Dict[str, Any]]:
        """Measure clothing occlusion and return its verdict."""
        try:
            if not self.occlusion_enabled:
                return "Valid", {
                    'occlusion_pct': 0.0,
                    'hands_pct': 0.0,
                    'hair_pct': 0.0,
                    'items_pct': 0.0,
                    'evidence_url': None
                }

            with self._image_context(image) as ctx:
                height, width = ctx.get_downscaled_for_metrics('occlusion').shape[:2]
                target_shape = (height, width)
                clothes_mask = self._get_mask(ctx, 'clothes')
                roi_reason = "clothes ROI too small for occlusion validation"
                is_valid_roi, _ = guard_roi_or_unsure(
                    clothes_mask, self.min_component_area_ratio, roi_reason, logger
                )
                if not is_valid_roi:
                    return create_unsure_response(roi_reason)

                clothes_mask = self._resize_mask(clothes_mask, target_shape)
                edge_pixels = int(min(height, width) * self.edge_ignore_ratio)
                if edge_pixels > 0:
                    clothes_mask = clothes_mask.copy()
                    clothes_mask[:edge_pixels, :] = 0
                    clothes_mask[-edge_pixels:, :] = 0
                    clothes_mask[:, :edge_pixels] = 0
                    clothes_mask[:, -edge_pixels:] = 0
                if not np.any(clothes_mask):
                    return create_unsure_response("clothes ROI empty after resizing or edge exclusion")

                hands_mask = self._resize_mask(self._get_mask(ctx, 'hands'), target_shape)
                hair_mask = self._resize_mask(self._get_mask(ctx, 'hair'), target_shape)
                items_mask = self._resize_mask(self._get_mask(ctx, 'items'), target_shape)
                occlusion_analysis = self._analyze_occlusion_components(
                    clothes_mask, hands_mask, hair_mask, items_mask
                )

                total_occlusion_pct = occlusion_analysis['total_occlusion_pct']
                status = self._determine_status(total_occlusion_pct)

                metrics = {
                    'occlusion_pct': float(total_occlusion_pct),
                    'hands_pct': float(occlusion_analysis['hands_pct']),
                    'hair_pct': float(occlusion_analysis['hair_pct']),
                    'items_pct': float(occlusion_analysis['items_pct']),
                    'valid_components': occlusion_analysis['valid_components'],
                    'total_components': occlusion_analysis['total_components']
                }

                return status, metrics

        except Exception as e:
            return "Invalid", {'error': str(e)}
    
    @staticmethod
    def _get_mask(ctx: 'ImageContext', name: str) -> np.ndarray:
        mask = ctx.get_mask(name, strict=True)
        if not isinstance(mask, np.ndarray) or mask.shape != ctx.shape[:2]:
            raise ValueError(f"{name} mask must match the image height and width")
        return (mask != 0).astype(np.uint8)

    @staticmethod
    def _resize_mask(mask: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        if mask.shape == shape:
            return mask
        height, width = shape
        return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    def _analyze_occlusion_components(
        self, clothes_mask: np.ndarray, hands_mask: np.ndarray,
        hair_mask: np.ndarray, items_mask: np.ndarray
    ) -> Dict[str, Any]:
        """Measure individual overlaps and their union, and count components."""
        all_occlusion_mask = hands_mask | hair_mask | items_mask
        components = [
            self.segmentation_helper.get_component_analysis(mask, self.min_component_area_ratio)
            for mask in (hands_mask, hair_mask, items_mask)
        ]
        return {
            'total_occlusion_pct': self._calculate_occlusion_percentage(clothes_mask, all_occlusion_mask),
            'hands_pct': self._calculate_occlusion_percentage(clothes_mask, hands_mask),
            'hair_pct': self._calculate_occlusion_percentage(clothes_mask, hair_mask),
            'items_pct': self._calculate_occlusion_percentage(clothes_mask, items_mask),
            'valid_components': sum(item['valid_components'] for item in components),
            'total_components': sum(item['total_components'] for item in components),
        }

    def _calculate_occlusion_percentage(self, clothes_mask: np.ndarray, occlusion_mask: np.ndarray) -> float:
        """Measure the percentage of clothing pixels covered by the occlusion mask."""
        clothes_pixels = np.count_nonzero(clothes_mask)
        if not clothes_pixels:
            return 0.0
        covered_pixels = np.count_nonzero(np.logical_and(clothes_mask, occlusion_mask))
        return (covered_pixels / clothes_pixels) * 100.0

    def _fast_detect_occlusion(self, image: np.ndarray, clothes_mask: np.ndarray) -> float:
        """Build a candidate occlusion mask from image edges."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        edges = cv2.Canny(gray, 50, 150)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        occlusion_in_clothes = edges & clothes_mask
        
        if np.sum(clothes_mask) > 0:
            occlusion_pct = (np.sum(occlusion_in_clothes > 0) / np.sum(clothes_mask > 0)) * 100.0
        else:
            occlusion_pct = 0.0
        
        return occlusion_pct
    
    def _fast_get_clothes_mask(self, image: np.ndarray) -> np.ndarray:
        """Estimate clothing coverage for the fast occlusion check."""
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        lower_clothes = np.array([0, 30, 30])
        upper_clothes = np.array([180, 255, 200])
        
        clothes_mask = cv2.inRange(hsv, lower_clothes, upper_clothes)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        clothes_mask = cv2.morphologyEx(clothes_mask, cv2.MORPH_CLOSE, kernel)
        clothes_mask = cv2.morphologyEx(clothes_mask, cv2.MORPH_OPEN, kernel)
        
        return clothes_mask
    
    def _determine_status(self, occlusion_pct: float) -> str:
        """Apply the configured thresholds to the measured values."""
        if occlusion_pct <= self.valid_max * 100:
            return "Valid"
        elif occlusion_pct <= self.unsure_max * 100:
            return "Unsure"
        else:
            return "Invalid"
