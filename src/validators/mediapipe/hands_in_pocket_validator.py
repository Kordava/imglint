"""Estimate pocket zones from pose landmarks and check where the hands fall."""

import logging
import numpy as np
from typing import Dict, Any, Tuple, Optional

from ..base.base_mediapipe_validator import MediaPipeBaseValidator


class HandsInPocketValidator(MediaPipeBaseValidator):
    """Check whether detected hands overlap estimated pocket zones."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.logger = logging.getLogger(__name__)
        
        self.valid_max_pct = config.get('hands_in_pocket_valid_max_pct', 0.20)
        self.invalid_min_pct = config.get('hands_in_pocket_invalid_min_pct', 0.40)
        self.pocket_zone_width_ratio = config.get('hands_in_pocket_pocket_zone_width_ratio', 0.1)
        self.pocket_zone_height_ratio = config.get('hands_in_pocket_pocket_zone_height_ratio', 0.15)
        self.pocket_zone_offset_ratio = config.get('hands_in_pocket_pocket_zone_offset_ratio', 0.1)
    
    def validate(self, image_context) -> Tuple[str, Dict[str, Any]]:
        """Compare detected hand locations with the estimated pocket zones."""
        try:
            hands_count = self.get_hands_count(image_context)
            hands_confidence = self.get_hands_confidence(image_context)
            
            metrics = {
                'hand_in_pocket_pct': 0.0,
                'hands_detected': hands_count > 0,
                'hands_count': hands_count,
                'pocket_zones_analyzed': 0
            }
            
            if hands_count == 0:
                return "Valid", metrics
            
            hands_results = self.get_hands_results(image_context)
            if not hands_results or not hands_results.multi_hand_landmarks:
                return "Valid", metrics
            
            image = image_context.get_image()
            h, w = image.shape[:2]
            
            total_pocket_overlap = 0.0
            pocket_zones_analyzed = 0
            
            for hand_landmarks in hands_results.multi_hand_landmarks:
                wrist = hand_landmarks.landmark[0]
                wrist_x = int(wrist.x * w)
                wrist_y = int(wrist.y * h)
                
                fingertips = []
                for finger_tip_id in [4, 8, 12, 16, 20]:
                    fingertip = hand_landmarks.landmark[finger_tip_id]
                    fingertip_x = int(fingertip.x * w)
                    fingertip_y = int(fingertip.y * h)
                    fingertips.append((fingertip_x, fingertip_y))
                
                pocket_zone = self._get_pocket_zone(wrist_x, wrist_y, w, h)
                if pocket_zone is not None:
                    pocket_zones_analyzed += 1
                    
                    fingertips_in_pocket = 0
                    for fx, fy in fingertips:
                        if self._point_in_zone(fx, fy, pocket_zone):
                            fingertips_in_pocket += 1
                    
                    if fingertips:
                        hand_pocket_ratio = fingertips_in_pocket / len(fingertips)
                        total_pocket_overlap += hand_pocket_ratio
            
            if pocket_zones_analyzed > 0:
                hand_in_pocket_pct = total_pocket_overlap / pocket_zones_analyzed
            else:
                hand_in_pocket_pct = 0.0
            
            metrics.update({
                'hand_in_pocket_pct': float(hand_in_pocket_pct),
                'pocket_zones_analyzed': pocket_zones_analyzed
            })
            
            status = self._determine_status(hand_in_pocket_pct)
            
            
            return status, metrics
            
        except Exception as e:
            self.logger.error(f"Error in hands in pocket validation: {str(e)}")
            return "Unsure", {
                'hand_in_pocket_pct': 0.0,
                'hands_detected': False,
                'hands_count': 0,
                'pocket_zones_analyzed': 0,
                'error': str(e)
            }
    
    def _get_pocket_zone(self, wrist_x: int, wrist_y: int, w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
        """Estimate a pocket zone from the wrist position."""
        
        zone_width = int(w * self.pocket_zone_width_ratio)
        zone_height = int(h * self.pocket_zone_height_ratio)
        
        center_x = wrist_x
        center_y = wrist_y + int(h * self.pocket_zone_offset_ratio)
        
        x1 = max(0, center_x - zone_width // 2)
        y1 = max(0, center_y - zone_height // 2)
        x2 = min(w, center_x + zone_width // 2)
        y2 = min(h, center_y + zone_height // 2)
        
        if x2 > x1 and y2 > y1:
            return (x1, y1, x2, y2)
        
        return None
    
    def _point_in_zone(self, x: int, y: int, zone: Tuple[int, int, int, int]) -> bool:
        """Check whether a point is inside a pocket zone."""
        x1, y1, x2, y2 = zone
        return x1 <= x <= x2 and y1 <= y <= y2
    
    def _determine_status(self, hand_in_pocket_pct: float) -> str:
        """Apply the configured thresholds to the measured values."""
        # < 0.2 → Valid
        # ≥ 0.4 → Invalid
        
        if hand_in_pocket_pct < self.valid_max_pct:
            return "Valid"
        
        if hand_in_pocket_pct >= self.invalid_min_pct:
            return "Invalid"
        
        return "Unsure"
