"""Check person presence using segmentation coverage and visible pose landmarks."""

import logging
import time
import numpy as np
from typing import Dict, Any, Tuple, Optional

from ..base.base_mediapipe_validator import MediaPipeBaseValidator
from ..utils.validation_helpers import (
    guard_confidence_or_unsure,
    guard_detection_result_or_unsure,
    create_unsure_response,
    handle_validation_exception
)


class PresenceValidator(MediaPipeBaseValidator):
    """Check whether the image contains a detectable person."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.logger = logging.getLogger(__name__)
        
        self.min_person_area_ratio = config.get('presence_min_person_area_ratio', 0.08)
        self.unsure_person_area_ratio = config.get('presence_unsure_person_area_ratio', 0.04)
        self.min_pose_keypoints = config.get('presence_min_pose_keypoints', 10)
        self.min_pose_confidence = config.get('presence_min_pose_confidence', 0.5)
    
    def _get_person_area_ratio_from_mask(self, mask, image_context) -> float:
        """Measure person coverage using an existing segmentation mask."""
        if mask is None:
            return 0.0
        
        image = image_context.get_image()
        h, w = image.shape[:2]
        total_area = h * w
        
        person_pixels = np.sum(mask > 0)
        return person_pixels / total_area
    
    def _get_pose_keypoints_count_from_landmarks(self, landmarks) -> int:
        """Count visible keypoints in the supplied pose landmarks."""
        if landmarks is None:
            return 0
        
        visible_count = sum(1 for lm in landmarks if lm.visibility > self.visibility_threshold)
        return visible_count
    
    def _get_pose_confidence_from_landmarks(self, landmarks) -> float:
        """Summarize confidence in the supplied pose landmarks."""
        if landmarks is None:
            return 0.0
        
        visible_points = [lm for lm in landmarks if lm.visibility > self.visibility_threshold]
        if visible_points:
            return sum(lm.visibility for lm in visible_points) / len(visible_points)
        
        return 0.0
    
    def validate(self, image_context) -> Tuple[str, Dict[str, Any]]:
        """Evaluate person coverage and pose confidence against their thresholds."""
        try:
            total_start = time.time()
            
            pose_start = time.time()
            pose_results = self.get_pose_results(image_context)
            pose_time = time.time() - pose_start
            
            if not guard_detection_result_or_unsure(
                pose_results, 
                "pose detection failed", 
                self.logger
            ):
                return ("Invalid", {
                    'person_area_ratio': 0.0,
                    'pose_keypoints_count': 0,
                    'pose_confidence': 0.0,
                    'segmentation_available': False
                })
            
            metrics_start = time.time()
            
            segmentation_mask = self.get_segmentation_mask(image_context)
            person_area_ratio = self._get_person_area_ratio_from_mask(segmentation_mask, image_context)
            
            landmarks = self.get_pose_landmarks(image_context)
            pose_keypoints_count = self._get_pose_keypoints_count_from_landmarks(landmarks)
            pose_confidence = self._get_pose_confidence_from_landmarks(landmarks)
            metrics_time = time.time() - metrics_start
            
            if not guard_confidence_or_unsure(
                pose_confidence,
                self.min_pose_confidence,
                "pose confidence too low",
                self.logger
            ):
                if pose_keypoints_count < 5:
                    return ("Invalid", {
                        'person_area_ratio': float(person_area_ratio),
                        'pose_keypoints_count': int(pose_keypoints_count),
                        'pose_confidence': float(pose_confidence),
                        'segmentation_available': False
                    })
                else:
                    return create_unsure_response(
                        "pose confidence too low but keypoints detected",
                        person_area_ratio=float(person_area_ratio),
                        pose_keypoints_count=int(pose_keypoints_count),
                        pose_confidence=float(pose_confidence),
                        segmentation_available=False
                    )
            
            seg_start = time.time()
            segmentation_mask = self.get_segmentation_mask(image_context)
            segmentation_available = segmentation_mask is not None
            seg_time = time.time() - seg_start
            
            metrics = {
                'person_area_ratio': float(person_area_ratio),
                'pose_keypoints_count': int(pose_keypoints_count),
                'pose_confidence': float(pose_confidence),
                'segmentation_available': segmentation_available
            }
            
            status = self._determine_status(person_area_ratio, pose_keypoints_count)
            
            total_time = time.time() - total_start
            metrics.update({
                'timing_breakdown': {
                    'pose_detection_ms': pose_time * 1000,
                    'metrics_calculation_ms': metrics_time * 1000,
                    'segmentation_ms': seg_time * 1000,
                    'total_ms': total_time * 1000
                }
            })
            
            return status, metrics
            
        except Exception as e:
            return handle_validation_exception(
                e, 
                "presence", 
                self.logger,
                {
                    'person_area_ratio': 0.0,
                    'pose_keypoints_count': 0,
                    'pose_confidence': 0.0,
                    'segmentation_available': False
                }
            )
    
    def _determine_status(self, person_area_ratio: float, pose_keypoints_count: int) -> str:
        """Apply the configured thresholds to the measured values."""
        if (person_area_ratio >= self.min_person_area_ratio and 
            pose_keypoints_count >= self.min_pose_keypoints):
            return "Valid"
        elif (person_area_ratio >= self.unsure_person_area_ratio and 
              pose_keypoints_count >= 5):
            return "Unsure"
        else:
            return "Invalid"
