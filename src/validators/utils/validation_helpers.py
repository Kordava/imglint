"""Guard low-confidence detections and build consistent uncertain results."""
import logging
import numpy as np
from typing import Tuple, Dict, Any, Optional


def guard_roi_or_unsure(
    roi_mask: Optional[np.ndarray], 
    min_ratio: float, 
    reason: str,
    logger: logging.Logger
) -> Tuple[bool, float]:
    """Return an Unsure result if the analysis region is too small."""
    if roi_mask is None or np.sum(roi_mask) == 0:
        logger.warning(f"ROI mask is None or empty: {reason}")
        return False, 0.0
    
    total_pixels = roi_mask.shape[0] * roi_mask.shape[1]
    roi_pixels = np.sum(roi_mask > 0)
    area_ratio = roi_pixels / total_pixels
    
    if area_ratio < min_ratio:
        logger.warning(f"ROI area ratio {area_ratio:.4f} < min {min_ratio}: {reason}")
        return False, area_ratio
    
    return True, area_ratio


def guard_confidence_or_unsure(
    confidence: float, 
    min_confidence: float, 
    reason: str,
    logger: logging.Logger
) -> bool:
    """Return an Unsure result if confidence falls below the cutoff."""
    if confidence < min_confidence:
        logger.warning(f"Confidence {confidence:.3f} < min {min_confidence}: {reason}")
        return False
    
    return True


def guard_detection_result_or_unsure(
    detection_result: Any,
    reason: str,
    logger: logging.Logger
) -> bool:
    """Return an Unsure result when detection data is unusable."""
    if detection_result is None:
        logger.warning(f"Detection result is None: {reason}")
        return False
    
    if hasattr(detection_result, 'pose_landmarks'):
        if detection_result.pose_landmarks is None:
            logger.warning(f"Pose landmarks not detected: {reason}")
            return False
    
    if hasattr(detection_result, 'multi_hand_landmarks'):
        if not detection_result.multi_hand_landmarks:
            logger.warning(f"Hand landmarks not detected: {reason}")
            return False
    
    return True


def create_unsure_response(
    reason: str,
    **kwargs
) -> Tuple[str, Dict[str, Any]]:
    """Build a standard Unsure result."""
    metrics = {
        'reason': reason,
        'status': 'Unsure'
    }
    metrics.update(kwargs)
    
    return "Unsure", metrics


def handle_validation_exception(
    e: Exception,
    validator_name: str,
    logger: logging.Logger,
    fallback_metrics: Dict[str, Any] = None
) -> Tuple[str, Dict[str, Any]]:
    """Convert a validator exception into an Unsure result."""
    logger.error(f"Exception in {validator_name} validation: {str(e)}")
    
    metrics = fallback_metrics or {}
    metrics.update({
        'error': str(e),
        'validator': validator_name,
        'reason': f'Exception in {validator_name}'
    })
    
    return "Unsure", metrics
