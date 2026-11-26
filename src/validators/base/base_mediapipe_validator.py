"""Run and cache MediaPipe inference, then extract masks, landmarks, and confidence metrics."""

import logging
import numpy as np
import cv2
from typing import Dict, Any, Tuple, Optional, TYPE_CHECKING
from .base_validator import BaseValidator

if TYPE_CHECKING:
    from ..image_context import ImageContext


class MediaPipeBaseValidator(BaseValidator):
    """Shared MediaPipe detectors, inference cache, and measurement helpers."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.logger = logging.getLogger(__name__)
        
        self.pose_confidence_threshold = config.get('anatomy_min_pose_confidence', 0.5)
        self.hands_confidence_threshold = config.get('anatomy_min_hand_confidence', 0.7)
        self.segmentation_threshold = config.get('segmentation_threshold', 0.5)
        self.visibility_threshold = config.get('visibility_threshold', 0.5)
        
        self._mp_pose = None
        self._mp_hands = None
        self._mp_selfie_segmentation = None
        self._mp_drawing = None
        
        self._pose = None
        self._hands = None
        self._selfie_segmentation = None
        
        self._initialize_mediapipe()
        
        self._pose_cache = None
        self._hands_cache = None
        self._last_image_hash = None
    
    def _initialize_mediapipe(self):
        """Initialize the shared MediaPipe components."""
        try:
            import time
            init_start = time.time()
            
            self._get_pose()
            self._get_selfie_segmentation()
            self._get_hands()
            self._get_drawing_utils()
            
            init_time = time.time() - init_start
            # print(f"MediaPipe full initialization: {init_time:.3f}s")
            
        except Exception as e:
            self.logger.warning(f"Failed to initialize MediaPipe: {e}")
    
    def _get_pose(self):
        """Initialize and return the pose detector on demand."""
        if self._pose is None:
            try:
                import time
                init_start = time.time()
                import mediapipe as mp
                self._mp_pose = mp.solutions.pose
                self._pose = self._mp_pose.Pose(
                    static_image_mode=True,
                    model_complexity=1,
                    enable_segmentation=True,
                    min_detection_confidence=self.pose_confidence_threshold
                )
                init_time = time.time() - init_start
                # print(f"MediaPipe Pose initialization: {init_time:.3f}s")
            except ImportError:
                self.logger.warning("MediaPipe not available for pose detection")
                self._pose = None
        return self._pose
    
    def _get_hands(self):
        """Initialize and return the hand detector on demand."""
        if self._hands is None:
            try:
                import mediapipe as mp
                self._mp_hands = mp.solutions.hands
                self._hands = self._mp_hands.Hands(
                    static_image_mode=True,
                    max_num_hands=2,
                    min_detection_confidence=self.hands_confidence_threshold,
                    min_tracking_confidence=self.hands_confidence_threshold
                )
            except ImportError:
                self.logger.warning("MediaPipe not available for hands detection")
                self._hands = None
        return self._hands
    
    def _get_selfie_segmentation(self):
        """Initialize and return the segmentation model on demand."""
        if self._selfie_segmentation is None:
            try:
                import time
                init_start = time.time()
                import mediapipe as mp
                self._mp_selfie_segmentation = mp.solutions.selfie_segmentation
                self._selfie_segmentation = self._mp_selfie_segmentation.SelfieSegmentation(
                    model_selection=1
                )
                init_time = time.time() - init_start
                # print(f"MediaPipe SelfieSegmentation initialization: {init_time:.3f}s")
            except ImportError:
                self.logger.warning("MediaPipe not available for selfie segmentation")
                self._selfie_segmentation = None
        return self._selfie_segmentation
    
    def _get_drawing_utils(self):
        """Initialize and return the landmark drawing utilities on demand."""
        if self._mp_drawing is None:
            try:
                import mediapipe as mp
                self._mp_drawing = mp.solutions.drawing_utils
            except ImportError:
                self.logger.warning("MediaPipe not available for drawing utils")
                self._mp_drawing = None
        return self._mp_drawing
    
    def _get_image_hash(self, image: np.ndarray) -> str:
        """Compute the image key used by the inference cache."""
        import hashlib
        h, w = image.shape[:2]
        sample = image[h//4:3*h//4, w//4:3*w//4]
        return hashlib.md5(sample.tobytes()).hexdigest()[:16]
    
    def get_pose_results(self, image_context) -> Optional[Any]:
        """Run pose inference or reuse its cached results."""
        try:
            image = image_context.get_image()
            image_hash = self._get_image_hash(image)
            
            if (self._last_image_hash == image_hash and 
                self._pose_cache is not None):
                return self._pose_cache
            
            pose = self._get_pose()
            if pose is None:
                return None
            
            if len(image.shape) == 3 and image.shape[2] == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image
            
            
            results = pose.process(rgb_image)
            
            self._pose_cache = results
            self._last_image_hash = image_hash
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error getting pose results: {str(e)}")
            return None
    
    def get_hands_results(self, image_context) -> Optional[Any]:
        """Run hand inference or reuse its cached results."""
        try:
            image = image_context.get_image()
            image_hash = self._get_image_hash(image)
            
            if (self._last_image_hash == image_hash and 
                self._hands_cache is not None):
                return self._hands_cache
            
            hands = self._get_hands()
            if hands is None:
                return None
            
            if len(image.shape) == 3 and image.shape[2] == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image
            
            results = hands.process(rgb_image)
            
            self._hands_cache = results
            self._last_image_hash = image_hash
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error getting hands results: {str(e)}")
            return None
    
    def get_segmentation_mask(self, image_context) -> Optional[np.ndarray]:
        """Return the person segmentation mask."""
        try:
            segmenter = self._get_selfie_segmentation()
            if segmenter is None:
                return None
            
            image = image_context.get_image()
            
            if len(image.shape) == 3 and image.shape[2] == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image
            
            results = segmenter.process(rgb_image)
            
            if results.segmentation_mask is not None:
                mask = (results.segmentation_mask > self.segmentation_threshold).astype(np.uint8) * 255
                return mask
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error getting segmentation mask: {str(e)}")
            return None
    
    def get_pose_landmarks(self, image_context) -> Optional[list]:
        """Return the detected pose landmarks."""
        pose_results = self.get_pose_results(image_context)
        if pose_results and pose_results.pose_landmarks:
            return pose_results.pose_landmarks.landmark
        return None
    
    def get_hands_landmarks(self, image_context) -> Optional[list]:
        """Return the detected hand landmarks."""
        hands_results = self.get_hands_results(image_context)
        if hands_results and hands_results.multi_hand_landmarks:
            return hands_results.multi_hand_landmarks
        return None
    
    def get_person_area_ratio(self, image_context) -> float:
        """Measure the fraction of the image occupied by the person."""
        try:
            import time
            start_time = time.time()
            
            mask = self.get_segmentation_mask(image_context)
            if mask is None:
                return 0.0
            
            image = image_context.get_image()
            h, w = image.shape[:2]
            total_area = h * w
            
            person_pixels = np.sum(mask > 0)
            result = person_pixels / total_area
            
            elapsed = time.time() - start_time
            # print(f"get_person_area_ratio: {elapsed:.3f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error computing person area ratio: {str(e)}")
            return 0.0
    
    def get_pose_keypoints_count(self, image_context) -> int:
        """Count visible pose landmarks."""
        try:
            import time
            start_time = time.time()
            
            landmarks = self.get_pose_landmarks(image_context)
            if landmarks is None:
                return 0
            
            visible_count = sum(1 for lm in landmarks if lm.visibility > self.visibility_threshold)
            
            elapsed = time.time() - start_time
            # print(f"get_pose_keypoints_count: {elapsed:.3f}s")
            return visible_count
            
        except Exception as e:
            self.logger.error(f"Error counting pose keypoints: {str(e)}")
            return 0
    
    def get_pose_confidence(self, image_context) -> float:
        """Summarize pose landmark confidence."""
        try:
            import time
            start_time = time.time()
            
            landmarks = self.get_pose_landmarks(image_context)
            if landmarks is None:
                return 0.0
            
            visible_points = [lm for lm in landmarks if lm.visibility > self.visibility_threshold]
            if visible_points:
                result = sum(lm.visibility for lm in visible_points) / len(visible_points)
            else:
                result = 0.0
            
            elapsed = time.time() - start_time
            # print(f"get_pose_confidence: {elapsed:.3f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error computing pose confidence: {str(e)}")
            return 0.0
    
    def get_hands_count(self, image_context) -> int:
        """Count detected hands."""
        try:
            hands_landmarks = self.get_hands_landmarks(image_context)
            if hands_landmarks is None:
                return 0
            
            return len(hands_landmarks)
            
        except Exception as e:
            self.logger.error(f"Error counting hands: {str(e)}")
            return 0
    
    def get_hands_confidence(self, image_context) -> float:
        """Summarize hand detection confidence."""
        try:
            hands_results = self.get_hands_results(image_context)
            if not hands_results or not hands_results.multi_handedness:
                return 0.0
            
            confidences = []
            for handedness in hands_results.multi_handedness:
                if handedness.classification:
                    confidences.append(handedness.classification[0].score)
            
            if confidences:
                return sum(confidences) / len(confidences)
            
            return 0.0
            
        except Exception as e:
            self.logger.error(f"Error computing hands confidence: {str(e)}")
            return 0.0
    
    def clear_cache(self):
        """Clear the cached inference results."""
        self._pose_cache = None
        self._hands_cache = None
        self._last_image_hash = None
    
    def close(self):
        """Release native resources owned by this instance."""
        try:
            if self._pose:
                self._pose.close()
                self._pose = None
            if self._hands:
                self._hands.close()
                self._hands = None
            if self._selfie_segmentation:
                self._selfie_segmentation.close()
                self._selfie_segmentation = None
        except Exception as e:
            self.logger.warning(f"Error closing MediaPipe resources: {str(e)}")
