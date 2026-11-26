"""Detect pose and hands, measure symmetry and finger visibility, and score anatomy."""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, List, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from ..image_context import ImageContext
from ..base.base_validator import BaseValidator


class AnatomyValidator(BaseValidator):
    """Check pose, body symmetry, and hand anatomy."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.anatomy_enabled = config.get('anatomy_enabled', True)
        self.anatomy_strict = config.get('anatomy_strict', False)
        self.pose_confidence_threshold = config.get('anatomy_min_pose_confidence', 0.7)
        self.hands_confidence_threshold = config.get('anatomy_min_hand_confidence', 0.7)
        
        self._mp_pose = None
        self._mp_hands = None
        self._mp_drawing = None
        self._pose = None
        self._hands = None
    
    def _get_pose(self):
        """Initialize and return the pose detector on demand."""
        if self._pose is None:
            import mediapipe as mp
            self._mp_pose = mp.solutions.pose
            self._mp_drawing = mp.solutions.drawing_utils
            self._pose = self._mp_pose.Pose(
                static_image_mode=True,
                model_complexity=1,
                enable_segmentation=True,
                min_detection_confidence=self.pose_confidence_threshold
            )
        return self._pose
    
    def _get_hands(self):
        """Initialize and return the hand detector on demand."""
        if self._hands is None:
            import mediapipe as mp
            self._mp_hands = mp.solutions.hands
            self._mp_drawing = mp.solutions.drawing_utils
            self._hands = self._mp_hands.Hands(
                static_image_mode=True,
                max_num_hands=2,
                min_detection_confidence=self.hands_confidence_threshold,
                min_tracking_confidence=self.hands_confidence_threshold
            )
        return self._hands
    
    def validate(self, image: Union[np.ndarray, 'ImageContext']) -> Tuple[str, Dict[str, Any]]:
        """Analyze pose and hands, then apply the anatomy thresholds."""
        try:
            if not self.anatomy_enabled:
                return "Valid", {
                    'pose_detected': False,
                    'pose_confidence': 0.0,
                    'hands_detected': False,
                    'hands_count': 0,
                    'symmetry_score': 1.0,
                    'anatomy_strict': self.anatomy_strict,
                    'fingers_visible_count': 0,
                    'elbow_angle_deg': None,
                    'knee_angle_deg': None,
                    'pose_landmarks_url': None,
                    'hands_landmarks_url': None
                }

            with self._image_context(image) as ctx:
                rgb_image = ctx.rgb

                pose_results = self._analyze_pose(rgb_image)

                hands_results = self._analyze_hands(rgb_image)

                symmetry_score = self._check_symmetry(pose_results)

                status = self._determine_status(pose_results, hands_results, symmetry_score)

                metrics = {
                    'pose_detected': pose_results['detected'],
                    'pose_confidence': pose_results['confidence'],
                    'hands_detected': hands_results['detected'],
                    'hands_count': hands_results['count'],
                    'symmetry_score': symmetry_score,
                    'anatomy_strict': self.anatomy_strict,
                    'fingers_visible_count': hands_results.get('fingers_visible_count', 0),
                    'elbow_angle_deg': pose_results.get('elbow_angle_deg'),
                    'knee_angle_deg': pose_results.get('knee_angle_deg'),
                    'pose_landmarks_url': None,
                    'hands_landmarks_url': None
                }

                return status, metrics

        except Exception as e:
            return "Invalid", {'error': str(e)}
    
    def _analyze_pose(self, image: np.ndarray) -> Dict[str, Any]:
        """Measure pose landmarks and symmetry."""
        results = self._get_pose().process(image)
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            confidence = np.mean([lm.visibility for lm in landmarks])
            
            return {
                'detected': True,
                'confidence': float(confidence),
                'landmarks': landmarks,
                'segmentation_mask': results.segmentation_mask
            }
        else:
            return {
                'detected': False,
                'confidence': 0.0,
                'landmarks': None,
                'segmentation_mask': None
            }
    
    def _analyze_hands(self, image: np.ndarray) -> Dict[str, Any]:
        """Compare hand detections across scales and crops."""
        # Try a smaller image and a center crop as alternatives to full-frame hand detection.
        results = self._get_hands().process(image)
        hands_count_orig = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
        
        scale_factor = 0.5
        small_image = cv2.resize(image, None, fx=scale_factor, fy=scale_factor)
        results_small = self._get_hands().process(small_image)
        hands_count_small = len(results_small.multi_hand_landmarks) if results_small.multi_hand_landmarks else 0
        
        h, w = image.shape[:2]
        center_crop = image[h//4:3*h//4, w//4:3*w//4]
        results_crop = self._get_hands().process(center_crop)
        hands_count_crop = len(results_crop.multi_hand_landmarks) if results_crop.multi_hand_landmarks else 0
        
        best_results = results
        if hands_count_small > hands_count_orig:
            best_results = results_small
        elif hands_count_crop > hands_count_orig:
            best_results = results_crop
        
        if best_results.multi_hand_landmarks:
            hands_count = len(best_results.multi_hand_landmarks)
            confidences = []
            for hand_landmarks in best_results.multi_hand_landmarks:
                landmarks = hand_landmarks.landmark
                wrist = landmarks[0]
                middle_tip = landmarks[12]
                distance = np.sqrt((wrist.x - middle_tip.x)**2 + (wrist.y - middle_tip.y)**2)
                confidences.append(min(1.0, distance * 10))
            
            return {
                'detected': True,
                'count': hands_count,
                'confidence': float(np.mean(confidences)) if confidences else 0.0,
                'landmarks': best_results.multi_hand_landmarks
            }
        else:
            return {
                'detected': False,
                'count': 0,
                'confidence': 0.0,
                'landmarks': None
            }
    
    def _check_symmetry(self, pose_results: Dict[str, Any]) -> float:
        """Score pose symmetry from shoulder and hip landmarks."""
        if not pose_results['detected'] or not pose_results['landmarks']:
            return 0.0
        
        landmarks = pose_results['landmarks']
        
        if self._mp_pose is None:
            import mediapipe as mp
            self._mp_pose = mp.solutions.pose
        
        left_shoulder = landmarks[self._mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[self._mp_pose.PoseLandmark.RIGHT_SHOULDER]
        left_hip = landmarks[self._mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = landmarks[self._mp_pose.PoseLandmark.RIGHT_HIP]
        
        shoulder_diff = abs(left_shoulder.y - right_shoulder.y)
        hip_diff = abs(left_hip.y - right_hip.y)
        
        # Smaller shoulder and hip height differences indicate better symmetry.
        symmetry_score = 1.0 - (shoulder_diff + hip_diff) / 2.0
        symmetry_score = max(0.0, min(1.0, symmetry_score))
        
        return float(symmetry_score)
    
    def _check_finger_anomalies(self, hands_results: Dict[str, Any]) -> bool:
        """Count visible fingertips and check for finger anomalies."""
        if not hands_results['detected'] or not hands_results['landmarks']:
            return False
        
        anomaly_threshold = self.config.get('finger_anomaly_threshold', 0.3)
        
        for i, hand_landmarks in enumerate(hands_results['landmarks']):
            landmarks = hand_landmarks.landmark
            
            thumb_tip = landmarks[4]
            index_tip = landmarks[8]
            middle_tip = landmarks[12]
            ring_tip = landmarks[16]
            pinky_tip = landmarks[20]
            
            wrist = landmarks[0]
            
            thumb_length = np.sqrt((thumb_tip.x - wrist.x)**2 + (thumb_tip.y - wrist.y)**2)
            index_length = np.sqrt((index_tip.x - wrist.x)**2 + (index_tip.y - wrist.y)**2)
            middle_length = np.sqrt((middle_tip.x - wrist.x)**2 + (middle_tip.y - wrist.y)**2)
            ring_length = np.sqrt((ring_tip.x - wrist.x)**2 + (ring_tip.y - wrist.y)**2)
            pinky_length = np.sqrt((pinky_tip.x - wrist.x)**2 + (pinky_tip.y - wrist.y)**2)
            
            if thumb_length > index_length * (1 + anomaly_threshold):
                return True
            
            if thumb_length > index_length * 0.9:
                return True
            
            finger_lengths = [index_length, middle_length, ring_length, pinky_length]
            if not all(finger_lengths[i] >= finger_lengths[i+1] for i in range(len(finger_lengths)-1)):
                return True
            
            thumb_base = landmarks[1]
            index_base = landmarks[5]
            
            thumb_index_distance = np.sqrt((thumb_base.x - index_base.x)**2 + (thumb_base.y - index_base.y)**2)
            if thumb_index_distance > 0.3:
                return True
            
            if len(hands_results['landmarks']) >= 2:
                other_hands = [h for h in hands_results['landmarks'] if h != hand_landmarks]
                if other_hands:
                    other_landmarks = other_hands[0].landmark
                    other_wrist = other_landmarks[0]
                    other_thumb_length = np.sqrt((other_landmarks[4].x - other_wrist.x)**2 + (other_landmarks[4].y - other_wrist.y)**2)
                    other_index_length = np.sqrt((other_landmarks[8].x - other_wrist.x)**2 + (other_landmarks[8].y - other_wrist.y)**2)
                    
                    current_ratio = thumb_length / index_length if index_length > 0 else 0
                    other_ratio = other_thumb_length / other_index_length if other_index_length > 0 else 0
                    
                    if abs(current_ratio - other_ratio) > 0.3:
                        return True
        
        return False
    
    def _determine_status(self, pose_results: Dict[str, Any], hands_results: Dict[str, Any], symmetry_score: float) -> str:
        """Apply the configured thresholds to the measured values."""
        # Only strict anatomy mode can lower the verdict.
        if not self.anatomy_strict:
            return "Valid"
        
        if not pose_results['detected']:
            return "Invalid"
        
        if pose_results['confidence'] < self.pose_confidence_threshold:
            return "Unsure"
        
        if symmetry_score < 0.5:
            return "Unsure"
        
        if hands_results['count'] > 2:
            return "Invalid"
        
        has_anomalies = self._check_finger_anomalies(hands_results)
        if has_anomalies:
            return "Invalid"
        
        return "Valid"
    
    def get_pose_landmarks_image(self, image: np.ndarray) -> np.ndarray:
        """Draw detected pose landmarks on an image."""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_image)
        
        annotated_image = image.copy()
        if results.pose_landmarks:
            self._mp_drawing.draw_landmarks(
                annotated_image,
                results.pose_landmarks,
                self._mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self._mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                connection_drawing_spec=self._mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
            )
        
        return annotated_image
    
    def get_hands_landmarks_image(self, image: np.ndarray) -> np.ndarray:
        """Draw detected hand landmarks on an image."""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_image)
        
        annotated_image = image.copy()
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self._mp_drawing.draw_landmarks(
                    annotated_image,
                    hand_landmarks,
                    self._mp_hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=self._mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
                    connection_drawing_spec=self._mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
                )
        
        return annotated_image






