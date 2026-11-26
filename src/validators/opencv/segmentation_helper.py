"""Build clothing, background, and body-part masks from MediaPipe detections."""

import cv2
import numpy as np
from typing import Tuple, Dict, Any


class SegmentationHelper:
    """Build masks and extract components from MediaPipe segmentation and landmarks."""
    
    def __init__(self):
        self._selfie_segmentation = None
        self._pose = None
        self._hands = None
        self._mp_selfie_segmentation = None
        self._mp_pose = None
        self._mp_hands = None
    
    def _get_selfie_segmentation(self):
        """Initialize and return the segmentation model on demand."""
        if self._selfie_segmentation is None:
            import mediapipe as mp
            self._mp_selfie_segmentation = mp.solutions.selfie_segmentation
            self._selfie_segmentation = self._mp_selfie_segmentation.SelfieSegmentation(model_selection=1)
        return self._selfie_segmentation
    
    def _get_pose(self):
        """Initialize and return the pose detector on demand."""
        if self._pose is None:
            import mediapipe as mp
            self._mp_pose = mp.solutions.pose
            self._pose = self._mp_pose.Pose(
                static_image_mode=True,
                model_complexity=1,
                enable_segmentation=True,
                min_detection_confidence=0.5
            )
        return self._pose
    
    def _get_hands(self):
        """Initialize and return the hand detector on demand."""
        if self._hands is None:
            import mediapipe as mp
            self._mp_hands = mp.solutions.hands
            self._hands = self._mp_hands.Hands(
                static_image_mode=True,
                max_num_hands=2,
                min_detection_confidence=0.5
            )
        return self._hands
    
    def close(self):
        """Release native resources owned by this instance."""
        if self._selfie_segmentation is not None:
            self._selfie_segmentation.close()
            self._selfie_segmentation = None
        if self._pose is not None:
            self._pose.close()
            self._pose = None
        if self._hands is not None:
            self._hands.close()
            self._hands = None
    
    def get_clothes_mask(self, image: np.ndarray) -> np.ndarray:
        """Build a clothing mask from person segmentation and pose landmarks."""
        rgb_image = image
        
        results = self._get_selfie_segmentation().process(rgb_image)
        person_mask = results.segmentation_mask
        
        person_mask = (person_mask > 0.5).astype(np.uint8) * 255
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        person_mask = cv2.morphologyEx(person_mask, cv2.MORPH_CLOSE, kernel)
        person_mask = cv2.morphologyEx(person_mask, cv2.MORPH_OPEN, kernel)
        
        clothes_mask = self._exclude_head_and_hands(image, person_mask)
        
        return clothes_mask
    
    def get_background_mask(self, image: np.ndarray) -> np.ndarray:
        """Estimate the background mask from segmentation."""
        person_mask = self.get_person_mask(image)
        
        background_mask = cv2.bitwise_not(person_mask)
        
        return background_mask
    
    def get_person_mask(self, image: np.ndarray) -> np.ndarray:
        """Return the estimated person mask."""
        results = self._get_selfie_segmentation().process(image)
        
        person_mask = (results.segmentation_mask > 0.5).astype(np.uint8) * 255
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        person_mask = cv2.morphologyEx(person_mask, cv2.MORPH_CLOSE, kernel)
        
        return person_mask
    
    def get_hands_mask(self, image: np.ndarray) -> np.ndarray:
        """Estimate hand regions from detected hand landmarks."""
        results = self._get_hands().process(image)
        
        hands_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    x = int(landmark.x * image.shape[1])
                    y = int(landmark.y * image.shape[0])
                    landmarks.append([x, y])
                
                if len(landmarks) > 3:
                    hull = cv2.convexHull(np.array(landmarks))
                    cv2.fillPoly(hands_mask, [hull], 255)
        
        return hands_mask
    
    def get_hair_mask(self, image: np.ndarray) -> np.ndarray:
        """Estimate the hair region from pose landmarks."""
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        lower_hair = np.array([0, 0, 0])
        upper_hair = np.array([180, 255, 100])
        
        hair_mask = cv2.inRange(hsv, lower_hair, upper_hair)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_CLOSE, kernel)
        hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_OPEN, kernel)
        
        return hair_mask
    
    def get_items_mask(self, image: np.ndarray) -> np.ndarray:
        """Estimate regions that may contain accessories."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, 1, 20,
            param1=50, param2=30, minRadius=5, maxRadius=50
        )
        
        items_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            for (x, y, r) in circles:
                cv2.circle(items_mask, (x, y), r, 255, -1)
        
        return items_mask
    
    def _exclude_head_and_hands(self, image: np.ndarray, person_mask: np.ndarray) -> np.ndarray:
        """Remove estimated head and hand regions from the clothing mask."""
        clothes_mask = person_mask.copy()
        
        hands_mask = self.get_hands_mask(image)
        
        h, w = image.shape[:2]
        head_region = np.zeros_like(person_mask)
        head_region[:h//3, :] = 255
        
        clothes_mask = cv2.bitwise_and(clothes_mask, cv2.bitwise_not(hands_mask))
        clothes_mask = cv2.bitwise_and(clothes_mask, cv2.bitwise_not(head_region))
        
        return clothes_mask
    
    def get_pose_landmarks(self, image: np.ndarray) -> Dict[str, Any]:
        """Return the detected pose landmarks."""
        results = self._get_pose().process(image)
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            return {
                'detected': True,
                'landmarks': landmarks,
                'segmentation_mask': results.segmentation_mask
            }
        else:
            return {
                'detected': False,
                'landmarks': None,
                'segmentation_mask': None
            }
    
    def get_component_analysis(self, mask: np.ndarray, min_area_ratio: float = 0.02) -> Dict[str, Any]:
        """Describe the connected components of a mask."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        total_area = np.sum(mask > 0)
        min_area = total_area * min_area_ratio
        
        valid_components = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_area:
                valid_components.append({
                    'contour': contour,
                    'area': area,
                    'area_ratio': area / total_area if total_area > 0 else 0
                })
        
        return {
            'total_components': len(contours),
            'valid_components': len(valid_components),
            'components': valid_components,
            'total_area': total_area
        }






