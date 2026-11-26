"""Define the validator interface and common image preprocessing."""

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, closing, nullcontext
from typing import Dict, Any, Tuple, Optional, Union
import cv2
import numpy as np
from PIL import Image
import io

from ...image_context import ImageContext


class BaseValidator(ABC):
    """Common interface and preprocessing for image validators."""
    
    def __init__(self, config: Dict[str, Any]):
        if config is None:
            raise TypeError("Config cannot be None")
        if not isinstance(config, dict):
            raise TypeError(f"Config must be a dict, got {type(config)}")
        self.config = config
    
    @abstractmethod
    def validate(self, image: Union[np.ndarray, 'ImageContext']) -> Tuple[str, Dict[str, Any]]:
        """Return a verdict and measurements for the input image."""
        pass
    
    def preprocess_image(self, image: np.ndarray, target_size: int = 1024) -> np.ndarray:
        """Convert and resize the image for validation."""
        if len(image.shape) == 3 and image.shape[2] == 3:
            # BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        h, w = image.shape[:2]
        max_dim = max(h, w)
        
        if max_dim > target_size:
            scale = target_size / max_dim
            new_w = int(w * scale)
            new_h = int(h * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        return image
    
    def bytes_to_image(self, image_bytes: bytes) -> np.ndarray:
        """Decode uploaded bytes into an image array."""
        pil_image = Image.open(io.BytesIO(image_bytes))
        
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        image = np.array(pil_image)
        
        return image
    
    def __repr__(self):
        """Return a compact description for debugging."""
        return f"{self.__class__.__name__}(config={self.config})"
    
    def __eq__(self, other):
        """Compare the configured values."""
        if not isinstance(other, BaseValidator):
            return False
        return (self.__class__ == other.__class__ and 
                self.config == other.config)
    
    def __hash__(self):
        """Hash the configured values."""
        return hash((self.__class__, tuple(sorted(self.config.items()))))
    
    def _image_context(
        self, image: Union[np.ndarray, ImageContext]
    ) -> AbstractContextManager[ImageContext]:
        """Own a context for raw RGB and borrow an existing context."""
        if isinstance(image, np.ndarray):
            return closing(ImageContext(image))
        return nullcontext(image)
