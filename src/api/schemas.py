"""Models for validation requests and batch responses."""
from typing import Dict, Any, List, Optional
from pydantic import BaseModel


class ValidationRequest(BaseModel):
    """Single-image request with a base64 payload and rule options."""
    image: str  # base64 encoded image
    rules: Optional[str] = None
    evidence: bool = False


class BatchValidationRequest(BaseModel):
    """Batch request with base64 images and shared rule options."""
    images: List[str]  # Base64-encoded images.
    rules: Optional[str] = None
    evidence: bool = False


class BatchValidationResponse(BaseModel):
    """Per-image results and timing for a validation batch."""
    batch_trace_id: str
    results: List[Dict[str, Any]]
    total_images: int
    processing_time_ms: float

