"""Response models and rule measurements returned by the validation API."""

from typing import Literal, Optional, List
from pydantic import BaseModel, Field
from datetime import datetime


RuleStatus = Literal["Valid", "Invalid", "Unsure"]

OverallStatus = Literal["Valid", "Invalid", "Unsure"]


class BackgroundRule(BaseModel):
    """Background lightness, uniformity, coverage, and verdict."""
    status: RuleStatus
    mean_L: float = Field(ge=0, le=255, description="Mean LAB L channel value (0..255)")
    variance_L: float = Field(ge=0, le=65025, description="Variance of LAB L channel (0..255²)")
    uniformity_mse: float = Field(ge=0, le=1, description="Background uniformity MSE (0..1)")
    background_area_ratio: float = Field(ge=0, le=1, description="Background area ratio (0..1)")
    evidence_url: Optional[str] = Field(None, description="URL to background mask artifact")


class ContrastRule(BaseModel):
    """Clothing-to-background contrast and verdict."""
    status: RuleStatus
    delta_mu_L: float = Field(ge=0, le=1, description="Contrast delta in LAB L channel (0..1)")


class GlareShadowsRule(BaseModel):
    """Glare and shadow measurements and verdict."""
    status: RuleStatus
    glare_pct: float = Field(ge=0, le=100, description="Percentage of glare pixels (0..100)")
    shadow_pct: float = Field(ge=0, le=100, description="Percentage of shadow pixels (0..100)")
    glare_heatmap_url: Optional[str] = Field(None, description="URL to glare heatmap artifact")
    shadow_heatmap_url: Optional[str] = Field(None, description="URL to shadow heatmap artifact")


class OcclusionRule(BaseModel):
    """Occlusion coverage by source and verdict."""
    status: RuleStatus
    occlusion_pct: float = Field(ge=0, le=100, description="Total occlusion percentage (0..100)")
    hands_pct: float = Field(ge=0, le=100, description="Hands occlusion percentage (0..100)")
    hair_pct: float = Field(ge=0, le=100, description="Hair occlusion percentage (0..100)")
    items_pct: float = Field(ge=0, le=100, description="Items occlusion percentage (0..100)")
    evidence_url: Optional[str] = Field(None, description="URL to occlusion mask artifact")


class PresenceRule(BaseModel):
    """Person coverage, pose confidence, and verdict."""
    status: RuleStatus
    person_area_ratio: float = Field(ge=0, le=1, description="Person area ratio (0..1)")
    pose_keypoints_count: int = Field(ge=0, description="Number of pose keypoints detected")
    pose_confidence: float = Field(ge=0, le=1, description="Pose detection confidence (0..1)")
    segmentation_available: bool = Field(description="Whether segmentation was available")


class HandsInPocketRule(BaseModel):
    """Hand detections, pocket zone coverage, and verdict."""
    status: RuleStatus
    hand_in_pocket_pct: float = Field(ge=0, le=1, description="Hand in pocket percentage (0..1)")
    hands_detected: bool = Field(description="Whether hands were detected")
    hands_count: int = Field(ge=0, le=2, description="Number of hands detected (0..2)")
    pocket_zones_analyzed: int = Field(ge=0, description="Number of pocket zones analyzed")


class AnatomyRule(BaseModel):
    """Pose, hand, and symmetry measurements and verdict."""
    status: RuleStatus
    pose_detected: bool = Field(description="Whether pose was detected")
    pose_confidence: float = Field(ge=0, le=1, description="Pose detection confidence (0..1)")
    hands_detected: bool = Field(description="Whether hands were detected")
    hands_count: int = Field(ge=0, le=2, description="Number of hands detected (0..2)")
    symmetry_score: float = Field(ge=0, le=1, description="Body symmetry score (0..1)")
    anatomy_strict: bool = Field(description="Whether anatomy validation is strict")
    fingers_visible_count: int = Field(ge=0, le=10, description="Number of visible fingertips (0..10)")
    elbow_angle_deg: Optional[float] = Field(None, ge=0, le=180, description="Elbow angle in degrees")
    knee_angle_deg: Optional[float] = Field(None, ge=0, le=180, description="Knee angle in degrees")
    pose_landmarks_url: Optional[str] = Field(None, description="URL to pose landmarks artifact")
    hands_landmarks_url: Optional[str] = Field(None, description="URL to hands landmarks artifact")


class ValidationResponse(BaseModel):
    """Overall verdict, individual rule results, and request metadata."""
    timestamp: str
    image_id: str
    trace_id: str = Field(description="Unique trace identifier for request tracking")
    ruleset_version: str = Field(description="Version of validation ruleset")
    ruleset_checksum: str = Field(description="Checksum of validation ruleset configuration")
    status: OverallStatus
    stage_completed: Optional[List[str]] = Field(None, description="List of completed validation stages")
    early_exit: Optional[bool] = Field(None, description="Whether validation exited early")
    early_exit_reason: Optional[str] = Field(None, description="Reason for early exit (validator name)")
    background: BackgroundRule
    contrast: ContrastRule
    glare_shadows: GlareShadowsRule
    occlusion: OcclusionRule
    anatomy: AnatomyRule
    presence: PresenceRule = Field(description="Presence validation result")
    hands_in_pocket: HandsInPocketRule = Field(description="Hands in pocket validation result")
    processing_time_ms: float = Field(ge=0, description="Total processing time in milliseconds")


class ValidationError(BaseModel):
    """Structured error returned by the validation API."""
    error_code: str = Field(description="Standardized error code")
    message: str = Field(description="Human-readable error message")
    details: Optional[dict] = Field(None, description="Additional error details")
    timestamp: datetime = Field(description="Error timestamp")
    trace_id: Optional[str] = Field(None, description="Request trace identifier")
