"""Decode catalog images, run the full or staged checks, and assemble validation responses."""

import time
import logging
import json
from dataclasses import dataclass, field
import numpy as np
import hashlib
from typing import Dict, Any, Tuple
from datetime import datetime
import uuid

from pydantic import TypeAdapter

from .config.config import Config
from .image_context import ImageContext
from .validators.opencv.background_validator import BackgroundValidator
from .validators.opencv.contrast_validator import ContrastValidator
from .validators.opencv.glare_shadows_validator import GlareShadowsValidator
from .validators.opencv.occlusion_validator import OcclusionValidator
from .validators.mediapipe.anatomy_validator import AnatomyValidator
from .validators.mediapipe.presence_validator import PresenceValidator
from .validators.mediapipe.hands_in_pocket_validator import HandsInPocketValidator
from .validators.configurable_cascade_validator import ConfigurableCascadeValidator
from .validators.status_aggregator import StatusAggregator
from .models.models import (
    ValidationResponse, BackgroundRule, ContrastRule, 
    GlareShadowsRule, OcclusionRule, AnatomyRule,
    PresenceRule, HandsInPocketRule
)
from typing import Optional
from .storage.artifact_storage import ArtifactStorage


class InvalidImageError(ValueError):
    """The decoder rejected the uploaded bytes."""


@dataclass
class ValidationMetrics:
    """Counters shared by all active rule versions in the application."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_processing_time: float = 0.0
    status_counts: dict[str, int] = field(
        default_factory=lambda: {"Valid": 0, "Invalid": 0, "Unsure": 0}
    )

    def record_success(self, status: str, processing_time_ms: float) -> None:
        self.total_requests += 1
        self.successful_requests += 1
        self.total_processing_time += processing_time_ms
        self.status_counts[status] = self.status_counts.get(status, 0) + 1


class ValidationService:
    """Coordinate validators, response construction, and request metrics."""

    def __init__(
        self,
        config: Config,
        artifacts: Optional[ArtifactStorage] = None,
        *,
        metrics: ValidationMetrics | None = None,
    ):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.metrics = metrics if metrics is not None else ValidationMetrics()

        config_dict = {
            # Background
            'background_min_mean_L': config.background.min_mean_L,
            'background_max_var_L': config.background.max_var_L,
            'background_enabled': config.features.background_enabled,
            
            # Contrast
            'contrast_delta_mu_L': config.contrast.delta_mu_L,
            'contrast_enabled': config.features.contrast_enabled,
            
            # Glare/Shadows
            'glare_shadows_max_glare_pct': config.glare_shadows.max_glare_pct,
            'glare_shadows_max_shadow_pct': config.glare_shadows.max_shadow_pct,
            'glare_shadows_enabled': config.features.glare_shadows_enabled,
            
            # Occlusion
            'occlusion_valid_max': config.occlusion.valid_max,
            'occlusion_unsure_max': config.occlusion.unsure_max,
            'occlusion_min_component_area_ratio': config.occlusion.min_component_area_ratio,
            'occlusion_edge_ignore_ratio': config.occlusion.edge_ignore_ratio,
            'occlusion_enabled': config.features.occlusion_enabled,
            
            # Anatomy
            'anatomy_enabled': config.features.anatomy_enabled,
            'anatomy_strict': config.features.anatomy_strict,
            'anatomy_min_pose_confidence': config.anatomy.min_pose_confidence,
            'anatomy_min_hand_confidence': config.anatomy.min_hand_confidence,
            
            # Presence
            'presence_min_person_area_ratio': config.presence.min_person_area_ratio,
            'presence_unsure_person_area_ratio': config.presence.unsure_person_area_ratio,
            'presence_min_pose_keypoints': config.presence.min_pose_keypoints,
            
            # Hands in pocket
            'hands_in_pocket_valid_max_pct': config.hands_in_pocket.valid_max_pct,
            'hands_in_pocket_invalid_min_pct': config.hands_in_pocket.invalid_min_pct,
            
            'cheap_rules': config.cheap_rules,
            'light_anatomy': config.light_anatomy,
            'expensive_anatomy': config.expensive_anatomy,
            'aggregation': config.aggregation,
            'cascade_config': config.cascade_config,
            
            # Artifacts
            'artifacts_enabled': config.features.artifacts_enabled
        }
        
        if config.hot_reload_enabled:
            # The cascade reads its stage and rule settings as a mapping.
            cascade = config.cascade_config.model_dump(mode="json")
            boolean = TypeAdapter(bool)
            for settings in cascade["validators"].values():
                for key in ("enabled", "early_exit_on_invalid"):
                    settings[key] = boolean.validate_python(settings.get(key, True))
            config_dict["cascade_config"] = cascade

        self.artifacts = artifacts
        
        self.cascade_validator = ConfigurableCascadeValidator(config_dict)
        
        # Keep separate rule instances for the full validation path.
        self.background_validator = BackgroundValidator(config_dict, artifacts=self.artifacts)
        self.contrast_validator = ContrastValidator(config_dict)
        self.glare_shadows_validator = GlareShadowsValidator(config_dict)
        self.occlusion_validator = OcclusionValidator(config_dict)
        self.anatomy_validator = AnatomyValidator(config_dict)
        self.presence_validator = PresenceValidator(config_dict)
        self.hands_in_pocket_validator = HandsInPocketValidator(config_dict)
        self.status_aggregator = StatusAggregator(
            anatomy_strict=config.anatomy_strict,
            rule_weights=config.rule_weights
        )
        
        self.ruleset_version = "1.0.1"
        self.ruleset_checksum = (
            self._generate_live_checksum(config_dict)
            if config.hot_reload_enabled
            else self._generate_ruleset_checksum()
        )

    def _generate_live_checksum(self, validator_settings: Dict[str, Any]) -> str:
        """Hash the normalized inputs shared by the validators and aggregator."""
        settings = validator_settings.copy()
        for section in ("cheap_rules", "light_anatomy", "expensive_anatomy", "aggregation"):
            settings[section] = settings[section].model_dump(mode="json")
        cascade = settings["cascade_config"]
        # Stage order affects early exits, unlike the order of other mapping keys.
        settings["cascade_config"] = {**cascade, "stages": list(cascade["stages"].items())}
        settings["rule_weights"] = self.config.rule_weights.model_dump(mode="json")
        settings["downscale_to"] = self.config.downscale_to
        serialized = json.dumps(settings, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    
    def _generate_ruleset_checksum(self) -> str:
        """Hash the rule configuration for response metadata."""
        config_data = {
            'background_min_mean_L': self.config.background_min_mean_L,
            'background_max_var_L': self.config.background_max_var_L,
            'contrast_delta_mu_L': self.config.contrast_delta_mu_L,
            'glare_shadows_max_glare_pct': self.config.glare_shadows_max_glare_pct,
            'glare_shadows_max_shadow_pct': self.config.glare_shadows_max_shadow_pct,
            'occlusion_valid_max': self.config.occlusion_valid_max,
            'occlusion_unsure_max': self.config.occlusion_unsure_max,
            'anatomy_strict': self.config.anatomy_strict
        }
        
        config_str = str(sorted(config_data.items()))
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]
    
    def validate_image_cascade(self, image_bytes: bytes, image_id: str = None) -> ValidationResponse:
        """Validate one image through the configured cascade."""
        start_time = time.time()
        if image_id is None:
            image_id = str(uuid.uuid4())
        
        try:
            image = self._bytes_to_image(image_bytes)
            
            image = self._optimized_preprocess_image(image)
            
            image_ctx = ImageContext(image, downscale_to=self.config.downscale_to)
            
            try:
                overall_status, cascade_metrics = self.cascade_validator.validate(image_ctx)
                
                response = self._create_cascade_response(
                    image_id, overall_status, cascade_metrics, start_time
                )
                
                return response
                
            finally:
                image_ctx.close()
            
        except Exception as e:
            self.logger.error(f"Error during cascade validation: {str(e)}")
            raise

    def validate_image(self, image_bytes: bytes, image_id: str = None) -> ValidationResponse:
        """Validate a single image and report the rule results."""
        start_time = time.time()
        if image_id is None:
            image_id = str(uuid.uuid4())
        
        try:
            image = self._bytes_to_image(image_bytes)
            
            image = self._optimized_preprocess_image(image)
            
            image_ctx = ImageContext(image, downscale_to=self.config.downscale_to)
            
            try:
                rule_results = self._validate_all_rules_optimized(image_ctx)
                
                overall_status = self.status_aggregator.aggregate_statuses(rule_results)
                
                response = self._create_response(
                    image_id, overall_status, rule_results, start_time
                )
                
                return response
                
            finally:
                image_ctx.close()
            
        except Exception as e:
            self.logger.error(f"Error during optimized validation: {str(e)}")
            raise
    
    def _bytes_to_image(self, image_bytes: bytes) -> np.ndarray:
        """Decode uploaded bytes into an RGB image."""
        import cv2
        import numpy as np
        
        nparr = np.frombuffer(image_bytes, np.uint8)
        try:
            image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except cv2.error as exc:
            if exc.code != cv2.Error.StsAssert:
                raise
            raise InvalidImageError(str(exc)) from exc

        if image_bgr is None:
            raise InvalidImageError("Не удалось декодировать изображение")
        
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        return image_rgb
    
    def _optimized_preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Pass the image through at its original resolution."""
        h, w = image.shape[:2]
        max_dim = max(h, w)
        
        # Keep the input resolution here to preserve hand detection accuracy.
        return image
        
        if max_dim > 1024:
            target_size = 256
        elif max_dim > 512:
            target_size = 384
        else:
            return image
        
        scale = target_size / max_dim
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        import cv2
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        
        return image
    
    def _validate_all_rules_optimized(self, image_ctx: ImageContext) -> Dict[str, Tuple[str, Dict[str, Any]]]:
        """Run the enabled rules against a shared image context."""
        rule_results = {}
        
        try:
            bg_status, bg_metrics = self.background_validator.validate(image_ctx)
            rule_results['background'] = (bg_status, bg_metrics)
        except Exception as e:
            self.logger.error(f"Background validation error: {str(e)}")
            rule_results['background'] = ("Invalid", {'error': str(e)})
        
        try:
            ct_status, ct_metrics = self.contrast_validator.validate(image_ctx)
            rule_results['contrast'] = (ct_status, ct_metrics)
        except Exception as e:
            self.logger.error(f"Contrast validation error: {str(e)}")
            rule_results['contrast'] = ("Invalid", {'error': str(e)})
        
        try:
            gs_status, gs_metrics = self.glare_shadows_validator.validate(image_ctx)
            rule_results['glare_shadows'] = (gs_status, gs_metrics)
        except Exception as e:
            self.logger.error(f"Glare/Shadows validation error: {str(e)}")
            rule_results['glare_shadows'] = ("Invalid", {'error': str(e)})
        
        try:
            occ_status, occ_metrics = self.occlusion_validator.validate(image_ctx)
            rule_results['occlusion'] = (occ_status, occ_metrics)
        except Exception as e:
            self.logger.error(f"Occlusion validation error: {str(e)}")
            rule_results['occlusion'] = ("Invalid", {'error': str(e)})
        
        try:
            anatomy_status, anatomy_metrics = self.anatomy_validator.validate(image_ctx)
            rule_results['anatomy'] = (anatomy_status, anatomy_metrics)
        except Exception as e:
            self.logger.error(f"Anatomy validation error: {str(e)}")
            rule_results['anatomy'] = ("Invalid", {'error': str(e)})
        
        try:
            presence_status, presence_metrics = self.presence_validator.validate(image_ctx)
            rule_results['presence'] = (presence_status, presence_metrics)
        except Exception as e:
            self.logger.error(f"Presence validation error: {str(e)}")
            rule_results['presence'] = ("Invalid", {'error': str(e)})
        
        try:
            hands_status, hands_metrics = self.hands_in_pocket_validator.validate(image_ctx)
            rule_results['hands_in_pocket'] = (hands_status, hands_metrics)
        except Exception as e:
            self.logger.error(f"Hands in pocket validation error: {str(e)}")
            rule_results['hands_in_pocket'] = ("Invalid", {'error': str(e)})
        
        return rule_results
    
    def _create_response(
        self, 
        image_id: str, 
        overall_status: str, 
        rule_results: Dict[str, Tuple[str, Dict[str, Any]]], 
        start_time: float
    ) -> ValidationResponse:
        """Combine full-validation results into an API response."""
        
        processing_time_ms = (time.time() - start_time) * 1000
        
        bg_metrics = rule_results['background'][1]
        variance_L_api = None
        if 'variance_L' in bg_metrics and bg_metrics['variance_L'] is not None:
            # Convert normalized variance to LAB lightness units squared for the API.
            variance_L_api = float(bg_metrics['variance_L'] * (255.0 ** 2))

        background = BackgroundRule(
            status=rule_results['background'][0],
            mean_L=float(bg_metrics.get('mean_L', 0.0)),                 # Already in the 0–255 lightness range.
            variance_L=variance_L_api if variance_L_api is not None else 0.0,  # 0..255^2
            uniformity_mse=float(bg_metrics.get('uniformity_mse', 0.0)), # 0..1
            background_area_ratio=float(bg_metrics.get('background_area_ratio', 0.0)),
            evidence_url=bg_metrics.get('evidence_url')
        )
        
        contrast = ContrastRule(
            status=rule_results['contrast'][0],
            delta_mu_L=rule_results['contrast'][1].get('delta_mu_L', 0.0)
        )
        
        glare_shadows = GlareShadowsRule(
            status=rule_results['glare_shadows'][0],
            glare_pct=rule_results['glare_shadows'][1].get('glare_pct', 0.0),
            shadow_pct=rule_results['glare_shadows'][1].get('shadow_pct', 0.0),
            glare_heatmap_url=rule_results['glare_shadows'][1].get('glare_heatmap_url'),
            shadow_heatmap_url=rule_results['glare_shadows'][1].get('shadow_heatmap_url')
        )
        
        occlusion = OcclusionRule(
            status=rule_results['occlusion'][0],
            occlusion_pct=rule_results['occlusion'][1].get('occlusion_pct', 0.0),
            hands_pct=rule_results['occlusion'][1].get('hands_pct', 0.0),
            hair_pct=rule_results['occlusion'][1].get('hair_pct', 0.0),
            items_pct=rule_results['occlusion'][1].get('items_pct', 0.0),
            evidence_url=rule_results['occlusion'][1].get('evidence_url')
        )
        
        anatomy = AnatomyRule(
            status=rule_results['anatomy'][0],
            pose_detected=rule_results['anatomy'][1].get('pose_detected', False),
            pose_confidence=rule_results['anatomy'][1].get('pose_confidence', 0.0),
            hands_detected=rule_results['anatomy'][1].get('hands_detected', False),
            hands_count=rule_results['anatomy'][1].get('hands_count', 0),
            symmetry_score=rule_results['anatomy'][1].get('symmetry_score', 0.0),
            anatomy_strict=rule_results['anatomy'][1].get('anatomy_strict', False),
            fingers_visible_count=rule_results['anatomy'][1].get('fingers_visible_count', 0),
            elbow_angle_deg=rule_results['anatomy'][1].get('elbow_angle_deg'),
            knee_angle_deg=rule_results['anatomy'][1].get('knee_angle_deg'),
            pose_landmarks_url=rule_results['anatomy'][1].get('pose_landmarks_url'),
            hands_landmarks_url=rule_results['anatomy'][1].get('hands_landmarks_url')
        )
        
        if 'presence' in rule_results:
            presence_metrics = rule_results['presence'][1]
            presence = PresenceRule(
                status=rule_results['presence'][0],
                person_area_ratio=presence_metrics.get('person_area_ratio', 0.0),
                pose_keypoints_count=presence_metrics.get('pose_keypoints_count', 0),
                pose_confidence=presence_metrics.get('pose_confidence', 0.0),
                segmentation_available=presence_metrics.get('segmentation_available', False)
            )
        else:
            presence = PresenceRule(
                status="Unsure",
                person_area_ratio=0.0,
                pose_keypoints_count=0,
                pose_confidence=0.0,
                segmentation_available=False
            )
        
        if 'hands_in_pocket' in rule_results:
            hands_metrics = rule_results['hands_in_pocket'][1]
            hands_in_pocket = HandsInPocketRule(
                status=rule_results['hands_in_pocket'][0],
                hand_in_pocket_pct=hands_metrics.get('hands_in_pocket_pct', 0.0),
                hands_detected=hands_metrics.get('hands_detected', False),
                hands_count=hands_metrics.get('hands_count', 0),
                pocket_zones_analyzed=hands_metrics.get('pocket_zones_analyzed', 0)
            )
        else:
            hands_in_pocket = HandsInPocketRule(
                status="Valid",
                hand_in_pocket_pct=0.0,
                hands_detected=False,
                hands_count=0,
                pocket_zones_analyzed=0
            )
        
        trace_id = f"trace_{uuid.uuid4().hex[:12]}"
        
        self.metrics.record_success(overall_status, processing_time_ms)
        
        return ValidationResponse(
            timestamp=datetime.utcnow().isoformat(),
            image_id=image_id,
            trace_id=trace_id,
            ruleset_version=self.ruleset_version,
            ruleset_checksum=self.ruleset_checksum,
            status=overall_status,
            background=background,
            contrast=contrast,
            glare_shadows=glare_shadows,
            occlusion=occlusion,
            anatomy=anatomy,
            presence=presence,
            hands_in_pocket=hands_in_pocket,
            processing_time_ms=processing_time_ms
        )
    
    def _create_cascade_response(
        self, 
        image_id: str, 
        overall_status: str, 
        cascade_metrics: Dict[str, Any], 
        start_time: float
    ) -> ValidationResponse:
        """Combine staged rule results and early exit details into an API response."""
        
        processing_time_ms = (time.time() - start_time) * 1000
        
        validator_results = cascade_metrics.get('validator_results', {})
        
        background = BackgroundRule(
            status=validator_results.get('background', ('Valid', {}))[0],
            mean_L=validator_results.get('background', ('Valid', {}))[1].get('mean_L', 0.0),
            variance_L=validator_results.get('background', ('Valid', {}))[1].get('variance_L', 0.0),
            uniformity_mse=validator_results.get('background', ('Valid', {}))[1].get('uniformity_mse', 0.0),
            background_area_ratio=validator_results.get('background', ('Valid', {}))[1].get('background_area_ratio', 0.0),
            evidence_url=validator_results.get('background', ('Valid', {}))[1].get('evidence_url')
        )
        
        contrast = ContrastRule(
            status=validator_results.get('contrast', ('Valid', {}))[0],
            delta_mu_L=validator_results.get('contrast', ('Valid', {}))[1].get('delta_mu_L', 0.0)
        )
        
        glare_shadows = GlareShadowsRule(
            status=validator_results.get('glare_shadows', ('Valid', {}))[0],
            glare_pct=validator_results.get('glare_shadows', ('Valid', {}))[1].get('glare_pct', 0.0),
            shadow_pct=validator_results.get('glare_shadows', ('Valid', {}))[1].get('shadow_pct', 0.0),
            glare_heatmap_url=validator_results.get('glare_shadows', ('Valid', {}))[1].get('glare_heatmap_url'),
            shadow_heatmap_url=validator_results.get('glare_shadows', ('Valid', {}))[1].get('shadow_heatmap_url')
        )
        
        occlusion = OcclusionRule(
            status=validator_results.get('occlusion', ('Valid', {}))[0],
            occlusion_pct=validator_results.get('occlusion', ('Valid', {}))[1].get('occlusion_pct', 0.0),
            hands_pct=validator_results.get('occlusion', ('Valid', {}))[1].get('hands_pct', 0.0),
            hair_pct=validator_results.get('occlusion', ('Valid', {}))[1].get('hair_pct', 0.0),
            items_pct=validator_results.get('occlusion', ('Valid', {}))[1].get('items_pct', 0.0),
            evidence_url=validator_results.get('occlusion', ('Valid', {}))[1].get('evidence_url')
        )
        
        anatomy = AnatomyRule(
            status=validator_results.get('anatomy', ('Valid', {}))[0],
            pose_detected=validator_results.get('anatomy', ('Valid', {}))[1].get('pose_detected', False),
            pose_confidence=validator_results.get('anatomy', ('Valid', {}))[1].get('pose_confidence', 0.0),
            hands_detected=validator_results.get('anatomy', ('Valid', {}))[1].get('hands_detected', False),
            hands_count=validator_results.get('anatomy', ('Valid', {}))[1].get('hands_count', 0),
            symmetry_score=validator_results.get('anatomy', ('Valid', {}))[1].get('symmetry_score', 0.0),
            anatomy_strict=validator_results.get('anatomy', ('Valid', {}))[1].get('anatomy_strict', False),
            fingers_visible_count=validator_results.get('anatomy', ('Valid', {}))[1].get('fingers_visible_count', 0),
            elbow_angle_deg=validator_results.get('anatomy', ('Valid', {}))[1].get('elbow_angle_deg'),
            knee_angle_deg=validator_results.get('anatomy', ('Valid', {}))[1].get('knee_angle_deg'),
            pose_landmarks_url=validator_results.get('anatomy', ('Valid', {}))[1].get('pose_landmarks_url'),
            hands_landmarks_url=validator_results.get('anatomy', ('Valid', {}))[1].get('hands_landmarks_url')
        )
        
        if 'presence' in validator_results:
            presence_metrics = validator_results['presence'][1]
            presence = PresenceRule(
                status=validator_results['presence'][0],
                person_area_ratio=presence_metrics.get('person_area_ratio', 0.0),
                pose_keypoints_count=presence_metrics.get('pose_keypoints_count', 0),
                pose_confidence=presence_metrics.get('pose_confidence', 0.0),
                segmentation_available=presence_metrics.get('segmentation_available', False)
            )
        else:
            presence = PresenceRule(
                status="Unsure",
                person_area_ratio=0.0,
                pose_keypoints_count=0,
                pose_confidence=0.0,
                segmentation_available=False
            )
        
        if 'hands_in_pocket' in validator_results:
            hands_metrics = validator_results['hands_in_pocket'][1]
            hands_in_pocket = HandsInPocketRule(
                status=validator_results['hands_in_pocket'][0],
                hand_in_pocket_pct=hands_metrics.get('hands_in_pocket_pct', 0.0),
                hands_detected=hands_metrics.get('hands_detected', False),
                hands_count=hands_metrics.get('hands_count', 0),
                pocket_zones_analyzed=hands_metrics.get('pocket_zones_analyzed', 0)
            )
        else:
            hands_in_pocket = HandsInPocketRule(
                status="Valid",
                hand_in_pocket_pct=0.0,
                hands_detected=False,
                hands_count=0,
                pocket_zones_analyzed=0
            )
        
        trace_id = f"trace_{uuid.uuid4().hex[:12]}"
        
        self.metrics.record_success(overall_status, processing_time_ms)
        
        return ValidationResponse(
            timestamp=datetime.utcnow().isoformat(),
            image_id=image_id,
            trace_id=trace_id,
            ruleset_version=self.ruleset_version,
            ruleset_checksum=self.ruleset_checksum,
            status=overall_status,
            stage_completed=cascade_metrics.get('stage_completed', []),
            early_exit=cascade_metrics.get('early_exit', False),
            early_exit_reason=cascade_metrics.get('early_exit_reason'),
            background=background,
            contrast=contrast,
            glare_shadows=glare_shadows,
            occlusion=occlusion,
            anatomy=anatomy,
            presence=presence,
            hands_in_pocket=hands_in_pocket,
            processing_time_ms=processing_time_ms
        )
    
    def get_metrics(self) -> Dict[str, Any]:
        """Return the current service metrics."""
        avg_processing_time = 0.0
        if self.metrics.total_requests > 0:
            avg_processing_time = self.metrics.total_processing_time / self.metrics.total_requests
        
        error_rate = 0.0
        if self.metrics.total_requests > 0:
            error_rate = self.metrics.failed_requests / self.metrics.total_requests
        
        return {
            "total_requests": self.metrics.total_requests,
            "successful_requests": self.metrics.successful_requests,
            "failed_requests": self.metrics.failed_requests,
            "avg_processing_time_ms": avg_processing_time,
            "error_rate": error_rate,
            "status_counts": self.metrics.status_counts.copy()
        }
