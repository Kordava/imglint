"""Order configured checks by stage, exit on critical failures, and aggregate their verdicts."""

import logging
import time
from typing import Dict, Any, Tuple, List, Optional
from enum import Enum

from .base.base_validator import BaseValidator
from .mediapipe.presence_validator import PresenceValidator
from .opencv.background_validator import BackgroundValidator
from .opencv.contrast_validator import ContrastValidator
from .opencv.glare_shadows_validator import GlareShadowsValidator
from .opencv.occlusion_validator import OcclusionValidator
from .mediapipe.anatomy_validator import AnatomyValidator
from .mediapipe.hands_in_pocket_validator import HandsInPocketValidator


class ValidationStage(Enum):
    """Stages in the ordered validation cascade."""
    CHEAP_GATES = "cheap_gates"
    POSE_BASED = "pose_based"
    HANDS_BASED = "hands_based"
    EXPENSIVE = "expensive"


class ValidatorConfig:
    """Rule settings used when building the cascade."""
    
    def __init__(self, name: str, validator_class, enabled: bool = True, 
                 early_exit_on_invalid: bool = True, stage: str = "cheap_gates"):
        self.name = name
        self.validator_class = validator_class
        self.enabled = enabled
        self.early_exit_on_invalid = early_exit_on_invalid
        self.stage = stage


class ConfigurableCascadeValidator(BaseValidator):
    """Execute enabled validators in stages with optional early exit."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.logger = logging.getLogger(__name__)
        
        self.cascade_config = config.get('cascade_config', {})
        
        self._init_validators(config)
        
        self._build_validator_queue()
        
        self.stage_times = {}
        self.early_exits = 0
        self.total_validations = 0
    
    def _init_validators(self, config: Dict[str, Any]):
        """Initialize the validators available to the cascade."""
        try:
            self.validators = {
                'presence': PresenceValidator(config),
                'background': BackgroundValidator(config),
                'contrast': ContrastValidator(config),
                'glare_shadows': GlareShadowsValidator(config),
                'occlusion': OcclusionValidator(config),
                'anatomy': AnatomyValidator(config),
                'hands_in_pocket': HandsInPocketValidator(config)
            }
            
        except Exception as e:
            self.logger.error(f"Error initializing validators: {str(e)}")
            raise
    
    def _build_validator_queue(self):
        """Build the ordered rules from the stage configuration."""
        if isinstance(self.cascade_config, dict) and 'stages' in self.cascade_config:
            stages_config = self.cascade_config['stages']
        else:
            stages_config = {
                'cheap_gates': ['presence', 'background', 'contrast', 'glare_shadows', 'occlusion'],
                'pose_based': ['anatomy'],
                'hands_based': ['hands_in_pocket'],
                'expensive': []
            }
        
        if isinstance(self.cascade_config, dict) and 'validators' in self.cascade_config:
            validators_config = self.cascade_config['validators']
        else:
            validators_config = {}
        
        # Preserve the configured order within each stage.
        self.validator_queue = []
        
        for stage_name, validator_names in stages_config.items():
            stage_validators = []
            
            for validator_name in validator_names:
                if validator_name in self.validators:
                    validator_settings = validators_config.get(validator_name, {})
                    
                    validator_config = ValidatorConfig(
                        name=validator_name,
                        validator_class=self.validators[validator_name],
                        enabled=validator_settings.get('enabled', True),
                        early_exit_on_invalid=validator_settings.get('early_exit_on_invalid', True),
                        stage=stage_name
                    )
                    
                    stage_validators.append(validator_config)
            
            self.validator_queue.extend(stage_validators)
        
        self.logger.info(f"Built validator queue with {len(self.validator_queue)} validators")
    
    def validate(self, image_context) -> Tuple[str, Dict[str, Any]]:
        """Run the configured stages and stop early when a critical rule fails."""
        start_time = time.time()
        self.total_validations += 1
        
        validator_results = {}
        overall_metrics = {
            'stage_completed': [],
            'early_exit': False,
            'early_exit_reason': None,
            'processing_time_ms': 0.0,
            'validator_results': {}
        }
        
        try:
            for validator_config in self.validator_queue:
                if not validator_config.enabled:
                    continue
                
                stage_start = time.time()
                
                try:
                    status, metrics = validator_config.validator_class.validate(image_context)
                    validator_results[validator_config.name] = (status, metrics)
                    
                    stage_time = (time.time() - stage_start) * 1000
                    if validator_config.stage not in self.stage_times:
                        self.stage_times[validator_config.stage] = 0.0
                    self.stage_times[validator_config.stage] += stage_time
                    
                    if validator_config.stage not in overall_metrics['stage_completed']:
                        overall_metrics['stage_completed'].append(validator_config.stage)
                    
                    # A failed critical rule can stop the cascade here.
                    if (validator_config.early_exit_on_invalid and 
                        status == "Invalid" and 
                        self._is_critical_validator(validator_config.name)):
                        
                        overall_metrics['early_exit'] = True
                        overall_metrics['early_exit_reason'] = validator_config.name
                        self.early_exits += 1
                        break
                
                except Exception as e:
                    self.logger.error(f"Error in validator {validator_config.name}: {str(e)}")
                    validator_results[validator_config.name] = ("Invalid", {'error': str(e)})
                    
                    # An exception from a critical rule can also stop the cascade.
                    if validator_config.early_exit_on_invalid and self._is_critical_validator(validator_config.name):
                        overall_metrics['early_exit'] = True
                        overall_metrics['early_exit_reason'] = f"{validator_config.name}_error"
                        self.early_exits += 1
                        break
            
            overall_metrics['processing_time_ms'] = (time.time() - start_time) * 1000
            overall_metrics['validator_results'] = validator_results
            
            final_status = self._aggregate_status(validator_results)
            
            return final_status, overall_metrics
            
        except Exception as e:
            self.logger.error(f"Error in configurable cascade validation: {str(e)}")
            overall_metrics['processing_time_ms'] = (time.time() - start_time) * 1000
            overall_metrics['error'] = str(e)
            return "Invalid", overall_metrics
    
    def _is_critical_validator(self, validator_name: str) -> bool:
        """Check whether the rule can trigger an early exit."""
        if isinstance(self.cascade_config, dict) and 'critical_validators' in self.cascade_config:
            critical_validators = self.cascade_config['critical_validators']
        else:
            critical_validators = [
                'presence', 'contrast', 'glare_shadows', 'occlusion', 'anatomy', 'hands_in_pocket'
            ]
        return validator_name in critical_validators
    
    def _aggregate_status(self, validator_results: Dict[str, Tuple[str, Dict[str, Any]]]) -> str:
        """Combine staged verdicts using the cascade escalation policy."""
        critical_statuses = []
        
        for validator_name, (status, _) in validator_results.items():
            if self._is_critical_validator(validator_name):
                critical_statuses.append(status)
        
        if not critical_statuses:
            # An empty set of critical results defaults to Valid.
            return "Valid"
        
        if "Invalid" in critical_statuses:
            return "Invalid"
        
        if "Unsure" in critical_statuses:
            return "Unsure"
        
        return "Valid"
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Summarize request processing times."""
        avg_stage_times = {}
        for stage, total_time in self.stage_times.items():
            if self.total_validations > 0:
                avg_stage_times[stage] = total_time / self.total_validations
            else:
                avg_stage_times[stage] = 0.0
        
        early_exit_rate = 0.0
        if self.total_validations > 0:
            early_exit_rate = self.early_exits / self.total_validations
        
        return {
            'total_validations': self.total_validations,
            'early_exits': self.early_exits,
            'early_exit_rate': early_exit_rate,
            'avg_stage_times_ms': avg_stage_times,
            'stage_times_ms': self.stage_times,
            'validator_queue_length': len(self.validator_queue)
        }
    
    def update_cascade_config(self, new_config: Dict[str, Any]):
        """Apply new cascade settings and rebuild the rule queue."""
        self.cascade_config.update(new_config)
        self._build_validator_queue()
        self.logger.info("Cascade configuration updated")
    
    def get_cascade_config(self) -> Dict[str, Any]:
        """Return the current cascade settings."""
        if hasattr(self.cascade_config, 'model_dump'):
            return self.cascade_config.model_dump()
        elif hasattr(self.cascade_config, 'dict'):
            return self.cascade_config.dict()
        else:
            return self.cascade_config
