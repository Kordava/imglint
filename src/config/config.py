"""Define validator thresholds and merge YAML settings with runtime overrides."""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
from pydantic_settings import BaseSettings
from pydantic import field_validator, Field, ConfigDict, PrivateAttr


THRESHOLDS_PATH = Path(__file__).resolve().parents[2] / "thresholds.yaml"


class BackgroundConfig(BaseSettings):
    """Thresholds for background lightness and uniformity."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    min_mean_L: float = Field(default=200.0, ge=0.0, le=255.0, description="Минимальная средняя яркость L в LAB (0-255)")
    max_var_L: float = Field(default=0.047, ge=0.0, le=1.0, description="Максимальная дисперсия L в долях (0-1)")
    max_uniformity_mse: float = Field(default=0.2, ge=0.0, le=1.0, description="MSE однородности фона (0-1)")
    
    @field_validator('min_mean_L')
    @classmethod
    def validate_mean_L(cls, v):
        if not 0 <= v <= 255:
            raise ValueError('min_mean_L must be between 0 and 255')
        return v
    
    @field_validator('max_var_L', 'max_uniformity_mse')
    @classmethod
    def validate_fraction(cls, v):
        if not 0 <= v <= 1:
            raise ValueError('Value must be between 0 and 1')
        return v


class ContrastConfig(BaseSettings):
    """Thresholds for contrast along the clothing boundary."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    delta_mu_L: float = Field(default=0.30, ge=0.0, le=1.0, description="Разность средних яркостей L нормированная (0-1)")
    p50_valid_min: float = Field(default=12, ge=0, description="Минимальное значение p50 для Valid статуса")
    p50_invalid_max: float = Field(default=10, ge=0, description="Максимальное значение p50 для Invalid статуса")
    roi_min_area_ratio: float = Field(default=0.02, ge=0, le=1, description="Минимальная доля площади ROI (0-1)")
    
    @field_validator('delta_mu_L', 'roi_min_area_ratio')
    @classmethod
    def validate_fraction(cls, v):
        if not 0 <= v <= 1:
            raise ValueError('Value must be between 0 and 1')
        return v


class GlareShadowsConfig(BaseSettings):
    """Glare and shadow thresholds for each garment mode."""
    
    model_config = ConfigDict(validate_assignment=True, extra='allow')
    
    # Compatibility fields used by the configuration API and checksum.
    max_glare_pct: float = Field(default=0.05, ge=0.0, le=1.0)
    max_shadow_pct: float = Field(default=0.05, ge=0.0, le=1.0)

    # Glare verdict bands for each garment mode.
    glare_valid_max_share: float = Field(default=0.00010, ge=0.0, le=1.0, description="Максимальная доля бликов для Valid")
    glare_invalid_min_share: float = Field(default=0.00030, ge=0.0, le=1.0, description="Минимальная доля бликов для Invalid")
    glare_patch_min_area: float = Field(default=0.00005, ge=0.0, le=1.0, description="Минимальная площадь патча блика")
    glare_patch_min_L_gain: float = Field(default=8, ge=0, le=255, description="Минимальный прирост L над p99 ROI")
    glare_threshold_Y: int = Field(default=250, ge=0, le=255, description="Порог яркости для детекции бликов")
    glare_S_max: int = Field(default=35, ge=0, le=255, description="Максимальная насыщенность HSV S")
    glare_var_local_max: float = Field(default=6.0, ge=0.0, description="Максимальная локальная дисперсия")
    glare_k_local: int = Field(default=5, ge=3, le=15, description="Размер окна для локальной дисперсии")
    
    # Shadow verdict bands for each garment mode.
    shadow_valid_max_share: float = Field(default=0.00050, ge=0.0, le=1.0, description="Максимальная доля теней для Valid")
    shadow_invalid_min_share: float = Field(default=0.00080, ge=0.0, le=1.0, description="Минимальная доля теней для Invalid")
    shadow_patch_min_area: float = Field(default=0.00007, ge=0.0, le=1.0, description="Минимальная площадь патча тени")
    shadow_patch_min_L_drop: float = Field(default=10, ge=0, le=255, description="Минимальное падение L от p5")
    shadow_threshold_Y: int = Field(default=5, ge=0, le=255, description="Порог темноты для детекции теней")
    shadow_var_local_max: float = Field(default=8.0, ge=0.0, description="Максимальная локальная дисперсия")
    shadow_chroma_ratio_tau: float = Field(default=0.08, ge=0.0, le=1.0, description="Порог для chroma ratio")
    
    # White-mode
    white_median_L_min: int = Field(default=210, ge=0, le=255, description="Порог для white mode")
    white_IQR_L_max: int = Field(default=12, ge=0, le=255, description="Максимальная вариация L для white mode")
    white_S_p75_max: int = Field(default=35, ge=0, le=255, description="Максимальная насыщенность для white mode")
    white_glare_use_share_rule: bool = Field(default=False, description="Использовать share-правило в white mode")
    white_glare_patch_min_area: float = Field(default=0.00002, ge=0.0, le=1.0, description="Минимальная площадь патча в white mode")
    white_glare_patch_min_L_gain: float = Field(default=12, ge=0, le=255, description="Минимальный прирост L в white mode")
    white_glare_var_local_max: float = Field(default=5.0, ge=0.0, description="Максимальная дисперсия в white mode")
    
    # Black-mode
    black_median_L_max: int = Field(default=40, ge=0, le=255, description="Порог для black mode")
    black_IQR_L_max: int = Field(default=12, ge=0, le=255, description="Максимальная вариация L для black mode")
    black_shadow_use_share_rule: bool = Field(default=False, description="Использовать share-правило в black mode")
    black_shadow_patch_min_area: float = Field(default=0.00003, ge=0.0, le=1.0, description="Минимальная площадь патча в black mode")
    black_shadow_patch_min_L_drop: float = Field(default=12, ge=0, le=255, description="Минимальное падение L в black mode")
    black_shadow_var_local_max: float = Field(default=7.0, ge=0.0, description="Максимальная дисперсия в black mode")
    
    roi_min_area_ratio: float = Field(default=0.02, ge=0.0, le=1.0, description="Минимальная доля площади ROI для валидации (0-1)")


class OcclusionConfig(BaseSettings):
    """Thresholds and mask settings for clothing occlusion."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    valid_max: float = Field(default=0.02, ge=0.0, le=1.0, description="Максимальный процент перекрытий для Valid (0-1)")
    unsure_max: float = Field(default=0.05, ge=0.0, le=1.0, description="Максимальный процент перекрытий для Unsure (0-1)")
    valid_max_pct: float = Field(default=0.02, ge=0.0, le=1.0, description="Максимальный процент перекрытий для Valid (0-1)")
    invalid_min_pct: float = Field(default=0.03, ge=0.0, le=1.0, description="Минимальный процент перекрытий для Invalid (0-1)")
    min_component_area_ratio: float = Field(default=0.02, ge=0.0, le=1.0, description="Минимальная площадь компонента (0-1)")
    edge_ignore_ratio: float = Field(default=0.01, ge=0.0, le=1.0, description="Игнорирование краев (0-1)")
    
    @field_validator('valid_max', 'unsure_max', 'valid_max_pct', 'invalid_min_pct', 'min_component_area_ratio', 'edge_ignore_ratio')
    @classmethod
    def validate_ratio(cls, v):
        if not 0 <= v <= 1:
            raise ValueError('Ratio must be between 0 and 1')
        return v
    
    @field_validator('unsure_max')
    @classmethod
    def validate_unsure_greater_than_valid(cls, v, info):
        if 'valid_max' in info.data and v <= info.data['valid_max']:
            raise ValueError('unsure_max must be greater than valid_max')
        return v


class AnatomyConfig(BaseSettings):
    """Thresholds for pose, hands, and symmetry."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    min_pose_confidence: float = Field(default=0.7, ge=0.0, le=1.0, description="Минимальная уверенность позы (0-1)")
    min_symmetry_score: float = Field(default=0.6, ge=0.0, le=1.0, description="Минимальный балл симметрии (0-1)")
    max_hands_count: int = Field(default=2, ge=0, le=10, description="Максимальное количество рук (0-10)")
    min_hand_confidence: float = Field(default=0.7, ge=0.0, le=1.0, description="Минимальная уверенность детекции рук (0-1)")
    finger_anomaly_threshold: float = Field(default=0.3, ge=0.0, le=1.0, description="Порог для выявления аномалий пальцев (0-1)")
    strict: bool = Field(default=True, description="Строгая валидация анатомии")
    min_fingers_visible: int = Field(default=3, ge=0, le=10, description="Минимальное количество видимых пальцев")
    elbow_angle_min: int = Field(default=20, ge=0, le=180, description="Минимальный угол локтя в градусах")
    elbow_angle_max: int = Field(default=175, ge=0, le=180, description="Максимальный угол локтя в градусах")
    knee_angle_min: int = Field(default=15, ge=0, le=180, description="Минимальный угол колена в градусах")
    knee_angle_max: int = Field(default=175, ge=0, le=180, description="Максимальный угол колена в градусах")
    duplication_enabled: bool = Field(default=True, description="Включение проверки дублирования")
    
    @field_validator('min_pose_confidence', 'min_symmetry_score', 'min_hand_confidence', 'finger_anomaly_threshold')
    @classmethod
    def validate_confidence(cls, v):
        if not 0 <= v <= 1:
            raise ValueError('Confidence must be between 0 and 1')
        return v
    
    @field_validator('max_hands_count')
    @classmethod
    def validate_hands_count(cls, v):
        if not 0 <= v <= 10:
            raise ValueError('max_hands_count must be between 0 and 10')
        return v


class FeaturesConfig(BaseSettings):
    """Switches that enable validators and optional outputs."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    background_enabled: bool = Field(default=True, description="Включение валидации фона")
    contrast_enabled: bool = Field(default=True, description="Включение валидации контраста")
    glare_shadows_enabled: bool = Field(default=True, description="Включение валидации бликов и теней")
    occlusion_enabled: bool = Field(default=True, description="Включение валидации перекрытий")
    anatomy_enabled: bool = Field(default=True, description="Включение валидации анатомии")
    anatomy_strict: bool = Field(default=False, description="Строгий режим анатомической валидации")
    deep_enabled: bool = Field(default=False, description="Включение deep валидатора")
    vlm_enabled: bool = Field(default=False, description="Включение VLM валидатора")
    artifacts_enabled: bool = Field(default=False, description="Включение сохранения артефактов")


class PerformanceConfig(BaseSettings):
    """Limits for upload size, resizing, and processing time."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    max_file_size_mb: int = Field(default=16, ge=1, le=100, description="Максимальный размер файла в MB (1-100)")
    downscale_to: int = Field(default=1024, ge=256, le=4096, description="Даунскейл до размера (256-4096)")
    max_processing_time_ms: int = Field(default=300, ge=100, le=5000, description="Максимальное время обработки в мс (100-5000)")
    
    @field_validator('max_file_size_mb')
    @classmethod
    def validate_file_size(cls, v):
        if not 1 <= v <= 100:
            raise ValueError('max_file_size_mb must be between 1 and 100')
        return v
    
    @field_validator('downscale_to')
    @classmethod
    def validate_downscale(cls, v):
        if not 256 <= v <= 4096:
            raise ValueError('downscale_to must be between 256 and 4096')
        return v
    
    @field_validator('max_processing_time_ms')
    @classmethod
    def validate_processing_time(cls, v):
        if not 100 <= v <= 5000:
            raise ValueError('max_processing_time_ms must be between 100 and 5000')
        return v


class PresenceConfig(BaseSettings):
    """Thresholds for person coverage and pose detection."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    min_person_area_ratio: float = Field(default=0.08, ge=0.0, le=1.0, description="Минимальная доля площади человека (0-1)")
    unsure_person_area_ratio: float = Field(default=0.04, ge=0.0, le=1.0, description="Доля площади человека для Unsure (0-1)")
    min_pose_keypoints: int = Field(default=10, ge=0, le=33, description="Минимальное количество ключевых точек позы (0-33)")
    min_pose_confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="Минимальная уверенность позы (0-1)")
    
    @field_validator('min_person_area_ratio', 'unsure_person_area_ratio', 'min_pose_confidence')
    @classmethod
    def validate_ratio(cls, v):
        if not 0 <= v <= 1:
            raise ValueError('Ratio must be between 0 and 1')
        return v
    
    @field_validator('min_pose_keypoints')
    @classmethod
    def validate_keypoints(cls, v):
        if not 0 <= v <= 33:
            raise ValueError('min_pose_keypoints must be between 0 and 33')
        return v


class HandsInPocketConfig(BaseSettings):
    """Thresholds for hand placement and pocket zone detection."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    valid_max_pct: float = Field(default=0.20, ge=0.0, le=1.0, description="Максимальная доля рук в карманах для Valid (0-1)")
    invalid_min_pct: float = Field(default=0.40, ge=0.0, le=1.0, description="Минимальная доля рук в карманах для Invalid (0-1)")
    pocket_zone_width_ratio: float = Field(default=0.1, ge=0.0, le=1.0, description="Ширина зоны кармана относительно ширины изображения (0-1)")
    pocket_zone_height_ratio: float = Field(default=0.15, ge=0.0, le=1.0, description="Высота зоны кармана относительно высоты изображения (0-1)")
    pocket_zone_offset_ratio: float = Field(default=0.1, ge=0.0, le=1.0, description="Смещение зоны кармана вниз относительно запястья (0-1)")
    
    @field_validator('valid_max_pct', 'invalid_min_pct', 'pocket_zone_width_ratio', 'pocket_zone_height_ratio', 'pocket_zone_offset_ratio')
    @classmethod
    def validate_percentage(cls, v):
        if not 0 <= v <= 1:
            raise ValueError('Percentage must be between 0 and 1')
        return v


class MediaPipeConfig(BaseSettings):
    """Shared MediaPipe detection settings."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    segmentation_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Порог для сегментации (0-1)")
    visibility_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Порог видимости ключевых точек (0-1)")
    
    @field_validator('segmentation_threshold', 'visibility_threshold')
    @classmethod
    def validate_threshold(cls, v):
        if not 0 <= v <= 1:
            raise ValueError('Threshold must be between 0 and 1')
        return v


class CheapRulesConfig(BaseSettings):
    """Settings for the first stage of the validation cascade."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    presence: bool = Field(default=True, description="Включение валидации наличия человека")
    global_contrast: bool = Field(default=True, description="Включение глобальной валидации контраста")
    basic_glare_shadows: bool = Field(default=True, description="Включение базовой валидации бликов и теней")
    occlusion: bool = Field(default=True, description="Включение валидации перекрытий")


class LightAnatomyConfig(BaseSettings):
    """Settings for the lightweight anatomy stage."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    fingers_visible: bool = Field(default=True, description="Включение проверки видимости пальцев")
    joint_angles: bool = Field(default=True, description="Включение проверки углов суставов")
    duplicates: bool = Field(default=True, description="Включение проверки дубликатов конечностей")
    hands_in_pocket: bool = Field(default=True, description="Включение проверки рук в карманах")


class ExpensiveAnatomyConfig(BaseSettings):
    """Settings for the full anatomy stage."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    limb_proportions: bool = Field(default=False, description="Включение проверки пропорций конечностей")
    pose_yaw: bool = Field(default=False, description="Включение проверки ракурса/позы")
    detailed_symmetry: bool = Field(default=False, description="Включение детальной проверки симметрии")


class CascadeConfig(BaseSettings):
    """Stage order, critical rules, and early exit settings."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    stages: Dict[str, List[str]] = Field(
        default={
            "cheap_gates": ["presence", "background", "contrast", "glare_shadows", "occlusion"],
            "pose_based": ["anatomy"],
            "hands_based": ["hands_in_pocket"],
            "expensive": []
        },
        description="Этапы валидации и порядок выполнения"
    )
    
    validators: Dict[str, Dict[str, Any]] = Field(
        default={
            "presence": {"enabled": True, "early_exit_on_invalid": True},
            "background": {"enabled": True, "early_exit_on_invalid": True},
            "contrast": {"enabled": True, "early_exit_on_invalid": True},
            "glare_shadows": {"enabled": True, "early_exit_on_invalid": True},
            "occlusion": {"enabled": True, "early_exit_on_invalid": True},
            "anatomy": {"enabled": True, "early_exit_on_invalid": True},
            "hands_in_pocket": {"enabled": True, "early_exit_on_invalid": True}
        },
        description="Настройки валидаторов"
    )
    
    critical_validators: List[str] = Field(
        default=["presence", "contrast", "glare_shadows", "occlusion", "anatomy", "hands_in_pocket"],
        description="Критичные валидаторы для агрегации статусов"
    )
    
    @field_validator('critical_validators')
    @classmethod
    def validate_critical_validators(cls, v):
        if not isinstance(v, list):
            raise ValueError('critical_validators must be a list')
        valid_rules = ["presence", "background", "contrast", "glare_shadows", "occlusion", "anatomy", "hands_in_pocket"]
        for rule in v:
            if rule not in valid_rules:
                raise ValueError(f'Invalid validator: {rule}. Valid validators: {valid_rules}')
        return v


class AggregationConfig(BaseSettings):
    """Policy for combining individual verdicts."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    critical_rules: list[str] = Field(
        default=["presence", "contrast", "glare_shadows", "occlusion", "anatomy", "hands_in_pocket"], 
        description="Список критичных правил"
    )
    non_critical_rules: list[str] = Field(
        default=[], 
        description="Список некритичных правил"
    )
    
    @field_validator('critical_rules', 'non_critical_rules')
    @classmethod
    def validate_rules_lists(cls, v):
        if not isinstance(v, list):
            raise ValueError('Rules must be a list')
        valid_rules = ["presence", "contrast", "glare_shadows", "occlusion", "anatomy", "hands_in_pocket"]
        for rule in v:
            if rule not in valid_rules:
                raise ValueError(f'Invalid rule: {rule}. Valid rules: {valid_rules}')
        return v


class RuleWeightsConfig(BaseSettings):
    """Legacy rule weights used by the aggregation configuration."""
    
    model_config = ConfigDict(validate_assignment=True)
    
    critical_rules: list[str] = Field(
        default=["background", "occlusion"], 
        description="Список критичных правил"
    )
    non_critical_rules: list[str] = Field(
        default=["glare_shadows", "contrast"], 
        description="Список некритичных правил"
    )
    
    @field_validator('critical_rules', 'non_critical_rules')
    @classmethod
    def validate_rules_lists(cls, v):
        if not isinstance(v, list):
            raise ValueError('Rules must be a list')
        valid_rules = ["background", "contrast", "glare_shadows", "occlusion", "anatomy"]
        for rule in v:
            if rule not in valid_rules:
                raise ValueError(f'Invalid rule: {rule}. Valid rules: {valid_rules}')
        return v


class Config(BaseSettings):
    """Combine validator settings, service limits, and feature switches."""
    
    model_config = ConfigDict(env_prefix="VZ_", extra="ignore")
    
    host: str = Field(default="0.0.0.0", description="Host для сервера")
    port: int = Field(default=8002, ge=1024, le=65535, description="Порт для сервера (1024-65535)")
    log_level: str = Field(default="INFO", description="Уровень логирования")
    debug: bool = Field(default=False, description="Режим отладки (показывает traceback в ошибках)")
    hot_reload_enabled: bool = False

    _thresholds_contents: bytes | None = PrivateAttr(default=None)
    _overrides: Dict[str, Any] = PrivateAttr(default_factory=dict)
    
    background: BackgroundConfig = Field(default_factory=BackgroundConfig)
    contrast: ContrastConfig = Field(default_factory=ContrastConfig)
    glare_shadows: GlareShadowsConfig = Field(default_factory=GlareShadowsConfig)
    occlusion: OcclusionConfig = Field(default_factory=OcclusionConfig)
    anatomy: AnatomyConfig = Field(default_factory=AnatomyConfig)
    presence: PresenceConfig = Field(default_factory=PresenceConfig)
    hands_in_pocket: HandsInPocketConfig = Field(default_factory=HandsInPocketConfig)
    mediapipe: MediaPipeConfig = Field(default_factory=MediaPipeConfig)
    cheap_rules: CheapRulesConfig = Field(default_factory=CheapRulesConfig)
    light_anatomy: LightAnatomyConfig = Field(default_factory=LightAnatomyConfig)
    expensive_anatomy: ExpensiveAnatomyConfig = Field(default_factory=ExpensiveAnatomyConfig)
    cascade_config: CascadeConfig = Field(default_factory=CascadeConfig)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
    rule_weights: RuleWeightsConfig = Field(default_factory=RuleWeightsConfig)
    
    ruleset_version: str = Field(default="1.0.0", description="Версия набора правил")
    ruleset_checksum: str = Field(default="", description="Контрольная сумма набора правил")
    
    # Compatibility properties for callers that use flat settings.
    @property
    def downscale_to(self) -> int:
        return self.performance.downscale_to
    
    @downscale_to.setter
    def downscale_to(self, value: int):
        self.performance.downscale_to = value
    
    @property
    def max_file_size_mb(self) -> int:
        return self.performance.max_file_size_mb
    
    @max_file_size_mb.setter
    def max_file_size_mb(self, value: int):
        self.performance.max_file_size_mb = value
    
    @property
    def max_processing_time_ms(self) -> int:
        return self.performance.max_processing_time_ms
    
    @max_processing_time_ms.setter
    def max_processing_time_ms(self, value: int):
        self.performance.max_processing_time_ms = value
    
    @property
    def background_min_mean_L(self) -> float:
        return self.background.min_mean_L
    
    @background_min_mean_L.setter
    def background_min_mean_L(self, value: float):
        self.background.min_mean_L = value
    
    @property
    def background_max_var_L(self) -> float:
        return self.background.max_var_L
    
    @background_max_var_L.setter
    def background_max_var_L(self, value: float):
        self.background.max_var_L = value
    
    @property
    def contrast_delta_mu_L(self) -> float:
        return self.contrast.delta_mu_L
    
    @contrast_delta_mu_L.setter
    def contrast_delta_mu_L(self, value: float):
        self.contrast.delta_mu_L = value
    
    @property
    def glare_shadows_max_glare_pct(self) -> float:
        return self.glare_shadows.max_glare_pct
    
    @glare_shadows_max_glare_pct.setter
    def glare_shadows_max_glare_pct(self, value: float):
        self.glare_shadows.max_glare_pct = value
    
    @property
    def glare_shadows_max_shadow_pct(self) -> float:
        return self.glare_shadows.max_shadow_pct
    
    @glare_shadows_max_shadow_pct.setter
    def glare_shadows_max_shadow_pct(self, value: float):
        self.glare_shadows.max_shadow_pct = value
    
    @property
    def occlusion_valid_max(self) -> float:
        return self.occlusion.valid_max
    
    @occlusion_valid_max.setter
    def occlusion_valid_max(self, value: float):
        self.occlusion.valid_max = value
    
    @property
    def occlusion_unsure_max(self) -> float:
        return self.occlusion.unsure_max
    
    @occlusion_unsure_max.setter
    def occlusion_unsure_max(self, value: float):
        self.occlusion.unsure_max = value
    
    @property
    def occlusion_min_component_area_ratio(self) -> float:
        return self.occlusion.min_component_area_ratio
    
    @occlusion_min_component_area_ratio.setter
    def occlusion_min_component_area_ratio(self, value: float):
        self.occlusion.min_component_area_ratio = value
    
    @property
    def occlusion_edge_ignore_ratio(self) -> float:
        return self.occlusion.edge_ignore_ratio
    
    @occlusion_edge_ignore_ratio.setter
    def occlusion_edge_ignore_ratio(self, value: float):
        self.occlusion.edge_ignore_ratio = value
    
    @property
    def background_enabled(self) -> bool:
        return self.features.background_enabled
    
    @background_enabled.setter
    def background_enabled(self, value: bool):
        self.features.background_enabled = value
    
    @property
    def contrast_enabled(self) -> bool:
        return self.features.contrast_enabled
    
    @contrast_enabled.setter
    def contrast_enabled(self, value: bool):
        self.features.contrast_enabled = value
    
    @property
    def glare_shadows_enabled(self) -> bool:
        return self.features.glare_shadows_enabled
    
    @glare_shadows_enabled.setter
    def glare_shadows_enabled(self, value: bool):
        self.features.glare_shadows_enabled = value
    
    @property
    def occlusion_enabled(self) -> bool:
        return self.features.occlusion_enabled
    
    @occlusion_enabled.setter
    def occlusion_enabled(self, value: bool):
        self.features.occlusion_enabled = value
    
    @property
    def anatomy_enabled(self) -> bool:
        return self.features.anatomy_enabled
    
    @anatomy_enabled.setter
    def anatomy_enabled(self, value: bool):
        self.features.anatomy_enabled = value
    
    @property
    def anatomy_strict(self) -> bool:
        return self.features.anatomy_strict
    
    @anatomy_strict.setter
    def anatomy_strict(self, value: bool):
        self.features.anatomy_strict = value
    
    @property
    def anatomy_min_pose_confidence(self) -> float:
        return self.anatomy.min_pose_confidence
    
    @anatomy_min_pose_confidence.setter
    def anatomy_min_pose_confidence(self, value: float):
        self.anatomy.min_pose_confidence = value
    
    @property
    def anatomy_min_hand_confidence(self) -> float:
        return self.anatomy.min_hand_confidence
    
    @anatomy_min_hand_confidence.setter
    def anatomy_min_hand_confidence(self, value: float):
        self.anatomy.min_hand_confidence = value
    
    @property
    def artifacts_enabled(self) -> bool:
        return self.features.artifacts_enabled
    
    @artifacts_enabled.setter
    def artifacts_enabled(self, value: bool):
        self.features.artifacts_enabled = value
    
    def __init__(self, *, _thresholds_contents: bytes | None = None, **values):
        # Accept the legacy flat names alongside nested settings.
        flat_keys_mapping = {
            'downscale_to': ('performance', 'downscale_to'),
            'max_file_size_mb': ('performance', 'max_file_size_mb'),
            'max_processing_time_ms': ('performance', 'max_processing_time_ms'),
            'background_min_mean_L': ('background', 'min_mean_L'),
            'background_max_var_L': ('background', 'max_var_L'),
            'contrast_delta_mu_L': ('contrast', 'delta_mu_L'),
            'glare_shadows_max_glare_pct': ('glare_shadows', 'max_glare_pct'),
            'glare_shadows_max_shadow_pct': ('glare_shadows', 'max_shadow_pct'),
            'occlusion_valid_max': ('occlusion', 'valid_max'),
            'occlusion_unsure_max': ('occlusion', 'unsure_max'),
            'occlusion_min_component_area_ratio': ('occlusion', 'min_component_area_ratio'),
            'occlusion_edge_ignore_ratio': ('occlusion', 'edge_ignore_ratio'),
            'background_enabled': ('features', 'background_enabled'),
            'contrast_enabled': ('features', 'contrast_enabled'),
            'glare_shadows_enabled': ('features', 'glare_shadows_enabled'),
            'occlusion_enabled': ('features', 'occlusion_enabled'),
            'anatomy_enabled': ('features', 'anatomy_enabled'),
            'anatomy_strict': ('features', 'anatomy_strict'),
            'anatomy_min_pose_confidence': ('anatomy', 'min_pose_confidence'),
            'anatomy_min_hand_confidence': ('anatomy', 'min_hand_confidence'),
            'artifacts_enabled': ('features', 'artifacts_enabled')
        }
        
        nested_values = {}
        flat_values = {}
        
        for key, value in values.items():
            if key in flat_keys_mapping:
                section, field = flat_keys_mapping[key]
                if section not in nested_values:
                    nested_values[section] = {}
                nested_values[section][field] = value
            else:
                flat_values[key] = value
        
        all_values = {**flat_values}
        for section, section_values in nested_values.items():
            if section in all_values:
                all_values[section] = {**all_values[section], **section_values}
            else:
                all_values[section] = section_values
        
        # Use YAML as the base and let explicit settings override it.
        if _thresholds_contents is None:
            try:
                _thresholds_contents = THRESHOLDS_PATH.read_bytes()
            except FileNotFoundError:
                pass
        if _thresholds_contents is not None:
            yaml_config = yaml.safe_load(_thresholds_contents.decode("utf-8"))
            if not isinstance(yaml_config, dict):
                raise ValueError("Thresholds must be a YAML mapping")
            all_values = self._merge_yaml_with_values(yaml_config, all_values)

        super().__init__(**all_values)
        self._thresholds_contents = _thresholds_contents
        self._overrides = values

    @property
    def thresholds_contents(self) -> bytes | None:
        return self._thresholds_contents

    def with_reloaded_rules(self, contents: bytes) -> 'Config':
        """Validate one file snapshot and keep the startup-only settings."""
        candidate = Config(_thresholds_contents=contents, **self._overrides)
        rule_sections = (
            'background', 'contrast', 'glare_shadows', 'occlusion', 'anatomy',
            'presence', 'hands_in_pocket', 'cheap_rules', 'light_anatomy',
            'expensive_anatomy', 'cascade_config', 'aggregation', 'rule_weights',
        )
        rules = {section: getattr(candidate, section) for section in rule_sections}
        rules['features'] = candidate.features.model_copy(
            update={'artifacts_enabled': self.features.artifacts_enabled}
        )
        return self.model_copy(update=rules)

    def _merge_yaml_with_values(self, yaml_config: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
        """Overlay explicit values on YAML settings and resolve legacy keys."""
        merged = yaml_config.copy()
        
        for section in ('occlusion', 'features'):
            if section in merged and not isinstance(merged[section], dict):
                raise ValueError(f"{section} must be a mapping")

        if 'occlusion' in merged and 'bins' in merged['occlusion']:
            # Convert legacy occlusion bins into named cutoffs.
            bins = merged['occlusion']['bins']
            if not isinstance(bins, dict):
                raise ValueError("occlusion.bins must be a mapping")
            if 'valid' in bins and isinstance(bins['valid'], list) and len(bins['valid']) > 1:
                merged['occlusion']['valid_max'] = bins['valid'][1]
            if 'unsure' in bins and isinstance(bins['unsure'], list) and len(bins['unsure']) > 1:
                merged['occlusion']['unsure_max'] = bins['unsure'][1]
            del merged['occlusion']['bins']
        
        # Map legacy feature names to the current switches.
        if 'features' in merged:
            features_mapping = {
                'BACKGROUND_ENABLED': 'background_enabled',
                'CONTRAST_ENABLED': 'contrast_enabled',
                'GLARE_SHADOWS_ENABLED': 'glare_shadows_enabled',
                'OCCLUSION_ENABLED': 'occlusion_enabled',
                'ANATOMY_ENABLED': 'anatomy_enabled',
                'ANATOMY_STRICT': 'anatomy_strict',
                'DEEP_ENABLED': 'deep_enabled',
                'VLM_ENABLED': 'vlm_enabled',
                'ARTIFACTS_ENABLED': 'artifacts_enabled'
            }
            
            for old_key, new_key in features_mapping.items():
                if old_key in merged['features']:
                    merged['features'][new_key] = merged['features'][old_key]
                    del merged['features'][old_key]
        
        # Apply explicit overrides after normalizing YAML keys.
        for section, section_values in values.items():
            if section in merged and isinstance(merged[section], dict) and isinstance(section_values, dict):
                merged[section] = {**merged[section], **section_values}
            else:
                merged[section] = section_values
        
        return merged
    
    @classmethod
    def from_yaml(cls, yaml_config) -> 'Config':
        """Build a configuration from a YAML file or a mapping."""
        if isinstance(yaml_config, (str, Path)):
            with open(str(yaml_config), 'r', encoding='utf-8') as f:
                yaml_config = yaml.safe_load(f)
        
        config = cls()
        
        config._load_yaml_config(yaml_config)
        
        return config
    
    def _load_yaml_config(self, config: Dict[str, Any]):
        """Apply values from a parsed YAML mapping to the nested settings."""
        if 'background' in config:
            bg_data = config['background']
            self.background = BackgroundConfig(**bg_data)
        
        if 'contrast' in config:
            ct_data = config['contrast']
            self.contrast = ContrastConfig(**ct_data)
        
        if 'glare_shadows' in config:
            gs_data = config['glare_shadows']
            self.glare_shadows = GlareShadowsConfig(**gs_data)
        
        if 'occlusion' in config:
            occ_data = config['occlusion'].copy()
            # Accept legacy occlusion bins when applying a YAML mapping.
            if 'bins' in occ_data:
                bins = occ_data['bins']
                if 'valid' in bins and isinstance(bins['valid'], list) and len(bins['valid']) > 1:
                    occ_data['valid_max'] = bins['valid'][1]
                if 'unsure' in bins and isinstance(bins['unsure'], list) and len(bins['unsure']) > 1:
                    occ_data['unsure_max'] = bins['unsure'][1]
                del occ_data['bins']
            self.occlusion = OcclusionConfig(**occ_data)
        
        if 'anatomy' in config:
            anatomy_data = config['anatomy']
            self.anatomy = AnatomyConfig(**anatomy_data)
        
        if 'performance' in config:
            perf_data = config['performance']
            self.performance = PerformanceConfig(**perf_data)
        
        if 'features' in config:
            features_data = config['features']
            features_mapping = {
                'BACKGROUND_ENABLED': 'background_enabled',
                'CONTRAST_ENABLED': 'contrast_enabled',
                'GLARE_SHADOWS_ENABLED': 'glare_shadows_enabled',
                'OCCLUSION_ENABLED': 'occlusion_enabled',
                'ANATOMY_ENABLED': 'anatomy_enabled',
                'ANATOMY_STRICT': 'anatomy_strict',
                'DEEP_ENABLED': 'deep_enabled',
                'VLM_ENABLED': 'vlm_enabled',
                'ARTIFACTS_ENABLED': 'artifacts_enabled'
            }
            
            mapped_features = {}
            for old_key, new_key in features_mapping.items():
                if old_key in features_data:
                    mapped_features[new_key] = features_data[old_key]
            
            if mapped_features:
                self.features = FeaturesConfig(**mapped_features)
        
        if 'presence' in config:
            presence_data = config['presence']
            self.presence = PresenceConfig(**presence_data)
        
        if 'hands_in_pocket' in config:
            hands_data = config['hands_in_pocket']
            self.hands_in_pocket = HandsInPocketConfig(**hands_data)
        
        if 'mediapipe' in config:
            mediapipe_data = config['mediapipe']
            self.mediapipe = MediaPipeConfig(**mediapipe_data)
        
        if 'cheap_rules' in config:
            cheap_data = config['cheap_rules']
            self.cheap_rules = CheapRulesConfig(**cheap_data)
        
        if 'light_anatomy' in config:
            light_data = config['light_anatomy']
            self.light_anatomy = LightAnatomyConfig(**light_data)
        
        if 'expensive_anatomy' in config:
            expensive_data = config['expensive_anatomy']
            self.expensive_anatomy = ExpensiveAnatomyConfig(**expensive_data)
        
        if 'cascade_config' in config:
            cascade_data = config['cascade_config']
            self.cascade_config = CascadeConfig(**cascade_data)
        
        if 'aggregation' in config:
            agg_data = config['aggregation']
            self.aggregation = AggregationConfig(**agg_data)
        
        if 'rule_weights' in config:
            weights_data = config['rule_weights']
            self.rule_weights = RuleWeightsConfig(**weights_data)
    
    @field_validator('log_level')
    @classmethod
    def validate_log_level(cls, v):
        valid_levels = {'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'}
        if v.upper() not in valid_levels:
            raise ValueError(f'log_level must be one of {valid_levels}')
        return v.upper()
    
    @field_validator('port')
    @classmethod
    def validate_port(cls, v):
        if not 1024 <= v <= 65535:
            raise ValueError('port must be between 1024 and 65535')
        return v
    
    @field_validator('ruleset_version')
    @classmethod
    def validate_version(cls, v):
        parts = v.split('.')
        if len(parts) != 3:
            raise ValueError('ruleset_version must be in format X.Y.Z')
        for part in parts:
            if not part.isdigit():
                raise ValueError('All version parts must be numbers')
        return v
    
    def __eq__(self, other):
        """Compare the configured values."""
        if not isinstance(other, Config):
            return False
        return self.model_dump() == other.model_dump()
    
    def __hash__(self):
        """Hash the configured values."""
        def _make_hashable(obj):
            """Convert nested values into hashable equivalents."""
            if isinstance(obj, dict):
                return tuple(sorted((k, _make_hashable(v)) for k, v in obj.items()))
            elif isinstance(obj, list):
                return tuple(_make_hashable(item) for item in obj)
            else:
                return obj
        
        hash_data = []
        for field_name, field_value in self.model_dump().items():
            hash_data.append((field_name, _make_hashable(field_value)))
        return hash(tuple(sorted(hash_data)))
