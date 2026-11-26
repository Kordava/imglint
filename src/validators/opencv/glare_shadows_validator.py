"""Classify garment appearance, detect bright and dark patches, and score their coverage and shape."""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, Union
from ..base.base_validator import BaseValidator
from ..utils.validation_helpers import (
    guard_roi_or_unsure,
    create_unsure_response,
    handle_validation_exception
)
from ...image_context import ImageContext


class GlareShadowsValidator(BaseValidator):
    """Score bright and dark patches within the clothing region."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        import logging
        self.logger = logging.getLogger(__name__)
        
        gs_config = config.get('glare_shadows', {})
        
        self.glare_shadows_enabled = config.get('glare_shadows_enabled', True)
        
        # Glare verdict bands for the default garment mode.
        self.glare_valid_max = gs_config.get('glare_valid_max_share', 0.00010)
        self.glare_invalid_min = gs_config.get('glare_invalid_min_share', 0.00030)
        self.glare_patch_min_area = gs_config.get('glare_patch_min_area', 0.00005)
        self.glare_patch_min_L_gain = gs_config.get('glare_patch_min_L_gain', 8)
        self.glare_threshold_Y = gs_config.get('glare_threshold_Y', 250)
        self.glare_S_max = gs_config.get('glare_S_max', 35)
        self.glare_var_local_max = gs_config.get('glare_var_local_max', 6.0)
        self.glare_k_local = gs_config.get('glare_k_local', 5)
        
        # Shadow verdict bands for the default garment mode.
        self.shadow_valid_max = gs_config.get('shadow_valid_max_share', 0.00050)
        self.shadow_invalid_min = gs_config.get('shadow_invalid_min_share', 0.00080)
        self.shadow_patch_min_area = gs_config.get('shadow_patch_min_area', 0.00007)
        self.shadow_patch_min_L_drop = gs_config.get('shadow_patch_min_L_drop', 10)
        self.shadow_threshold_Y = gs_config.get('shadow_threshold_Y', 5)
        self.shadow_var_local_max = gs_config.get('shadow_var_local_max', 8.0)
        self.shadow_chroma_ratio_tau = gs_config.get('shadow_chroma_ratio_tau', 0.08)
        self.shadow_ring_px = gs_config.get('shadow_ring_px', 3)
        self.near_zero_shadow_share = gs_config.get('near_zero_shadow_share', 0.002)
        self.shadow_drop_local_strong = gs_config.get('shadow_drop_local_strong', 8.0)
        self.shadow_drop_local_weak = gs_config.get('shadow_drop_local_weak', 6.0)
        
        self.white_median_L_min = gs_config.get('white_median_L_min', 210)
        self.white_IQR_L_max = gs_config.get('white_IQR_L_max', 12)
        self.white_S_p75_max = gs_config.get('white_S_p75_max', 35)
        
        # An especially bright upper torso can use white-garment glare thresholds.
        self.glare_use_upper_roi = gs_config.get('glare_use_upper_roi', True)
        self.upper_white_median_min = gs_config.get('upper_white_median_min', 221)
        self.upper_white_p95_min = gs_config.get('upper_white_p95_min', 240)
        self.upper_white_iqr_min = gs_config.get('upper_white_iqr_min', 30)
        self.upper_white_edge_min = gs_config.get('upper_white_edge_min', 0.04)
        self.white_use_share_rule = gs_config.get('white_glare_use_share_rule', False)
        self.white_patch_min_area = gs_config.get('white_glare_patch_min_area', 0.00002)
        self.white_patch_min_L_gain = gs_config.get('white_glare_patch_min_L_gain', 12)
        self.white_var_local_max = gs_config.get('white_glare_var_local_max', 5.0)
        
        self.black_median_L_max = gs_config.get('black_median_L_max', 40)
        self.black_IQR_L_max = gs_config.get('black_IQR_L_max', 12)
        self.black_p05_max = gs_config.get('black_p05_max', 18)
        self.black_edge_density_thr = gs_config.get('black_edge_density_thr', 0.05)
        self.black_use_share_rule = gs_config.get('black_shadow_use_share_rule', False)
        self.black_patch_min_area = gs_config.get('black_shadow_patch_min_area', 0.00005)
        self.black_patch_min_L_drop = gs_config.get('black_shadow_patch_min_L_drop', 12)
        self.black_var_local_max = gs_config.get('black_shadow_var_local_max', 7.0)
        
        # Black textured mode
        self.black_textured_median_L_max = gs_config.get('black_textured_median_L_max', 50)
        self.black_textured_IQR_min = gs_config.get('black_textured_IQR_min', 20)
        self.black_textured_use_share_rule = gs_config.get('black_textured_shadow_use_share_rule', False)
        self.black_textured_patch_area_invalid = gs_config.get('black_textured_patch_min_area_invalid', 0.00008)
        self.black_textured_patch_area_unsure = gs_config.get('black_textured_patch_min_area_unsure', 0.00005)
        self.black_textured_L_drop_invalid = gs_config.get('black_textured_patch_min_L_drop_invalid', 14)
        self.black_textured_L_drop_unsure = gs_config.get('black_textured_patch_min_L_drop_unsure', 10)
        self.black_textured_var_local_max = gs_config.get('black_textured_var_local_max', 6.0)
        self.black_textured_compactness_min = gs_config.get('black_textured_compactness_min', 0.35)
        
        self.patch_require_two_factors = gs_config.get('patch_require_two_factors', True)
        self.glare_compactness_min = gs_config.get('glare_compactness_min', 0.40)
        self.glare_circularity_min = gs_config.get('glare_circularity_min', 0.50)
        self.glare_max_component_area_ignore = gs_config.get('glare_max_component_area_ignore', 0.02)
        self.glare_min_edge_density = gs_config.get('glare_min_edge_density', 0.020)
        
        self.glare_gain_local_strong = gs_config.get('glare_gain_local_strong', 12)
        self.glare_gain_local_weak = gs_config.get('glare_gain_local_weak', 7)
        # Accept both setting names for compatibility.
        self.glare_s_drop_strong = gs_config.get('glare_s_drop_strong', gs_config.get('glare_local_s_drop', 15))
        self.glare_s_drop_weak = gs_config.get('glare_s_drop_weak', gs_config.get('glare_local_s_drop_weak', 10))
        self.glare_tophat_strong = gs_config.get('glare_tophat_strong', 9)
        self.glare_tophat_weak = gs_config.get('glare_tophat_weak', 7)
        
        self.shadow_compactness_min = gs_config.get('shadow_compactness_min', 0.40)
        self.shadow_min_edge_density = gs_config.get('shadow_min_edge_density', 0.018)
        
        self.unsure_margin_factor = gs_config.get('unsure_margin_factor', 1.5)
        
        self.roi_min_area_ratio = gs_config.get('roi_min_area_ratio', 0.02)
    
    def debug_analyze(self, image: Union[np.ndarray, 'ImageContext']) -> Dict[str, Any]:
        """Return intermediate glare and shadow measurements for diagnosis."""
        try:
            if isinstance(image, ImageContext):
                ctx = image
                analysis_image = ctx.get_image()
            else:
                ctx = ImageContext(image)
                analysis_image = image
            
            self._last_rgb = analysis_image
            lab = cv2.cvtColor(analysis_image, cv2.COLOR_RGB2LAB)
            L = lab[:, :, 0]
            hsv = cv2.cvtColor(analysis_image, cv2.COLOR_RGB2HSV)
            S = hsv[:, :, 1]
            
            person_mask = ctx.get_mask('person')
            clothes_mask = self._get_clothes_mask(analysis_image, person_mask)
            
            roi_pixels = L[clothes_mask > 0]
            img_area = analysis_image.shape[0] * analysis_image.shape[1]
            roi_area_ratio = len(roi_pixels) / img_area if img_area > 0 else 0.0
            
            if len(roi_pixels) > 0:
                median_L = float(np.median(roi_pixels))
                p1_L = float(np.percentile(roi_pixels, 1))
                p5_L = float(np.percentile(roi_pixels, 5))
                p95_L = float(np.percentile(roi_pixels, 95))
                p99_L = float(np.percentile(roi_pixels, 99))
                p25_L = float(np.percentile(roi_pixels, 25))
                p75_L = float(np.percentile(roi_pixels, 75))
                IQR_L = p75_L - p25_L
            else:
                median_L = p1_L = p5_L = p95_L = p99_L = IQR_L = 0.0
            
            # Edge density ROI
            grad_x = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
            grad_mag = np.sqrt(grad_x**2 + grad_y**2)
            edge_mask = (grad_mag > 15) & (clothes_mask > 0)
            edge_density_roi = float(np.sum(edge_mask)) / max(len(roi_pixels), 1)
            
            garment_mode, mode_stats = self._detect_garment_mode(L, clothes_mask)
            is_upper_white = self._check_upper_white_override(L, person_mask)
            garment_mode_glare = 'white_textured' if is_upper_white else garment_mode
            
            glare_share, glare_metrics = self._detect_glare(analysis_image, L, S, clothes_mask, garment_mode_glare)
            shadow_share, shadow_metrics = self._detect_shadows(L, clothes_mask, garment_mode)
            
            # Check for cast shadows outside the clothing region.
            bg_mask = (person_mask == 0).astype(np.uint8)
            L_bg = L[bg_mask > 0]
            bg_castshadow_area = 0.0
            bg_edge_density = 0.0
            if len(L_bg) > 100:
                mean_bg = float(L_bg.mean())
                std_bg = float(L_bg.std())
                dark_bg = (L < (mean_bg - 2 * std_bg)) & (bg_mask > 0)
                bg_castshadow_area = float(np.sum(dark_bg)) / max(np.sum(bg_mask), 1)
                edge_mask_bg = (grad_mag > 15) & (bg_mask > 0)
                bg_edge_density = float(np.sum(edge_mask_bg)) / max(np.sum(bg_mask), 1)
            
            result = {
                # ROI
                "roi_area_ratio": roi_area_ratio,
                "median_L": median_L,
                "p1_L": p1_L,
                "p5_L": p5_L,
                "p95_L": p95_L,
                "p99_L": p99_L,
                "IQR_L": IQR_L,
                "edge_density_roi": edge_density_roi,
                "garment_mode": garment_mode,
                "garment_mode_glare": garment_mode_glare,
                "garment_mode_shadow": garment_mode,
                # Glare
                "glare_pct": glare_share * 100.0,
                "glare_share": glare_share,
                "glare_components": glare_metrics.get('glare_components', 0),
                "glare_max_area_pct": glare_metrics.get('max_component_area', 0.0) * 100.0,
                "glare_max_intensity": glare_metrics.get('max_intensity', 0.0),
                "p99_L_roi": glare_metrics.get('p99_L_roi', p99_L),
                "glare_gain_local_max": glare_metrics.get('max_gain_local', 0.0),
                "glare_s_drop_max": glare_metrics.get('max_s_drop', 0.0),
                "glare_tophat_ms_max": glare_metrics.get('tophat_ms_max', 0.0),
                "glare_th_comp_max": glare_metrics.get('max_th_comp', 0.0),
                "glare_max_compactness": glare_metrics.get('max_compactness', 0.0),
                "glare_max_circularity": glare_metrics.get('max_circularity', 0.0),
                "glare_max_edge_density": glare_metrics.get('max_edge_dense', 0.0),
                # Shadow
                "shadow_pct": shadow_share * 100.0,
                "shadow_share": shadow_share,
                "shadow_components": shadow_metrics.get('shadow_components', 0),
                "shadow_max_area_pct": shadow_metrics.get('max_component_area', 0.0) * 100.0,
                "shadow_min_intensity": shadow_metrics.get('min_intensity', 255.0),
                "p5_L_roi": shadow_metrics.get('p5_L_roi', p5_L),
                "shadow_drop_local_max": shadow_metrics.get('max_drop_local', 0.0),
                "shadow_chroma_dev_min": shadow_metrics.get('min_d_chroma', 1.0),
                "shadow_max_compactness": shadow_metrics.get('max_compactness', 0.0),
                "shadow_max_edge_density": shadow_metrics.get('max_edge_dense', 0.0),
                # Context
                "bg_castshadow_area": bg_castshadow_area,
                "bg_edge_density": bg_edge_density,
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in debug_analyze: {e}", exc_info=True)
            return {}
    
    def validate(self, image: Union[np.ndarray, 'ImageContext']) -> Tuple[str, Dict[str, Any]]:
        """Measure glare and shadow patches and apply the garment-specific rules."""
        try:
            if not self.glare_shadows_enabled:
                return "Valid", {
                    'glare_pct': 0.0,
                    'shadow_pct': 0.0,
                    'glare_heatmap_url': None,
                    'shadow_heatmap_url': None
                }

            with self._image_context(image) as ctx:
                analysis_image = ctx.get_image()
                self._last_rgb = analysis_image  # Keep RGB pixels for shadow chroma comparisons.
                lab = cv2.cvtColor(analysis_image, cv2.COLOR_RGB2LAB)
                L = lab[:, :, 0]
                hsv = cv2.cvtColor(analysis_image, cv2.COLOR_RGB2HSV)
                S = hsv[:, :, 1]

                person_mask = ctx.get_mask('person')

                clothes_mask = self._get_clothes_mask(analysis_image, person_mask)

                is_valid_roi, clothes_area_ratio = guard_roi_or_unsure(
                    clothes_mask,
                    self.roi_min_area_ratio,
                    "clothes ROI too small for glare/shadows validation",
                    self.logger
                )

                # A small clothing region gives too little evidence for a verdict.
                if not is_valid_roi:
                    return create_unsure_response(
                        f"clothes ROI area ratio {clothes_area_ratio:.4f} < {self.roi_min_area_ratio}",
                        glare_pct=0.0,
                        shadow_pct=0.0
                    )

                garment_mode, mode_stats = self._detect_garment_mode(L, clothes_mask)

                is_upper_white = self._check_upper_white_override(L, person_mask)
                garment_mode_glare = 'white_textured' if is_upper_white else garment_mode

                # Measure glare and shadow coverage as fractions of the clothing region.
                glare_share, glare_metrics = self._detect_glare(analysis_image, L, S, clothes_mask, garment_mode_glare)

                shadow_share, shadow_metrics = self._detect_shadows(L, clothes_mask, garment_mode)

                status = self._determine_status_with_patches(glare_share, shadow_share, glare_metrics, shadow_metrics, garment_mode_glare)

                roi_pixels = L[clothes_mask > 0]
                img_h, img_w = analysis_image.shape[:2]

                p95_L = np.percentile(roi_pixels, 95) if len(roi_pixels) > 0 else 0
                p1_L = np.percentile(roi_pixels, 1) if len(roi_pixels) > 0 else 0

                # ROI area ratio
                roi_area_ratio = np.sum(clothes_mask > 0) / (img_h * img_w)

                # Convert fractional coverage to percentages for reporting.
                metrics = {
                    'glare_pct': round(glare_share * 100.0, 3),
                    'shadow_pct': round(shadow_share * 100.0, 3),
                    'glare_components': glare_metrics.get('glare_components', 0),
                    'glare_max_area_pct': round(glare_metrics.get('max_component_area', 0.0) * 100.0, 4),
                    'glare_max_intensity': round(glare_metrics.get('max_intensity', 0.0), 2),
                    'p99_L_roi': round(glare_metrics.get('p99_L_roi', 255.0), 2),
                    't_hi_adaptive': glare_metrics.get('t_hi_adaptive', 250),
                    'shadow_components': shadow_metrics.get('shadow_components', 0),
                    'shadow_max_area_pct': round(shadow_metrics.get('max_component_area', 0.0) * 100.0, 4),
                    'shadow_min_intensity': round(shadow_metrics.get('min_intensity', 255.0), 2),
                    'shadow_max_compactness': round(shadow_metrics.get('max_compactness', 0.0), 3),
                    'p5_L_roi': round(shadow_metrics.get('p5_L_roi', 0.0), 2),
                    't_lo_adaptive': shadow_metrics.get('t_lo_adaptive', 5),
                    'shadow_components_detail': shadow_metrics.get('components', []),
                    'garment_mode': garment_mode,
                    'median_L': round(mode_stats.get('median_L', 0), 2),
                    'IQR_L': round(mode_stats.get('IQR_L', 0), 2),
                    'p95_L': round(p95_L, 2),
                    'p1_L': round(p1_L, 2),
                    'roi_area_ratio': round(roi_area_ratio, 4),
                    'glare_valid_max': self.glare_valid_max,
                    'glare_invalid_min': self.glare_invalid_min,
                    'shadow_valid_max': self.shadow_valid_max,
                    'shadow_invalid_min': self.shadow_invalid_min,
                    'share_rule_glare_on': garment_mode_glare not in ('white', 'white_flat', 'white_textured'),
                    'share_rule_shadow_on': garment_mode not in ('black_flat', 'black_textured'),
                    'edge_density': mode_stats.get('edge_density', 0)
                }

                return status, metrics

        except Exception as e:
            return handle_validation_exception(
                e, 
                "glare_shadows", 
                self.logger, 
                {'glare_pct': 0.0, 'shadow_pct': 0.0}
            )
    
    def _detect_glare(self, image: np.ndarray, L: np.ndarray, S: np.ndarray, 
                      clothes_mask: np.ndarray, garment_mode: str) -> tuple:
        """Filter bright, flat LAB patches using morphology and shape constraints."""
        roi_pixels = int(np.sum(clothes_mask > 0))
        if roi_pixels == 0:
            return 0.0, {'glare_components': 0, 'max_component_area': 0.0, 'max_intensity': 0.0}
        
        L_roi = L[clothes_mask > 0]
        p99_L = float(np.percentile(L_roi, 99)) if roi_pixels > 0 else 255.0
        
        if garment_mode in ('white_flat', 'white_textured'):
            t_hi = max(245, min(255, int(p99_L + 3)))
        else:
            base = self.glare_threshold_Y
            t_hi = max(base, min(int(p99_L + 1), base + 4))  # Cap the adaptive cutoff at four levels above the configured value.
        
        var_local = self._compute_local_variance(L, k=self.glare_k_local)
        
        bright = (L > t_hi)
        low_var = (var_local < self.glare_var_local_max)
        cand = bright & low_var & (clothes_mask > 0)
        
        # Use a lower alternate seed in default and black-garment modes.
        if garment_mode not in ('white_flat', 'white_textured'):
            alt_seed = (L > max(t_hi - 3, self.glare_threshold_Y - 2))
            cand = (cand | (alt_seed & (var_local < self.glare_var_local_max + 2))) & (clothes_mask > 0)
            # Filter bright, saturated fabric in the default mode.
            cand = cand & (S < self.glare_S_max)
        
        # Use a top-hat filter to suppress white-garment texture.
        tophat_mean = 0.0
        if garment_mode == 'white_textured':
            ys, xs = np.where(clothes_mask > 0)
            H_roi = 1 if ys.size == 0 else (ys.max() - ys.min() + 1)
            k = max(3, min(7, int(0.004 * H_roi)))
            
            L_smooth = cv2.bilateralFilter(L, d=0, sigmaColor=8, sigmaSpace=4)
            se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            tophat = cv2.morphologyEx(L_smooth, cv2.MORPH_TOPHAT, se)
            cand = cand & (tophat >= 9)
            tophat_mean = float(np.mean(tophat[cand])) if np.any(cand) else 0.0
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        glare_mask = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        
        glare_share = float(np.sum(glare_mask)) / max(roi_pixels, 1)
        
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(glare_mask, connectivity=8)
        
        max_component_area = 0.0
        max_mean_L = 0.0
        max_compact = 0.0
        max_circ = 0.0
        max_gain_local = 0.0
        max_s_drop = 0.0
        max_edge_dense = 0.0
        max_th_comp = 0.0
        tophat_ms_max = tophat_mean
        comp_feats = []
        
        if num_labels > 1:
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                area_share = area / roi_pixels
                cmask = (labels == i)
                mean_L = float(np.mean(L[cmask]))
                
                # Compactness (4πA/P²)
                cnts, _ = cv2.findContours(cmask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                comp = 0.0
                circ = 0.0
                edge_dense = 0.0
                if cnts and len(cnts[0]) > 0:
                    per = float(cv2.arcLength(cnts[0], True))
                    comp = (4.0 * np.pi * area) / max(per * per, 1e-6) if per > 0 else 0.0
                    edge_dense = per / max(area, 1.0)
                    
                    # Circularity (minor/major)
                    if len(cnts[0]) >= 5:
                        try:
                            (cx, cy), (MA, ma), angle = cv2.fitEllipse(cnts[0])
                            circ = float(min(MA, ma) / max(MA, ma, 1e-6))
                        except:
                            pass
                
                # Measure local lightness gain against a ring around the component.
                bbox_h = stats[i, cv2.CC_STAT_HEIGHT]
                bbox_w = stats[i, cv2.CC_STAT_WIDTH]
                k = max(5, min(15, int(0.02 * max(bbox_h, bbox_w))))
                ring = cv2.dilate(cmask.astype(np.uint8), np.ones((k, k), np.uint8), iterations=1)
                ring = ((ring > 0) & (cmask == 0) & (clothes_mask > 0)).astype(np.uint8)
                
                if np.sum(ring) == 0:
                    ring = cv2.morphologyEx(cmask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
                    ring = (ring > 0) & (clothes_mask > 0)
                
                if np.sum(ring) > 0:
                    p95_ring = float(np.percentile(L[ring > 0], 95))
                    S_ring = float(np.mean(S[ring > 0]))
                else:
                    p95_ring = p99_L  # fallback
                    S_ring = float(np.mean(S[clothes_mask > 0]))
                
                gain_local = float(mean_L - p95_ring)
                
                # Specular reflections tend to lower saturation.
                S_comp = float(np.mean(S[cmask]))
                s_drop = float(S_ring - S_comp)
                
                if garment_mode == 'white_textured' and np.any(tophat):
                    th_comp = float(np.mean(tophat[cmask])) if np.any(cmask) else 0.0
                else:
                    th_comp = float(np.std(L[cmask])) if np.any(cmask) else 0.0
                
                # Update diagnostic maxima before filtering components.
                max_component_area = max(max_component_area, area_share)
                max_mean_L = max(max_mean_L, mean_L)
                max_compact = max(max_compact, comp)
                max_circ = max(max_circ, circ)
                max_gain_local = max(max_gain_local, gain_local)
                max_s_drop = max(max_s_drop, s_drop)
                max_edge_dense = max(max_edge_dense, edge_dense)
                max_th_comp = max(max_th_comp, th_comp)
                
                # Large, smooth components do not count as weak or strong glare patches.
                if area_share >= 0.005 and edge_dense < self.glare_min_edge_density and th_comp < 6:
                    continue
                
                comp_feats.append((area_share, mean_L, comp, circ, edge_dense, gain_local, s_drop, th_comp))
        
        metrics = {
            'glare_components': max(0, num_labels - 1),
            'max_component_area': max_component_area,
            'max_intensity': max_mean_L,
            'p99_L_roi': p99_L,
            't_hi_adaptive': int(t_hi),
            'tophat_mean': tophat_mean,
            'tophat_ms_max': tophat_ms_max,
            'max_th_comp': max_th_comp,
            'max_compactness': max_compact,
            'max_circularity': max_circ,
            'max_gain_local': max_gain_local,
            'max_s_drop': max_s_drop,
            'max_edge_dense': max_edge_dense,
            'components': comp_feats[:10]
        }
        
        return glare_share, metrics
    
    def _mean_chroma_ratios(self, rgb_patch: np.ndarray) -> Tuple[float, float, float]:
        """Compute mean log ratios between color channels for a patch."""
        if rgb_patch.size == 0:
            return 0.0, 0.0, 0.0
        
        R = rgb_patch[..., 0].astype(np.float32) + 1.0
        G = rgb_patch[..., 1].astype(np.float32) + 1.0
        B = rgb_patch[..., 2].astype(np.float32) + 1.0
        
        rg = float(np.log(R / G).mean())
        gb = float(np.log(G / B).mean())
        rb = float(np.log(R / B).mean())
        
        return rg, gb, rb
    
    def _detect_shadows(self, L: np.ndarray, clothes_mask: np.ndarray, garment_mode: str) -> tuple:
        """Find dark, flat patches using adaptive lightness thresholds."""
        roi_pixels = int(np.sum(clothes_mask > 0))
        if roi_pixels == 0:
            return 0.0, {'shadow_components': 0, 'max_component_area': 0.0, 'min_intensity': 255.0}
        
        L_roi = L[clothes_mask > 0]
        p5_L = float(np.percentile(L_roi, 5)) if roi_pixels > 0 else 0.0
        
        if garment_mode in ('black_flat', 'black_textured'):
            t_lo = max(0, min(20, int(p5_L - 3)))
        else:
            t_lo = self.shadow_threshold_Y
        
        var_local = self._compute_local_variance(L, k=5)
        low_var = (var_local < self.shadow_var_local_max)
        
        # Seed shadow candidates from dark pixels with low local variance.
        dark = (L < t_lo)
        cand = dark & low_var & (clothes_mask > 0)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        shadow_mask = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        
        shadow_share = float(np.sum(shadow_mask)) / max(roi_pixels, 1)
        
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(shadow_mask, connectivity=8)
        
        max_component_area = 0.0
        min_mean_L = 255.0
        max_compact = 0.0
        max_drop_local = 0.0
        min_d_chroma = 1.0
        max_edge_dense = 0.0
        comp_feats = []
        
        rgb = self._last_rgb
        
        if num_labels > 1:
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                area_share = area / roi_pixels
                cmask = (labels == i).astype(np.uint8)
                mean_L = float(np.mean(L[cmask > 0]))
                
                cnts, _ = cv2.findContours(cmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                comp = 0.0
                edge_dense = 0.0
                if cnts and len(cnts[0]) > 0:
                    per = float(cv2.arcLength(cnts[0], True))
                    comp = (4.0 * np.pi * area) / max(per * per, 1e-6) if per > 0 else 0.0
                    edge_dense = per / max(area, 1.0)
                
                # Compare chroma inside the patch with chroma in a surrounding ring.
                bbox_h = stats[i, cv2.CC_STAT_HEIGHT]
                bbox_w = stats[i, cv2.CC_STAT_WIDTH]
                k = max(5, min(15, int(0.02 * max(bbox_h, bbox_w))))
                ring = cv2.dilate(cmask, np.ones((k, k), np.uint8), iterations=1)
                ring = ((ring > 0) & (cmask == 0) & (clothes_mask > 0)).astype(np.uint8)
                
                if np.sum(ring) == 0:
                    ring = cv2.morphologyEx(cmask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
                    ring = (ring > 0) & (clothes_mask > 0)
                
                d_chroma = 1.0
                chroma_invariant = False
                drop_local = 0.0
                
                if np.sum(cmask) > 0 and np.sum(ring) > 0:
                    rg_c, gb_c, rb_c = self._mean_chroma_ratios(rgb[cmask > 0])
                    rg_n, gb_n, rb_n = self._mean_chroma_ratios(rgb[ring > 0])
                    d_chroma = float(max(abs(rg_c - rg_n), abs(gb_c - gb_n), abs(rb_c - rb_n)))
                    chroma_invariant = (d_chroma <= self.shadow_chroma_ratio_tau)
                    
                    p10_ring = float(np.percentile(L[ring > 0], 10))
                    drop_local = float(p10_ring - mean_L)
                
                # Update diagnostic maxima before applying the texture filter.
                max_component_area = max(max_component_area, area_share)
                min_mean_L = min(min_mean_L, mean_L)
                max_compact = max(max_compact, comp)
                max_drop_local = max(max_drop_local, drop_local)
                min_d_chroma = min(min_d_chroma, d_chroma)
                max_edge_dense = max(max_edge_dense, edge_dense)
                
                # Exclude highly textured components to avoid flagging garment patterns.
                if edge_dense > 0.05 and not chroma_invariant:
                    continue
                
                comp_feats.append((area_share, mean_L, comp, edge_dense, d_chroma, chroma_invariant, drop_local))
        
        metrics = {
            'shadow_components': max(0, num_labels - 1),
            'max_component_area': max_component_area,
            'min_intensity': min_mean_L,
            'p5_L_roi': p5_L,
            'max_compactness': max_compact,
            't_lo_adaptive': int(t_lo),
            'max_drop_local': max_drop_local,
            'min_d_chroma': min_d_chroma,
            'max_edge_dense': max_edge_dense,
            'components': comp_feats[:10]
        }
        
        return shadow_share, metrics
    
    def _check_upper_white_override(self, L: np.ndarray, person_mask: np.ndarray) -> bool:
        """Check whether a light upper torso requires white-garment thresholds."""
        if not self.glare_use_upper_roi:
            return False
        
        h, w = person_mask.shape
        nonzero_rows = np.any(person_mask > 0, axis=1)
        if not np.any(nonzero_rows):
            return False
        
        top_row = np.where(nonzero_rows)[0][0]
        bottom_row = np.where(nonzero_rows)[0][-1]
        torso_height = bottom_row - top_row
        
        upper_bottom = int(top_row + torso_height * 0.33)
        upper_roi = person_mask.copy()
        upper_roi[upper_bottom:, :] = 0
        
        upper_pixels = np.sum(upper_roi > 0)
        if upper_pixels < 100:
            return False
        
        L_upper = L[upper_roi > 0]
        median_L = float(np.median(L_upper))
        p95_L = float(np.percentile(L_upper, 95))
        iqr_L = float(np.percentile(L_upper, 75) - np.percentile(L_upper, 25))
        
        L_crop = L.copy()
        L_crop[upper_roi == 0] = 0
        edges = cv2.Canny(L_crop.astype(np.uint8), 30, 90)
        edge_density = float(np.sum(edges > 0)) / max(upper_pixels, 1)
        
        is_white_upper = (median_L >= self.upper_white_median_min and
                         p95_L >= self.upper_white_p95_min and
                         iqr_L >= self.upper_white_iqr_min and
                         edge_density >= self.upper_white_edge_min)
        
        return is_white_upper
    
    def _detect_garment_mode(self, L: np.ndarray, roi_mask: np.ndarray) -> Tuple[str, Dict]:
        """Classify clothing using lightness, variation, and texture."""
        roi_pixels = L[roi_mask > 0]
        if len(roi_pixels) == 0:
            return 'normal', {'median_L': 0, 'IQR_L': 0, 'p95_L': 0, 'edge_density': 0}
        
        median_L = np.median(roi_pixels)
        p95_L = np.percentile(roi_pixels, 95)
        q25, q75 = np.percentile(roi_pixels, [25, 75])
        IQR_L = q75 - q25
        
        edge_density = self._compute_edge_density(L, roi_mask, grad_thr=15)
        
        stats = {
            'median_L': float(median_L),
            'p95_L': float(p95_L),
            'IQR_L': float(IQR_L),
            'q25_L': float(q25),
            'q75_L': float(q75),
            'edge_density': float(edge_density)
        }
        
        if median_L > 220 and p95_L > 240 and IQR_L <= 12 and edge_density < 0.04:
            return 'white_flat', stats
        
        if median_L > 220 and p95_L > 235 and (IQR_L > 30 or edge_density >= 0.04):
            return 'white_textured', stats
        
        p05_L = np.percentile(roi_pixels, 5)
        if median_L < 40 and IQR_L <= 12 and p05_L < 18 and edge_density < 0.05:
            return 'black_flat', stats
        
        if median_L < 50 and (IQR_L > 20 or edge_density >= 0.05):
            return 'black_textured', stats
        
        return 'normal', stats
    
    def _compute_edge_density(self, L: np.ndarray, roi_mask: np.ndarray, grad_thr: int = 15) -> float:
        """Measure the fraction of region pixels above a lightness-gradient threshold."""
        grad_x = cv2.Sobel(L, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(L, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        
        # Count region pixels with a lightness gradient above the threshold.
        roi_pixels = np.sum(roi_mask > 0)
        if roi_pixels == 0:
            return 0.0
        
        high_grad_pixels = np.sum((grad_mag > grad_thr) & (roi_mask > 0))
        return high_grad_pixels / roi_pixels
    
    def _compute_local_variance(self, gray: np.ndarray, k: int = 5) -> np.ndarray:
        """Compute local lightness variance in a square window."""
        gray_f = gray.astype(np.float32)
        
        mean = cv2.blur(gray_f, (k, k))
        
        # E[X^2]
        mean_sq = cv2.blur(gray_f ** 2, (k, k))
        
        # Var = E[X^2] - E[X]^2
        var = mean_sq - mean ** 2
        var = np.maximum(var, 0)  # Clamp small negative variances caused by rounding.
        
        return var
    
    def _determine_status_with_patches(self, glare_share: float, shadow_share: float, 
                                       glare_metrics: dict, shadow_metrics: dict, garment_mode: str = 'normal') -> str:
        """Apply coverage bands and patch rules for the detected garment mode."""
        if garment_mode in ('white', 'white_flat', 'white_textured'):
            # In white-garment mode, weigh patch evidence more heavily than glare coverage.
            use_glare_share = self.white_use_share_rule
            glare_patch_area = self.white_patch_min_area
            glare_L_gain = self.white_patch_min_L_gain
        else:
            use_glare_share = True
            glare_patch_area = self.glare_patch_min_area
            glare_L_gain = self.glare_patch_min_L_gain
        
        if garment_mode in ('black_flat', 'black_textured'):
            # In black-garment mode, weigh patch evidence more heavily than shadow coverage.
            use_shadow_share = self.black_use_share_rule if garment_mode == 'black_flat' else self.black_textured_use_share_rule
            
            if garment_mode == 'black_textured':
                shadow_patch_area = self.black_textured_patch_area_invalid
                shadow_L_drop = self.black_textured_L_drop_invalid
            else:
                shadow_patch_area = self.black_patch_min_area
                shadow_L_drop = self.black_patch_min_L_drop
        else:
            use_shadow_share = True
            shadow_patch_area = self.shadow_patch_min_area
            shadow_L_drop = self.shadow_patch_min_L_drop
        
        glare_invalid = False
        glare_unsure = False
        
        A_inv = max(glare_patch_area, self.glare_patch_min_area)
        G_inv = glare_L_gain
        A_uns = max(0.5 * A_inv, 0.00004)
        G_uns = max(0.6 * G_inv, 6)
        
        max_area = glare_metrics.get('max_component_area', 0.0)
        max_meanL = glare_metrics.get('max_intensity', 0.0)
        p99_L = glare_metrics.get('p99_L_roi', 255.0)
        th_mean = glare_metrics.get('tophat_mean', 0.0)
        max_comp = glare_metrics.get('max_compactness', 0.0)
        max_circ = glare_metrics.get('max_circularity', 0.0)
        
        max_edge_dense = 0.0
        max_gain_local = 0.0
        max_s_drop = 0.0
        max_th_comp = 0.0
        for a, mL, comp, circ, edge_d, gain_loc, s_drop, th_comp in glare_metrics.get('components', []):
            max_edge_dense = max(max_edge_dense, edge_d)
            max_gain_local = max(max_gain_local, gain_loc)
            max_s_drop = max(max_s_drop, s_drop)
            max_th_comp = max(max_th_comp, th_comp)
        
        if max_area > self.glare_max_component_area_ignore and (
            max_comp < self.glare_compactness_min or max_edge_dense < self.glare_min_edge_density
        ):
            max_area = 0.0
        
        # Very small patches need stronger evidence to count as glare.
        small_comp = (max_area < 0.001)  # 0.1% ROI
        need_and = small_comp
        
        gain_ok = (max_meanL - p99_L) >= G_inv
        gain_local_ok = max_gain_local >= self.glare_gain_local_strong
        s_drop_ok = max_s_drop >= self.glare_s_drop_strong
        tophat_ok = max_th_comp >= self.glare_tophat_strong
        
        shape_ok = (max_comp >= self.glare_compactness_min and
                    max_circ >= self.glare_circularity_min and
                    max_edge_dense >= self.glare_min_edge_density)
        
        if need_and:
            # For a small patch, combine lightness gain with top-hat response or saturation drop.
            strong = (max_area >= A_inv) and gain_ok and (tophat_ok or s_drop_ok) and shape_ok
        else:
            strong = (max_area >= A_inv) and (gain_ok or gain_local_ok or s_drop_ok or tophat_ok) and shape_ok
        
        comp_list = glare_metrics.get('components', [])
        weak_hits = 0
        for a, mL, comp, circ, edge_d, gain_loc, s_drop, th_comp in comp_list:
            if (a >= A_uns) and ((mL - p99_L) >= G_uns or 
                                 gain_loc >= self.glare_gain_local_weak or 
                                 s_drop >= self.glare_s_drop_weak or 
                                 th_comp >= self.glare_tophat_weak):
                weak_hits += 1
        
        if garment_mode not in ('white_flat', 'white_textured'):
            if (max_area < self.glare_max_component_area_ignore) and (max_edge_dense < self.glare_min_edge_density):
                strong = False
                weak_hits = max(0, weak_hits - 1)
        
        pure_share_only = (use_glare_share and glare_share >= self.glare_invalid_min
                          and not strong and weak_hits == 0)
        
        pure_share_smooth = (max_edge_dense < self.glare_min_edge_density or th_mean < 6)
        
        if pure_share_only and pure_share_smooth:
            # Coverage alone can yield Unsure for a smooth patch.
            glare_invalid = False
            glare_unsure = True
        else:
            if strong:
                glare_invalid = True
            elif weak_hits >= 2 and self.patch_require_two_factors:
                glare_invalid = True
            elif weak_hits >= 1 and glare_share >= 0.002:
                glare_invalid = True
            elif weak_hits == 1:
                glare_unsure = True
        
        shadow_invalid = False
        shadow_unsure = False
        
        if use_shadow_share and shadow_share >= self.shadow_invalid_min:
            shadow_invalid = True
        else:
            A_inv = max(shadow_patch_area, self.shadow_patch_min_area)
            D_inv = shadow_L_drop
            A_uns = max(0.5 * A_inv, 0.00005)
            D_uns = max(0.6 * D_inv, 8)
            
            max_area = shadow_metrics.get('max_component_area', 0.0)
            min_meanL = shadow_metrics.get('min_intensity', 255.0)
            p5_L = shadow_metrics.get('p5_L_roi', 0.0)
            max_comp = shadow_metrics.get('max_compactness', 0.0)
            
            comp_list = shadow_metrics.get('components', [])
            strong = False
            weak_hits = 0
            
            # Escalation based on patches requires a detected component.
            if len(comp_list) == 0:
                strong = False
                weak_hits = 0
            
            for a, mL, comp, edge_d, d_chr, chr_ok, drop_loc in comp_list:
                if (a >= A_inv and 
                    (drop_loc >= self.shadow_drop_local_strong or (p5_L - mL) >= D_inv) and 
                    comp >= self.shadow_compactness_min and
                    edge_d >= self.shadow_min_edge_density and
                    chr_ok):
                    strong = True
                    break
                
                if (a >= A_uns) and (drop_loc >= self.shadow_drop_local_weak or (p5_L - mL) >= D_uns) and chr_ok:
                    weak_hits += 1
            
            # Near-zero shadow coverage requires stronger local evidence.
            near_zero = (shadow_share < self.near_zero_shadow_share)
            if near_zero:
                if strong:
                    shadow_invalid = True
                elif weak_hits >= 1:
                    shadow_unsure = True
            else:
                if strong:
                    shadow_invalid = True
                elif weak_hits >= 2 and self.patch_require_two_factors:
                    shadow_invalid = True
                elif weak_hits >= 1 and shadow_share >= 0.02 and use_shadow_share:
                    shadow_invalid = True
                elif weak_hits == 1:
                    shadow_unsure = True
        
        if glare_invalid or shadow_invalid:
            return "Invalid"
        
        margin = self.unsure_margin_factor
        
        share_trigger_unsure = False
        if use_glare_share and self.glare_valid_max > 0:
            share_trigger_unsure = share_trigger_unsure or (glare_share > self.glare_valid_max * margin)
        if use_shadow_share and self.shadow_valid_max > 0:
            share_trigger_unsure = share_trigger_unsure or (shadow_share > self.shadow_valid_max * margin)
        
        if glare_unsure or shadow_unsure or share_trigger_unsure:
            return "Unsure"
        
        return "Valid"
    
    def _get_clothes_mask(self, image: np.ndarray, segmentation_mask: np.ndarray = None) -> np.ndarray:
        """Return a clothing mask suitable for region analysis."""
        if segmentation_mask is not None:
            person_mask = (segmentation_mask > 128).astype(np.uint8) * 255
            
            # Trim background bleed at the person-mask boundary with a distance transform.
            dist_transform = cv2.distanceTransform(person_mask, cv2.DIST_L2, 5)
            
            h, w = person_mask.shape
            contours, _ = cv2.findContours(person_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) > 0:
                largest_contour = max(contours, key=cv2.contourArea)
                x, y, w_bbox, h_bbox = cv2.boundingRect(largest_contour)
                H_person = h_bbox
                
                alpha = 0.003
                min_dist = alpha * H_person
                interior_mask = (dist_transform > min_dist).astype(np.uint8) * 255
                
                # Trim the bottom seven percent of the bounding box to exclude the floor.
                floor_cutoff_y = y + int(h_bbox * 0.93)
                floor_mask = np.ones_like(person_mask) * 255
                floor_mask[floor_cutoff_y:, :] = 0
                
                clothes_mask = cv2.bitwise_and(interior_mask, floor_mask)
                
                kernel_size = max(3, int(0.003 * H_person))
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
                clothes_mask = cv2.erode(clothes_mask, kernel, iterations=1)
            else:
                # Use a simple erosion if a person contour is unavailable.
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                clothes_mask = cv2.erode(person_mask, kernel, iterations=1)
            
        else:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            lower_clothes = np.array([0, 30, 30])
            upper_clothes = np.array([180, 255, 200])
            clothes_mask = cv2.inRange(hsv, lower_clothes, upper_clothes)
            
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            clothes_mask = cv2.morphologyEx(clothes_mask, cv2.MORPH_CLOSE, kernel)
            clothes_mask = cv2.morphologyEx(clothes_mask, cv2.MORPH_OPEN, kernel)
        
        return clothes_mask
