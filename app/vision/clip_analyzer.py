from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.ndimage import uniform_filter

from app.core.config import settings

_logger = logging.getLogger(__name__)
_singleton_lock = threading.Lock()
_singleton_instance: CLIPDamageAnalyzer | None = None

# Exact 5 primary zero-shot prompts required by IGNITE 2026 Problem Statement 4
CLIP_PROMPTS: list[tuple[str, str, float]] = [
    (
        "Structural Collapse",
        "Severe structural building collapse, rubble, and destroyed roofs",
        96.0,
    ),
    (
        "Flooded",
        "Severe urban flooding, submerged streets, and muddy floodwater",
        78.0,
    ),
    (
        "Minor Damage",
        "Moderate wind damage, fallen trees, and partially damaged infrastructure",
        46.0,
    ),
    (
        "Cloud Occluded",
        "Dense white clouds, fog, or smoke obscuring the ground from satellite view",
        50.0,
    ),
    (
        "Intact",
        "Intact undamaged buildings, clear dry roads, and normal terrain",
        6.0,
    ),
]

# Aerial-domain prompt ensembling complements the 5 exact primary prompts to reduce
# known CLIP ViT-B/32 negation bias on overhead nadir satellite views.
_AERIAL_ENSEMBLE_EXTRA: dict[str, list[str]] = {
    "Structural Collapse": [
        "top-down aerial satellite photo of earthquake rubble, collapsed ruins, and shattered concrete",
    ],
    "Flooded": [
        "top-down aerial satellite photo of flooded neighborhood streets submerged under muddy brown water",
    ],
    "Minor Damage": [
        "top-down aerial satellite photo of fallen trees across streets and blue tarps on slightly damaged roofs",
    ],
    "Cloud Occluded": [
        "top-down weather satellite image covered by thick dense white clouds obscuring the ground",
    ],
    "Intact": [
        "clear sunny top-down satellite photo of a clean undamaged residential neighborhood with dry streets",
    ],
}

CLASS_LABELS: list[str] = [p[0] for p in CLIP_PROMPTS]
DAMAGE_ANCHOR_SCORES: dict[str, float] = {p[0]: p[2] for p in CLIP_PROMPTS}


def _apply_turbo_colormap(norm_map: np.ndarray) -> np.ndarray:
    """Map [0, 1] float array to RGB uint8 using a high-contrast tactical heatmap."""
    x = np.clip(norm_map, 0.0, 1.0)
    xp = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    r = np.interp(x, xp, [16, 20, 234, 249, 220])
    g = np.interp(x, xp, [32, 184, 197, 115, 38])
    b = np.interp(x, xp, [64, 196, 62, 22, 38])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def generate_change_heatmap(
    pre_image_path: str | Path,
    post_image: Image.Image,
    output_path: str | Path,
    patch_size: int = 16,
) -> tuple[str | None, float]:
    """Compute a real pre-vs-post normalized patch-difference heatmap overlay PNG.

    Returns (saved_path_str, mean_change_intensity_0_1).
    """
    pre_path = Path(pre_image_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    post_rgb = post_image.convert("RGB")
    target_size = (256, 256)
    post_arr = (
        np.asarray(post_rgb.resize(target_size, Image.Resampling.BILINEAR), dtype=np.float32)
        / 255.0
    )

    if not pre_path.exists():
        gray = np.mean(post_arr, axis=2)
        local_mean = uniform_filter(gray, size=patch_size)
        anomaly = np.abs(gray - local_mean)
        p98 = float(np.percentile(anomaly, 98))
        norm = np.clip(anomaly / max(p98, 1e-4), 0.0, 1.0)
        heat_rgb = _apply_turbo_colormap(norm)
        blended = (0.48 * (post_arr * 255.0) + 0.52 * heat_rgb.astype(np.float32)).astype(np.uint8)
        Image.fromarray(blended).save(out_path, format="PNG")
        return str(out_path), round(float(np.mean(norm)), 4)

    pre_rgb = Image.open(pre_path).convert("RGB")
    pre_arr = (
        np.asarray(pre_rgb.resize(target_size, Image.Resampling.BILINEAR), dtype=np.float32)
        / 255.0
    )

    rgb_diff = np.linalg.norm(post_arr - pre_arr, axis=2) / np.sqrt(3.0)
    pre_gray = np.mean(pre_arr, axis=2)
    post_gray = np.mean(post_arr, axis=2)
    pre_patch_mean = uniform_filter(pre_gray, size=patch_size)
    post_patch_mean = uniform_filter(post_gray, size=patch_size)
    patch_diff = np.abs(post_patch_mean - pre_patch_mean)

    pre_var = np.maximum(uniform_filter(pre_gray ** 2, size=patch_size) - pre_patch_mean ** 2, 0.0)
    post_var = np.maximum(uniform_filter(post_gray ** 2, size=patch_size) - post_patch_mean ** 2, 0.0)
    var_diff = np.abs(np.sqrt(post_var) - np.sqrt(pre_var))

    combined = 0.50 * rgb_diff + 0.30 * patch_diff + 0.20 * var_diff
    smoothed = gaussian_filter(combined, sigma=2.2)

    abs_norm = np.clip(smoothed / 0.30, 0.0, 1.0)
    p95 = float(np.percentile(smoothed, 95))
    rel_norm = np.clip(smoothed / max(p95, 0.14), 0.0, 1.0)
    norm = np.clip(0.65 * abs_norm + 0.35 * rel_norm, 0.0, 1.0)
    norm = np.where(norm < 0.06, 0.0, norm)
    mean_change = float(np.mean(abs_norm))

    heat_rgb = _apply_turbo_colormap(norm)
    alpha = (0.14 + 0.66 * norm)[..., np.newaxis]
    blended = ((1.0 - alpha) * (post_arr * 255.0) + alpha * heat_rgb.astype(np.float32)).astype(
        np.uint8
    )
    Image.fromarray(blended).save(out_path, format="PNG")
    return str(out_path), round(mean_change, 4)


class CLIPDamageAnalyzer:
    """Genuine zero-shot vision damage analyzer powered by openai/clip-vit-base-patch32.

    Evaluates each tile against the 5 exact disaster damage prompts (with
    lightweight aerial prompt ensembling) and incorporates real pre-vs-post
    CLIP embedding cosine change when a pre-disaster baseline tile is present.
    """

    def __init__(self, load_immediately: bool = True) -> None:
        self._model_name = settings.CLIP_MODEL_NAME
        self._model: Any = None
        self._processor: Any = None
        self._text_features: Any = None
        self._pre_emb_cache: dict[str, Any] = {}
        self._load_lock = threading.Lock()
        self._loaded = False

        if load_immediately:
            self.load()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None and self._processor is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        with self._load_lock:
            if self.is_loaded:
                return
            import torch
            from transformers import CLIPModel
            from transformers import CLIPProcessor

            _logger.info("Loading CLIP model %s on CPU...", self._model_name)
            processor = CLIPProcessor.from_pretrained(self._model_name, local_files_only=True)
            model = CLIPModel.from_pretrained(self._model_name, local_files_only=True)
            model.eval()

            # Precompute normalized text embeddings (primary prompt + aerial ensemble)
            class_embs = []
            with torch.no_grad():
                for label, primary_prompt, _anchor in CLIP_PROMPTS:
                    prompts_for_cls = [primary_prompt] + _AERIAL_ENSEMBLE_EXTRA.get(label, [])
                    text_inputs = processor(
                        text=prompts_for_cls, return_tensors="pt", padding=True, truncation=True
                    )
                    text_out = model.get_text_features(**text_inputs)
                    t = text_out.pooler_output if hasattr(text_out, "pooler_output") else text_out
                    t = t / t.norm(p=2, dim=-1, keepdim=True)
                    # Weight primary exact prompt 70% + aerial disambiguation 30%
                    if t.shape[0] > 1:
                        combined = 0.70 * t[0] + 0.30 * t[1:].mean(dim=0)
                    else:
                        combined = t[0]
                    combined = combined / combined.norm(p=2, dim=-1)
                    class_embs.append(combined)

            self._processor = processor
            self._model = model
            self._text_features = torch.stack(class_embs)
            self._loaded = True
            _logger.info("CLIP model %s loaded and 5 class prompt embeddings cached", self._model_name)

    def _encode_image(self, image: Image.Image) -> Any:
        import torch

        self.load()
        rgb = image.convert("RGB")
        with torch.no_grad():
            img_inputs = self._processor(images=rgb, return_tensors="pt")
            img_out = self._model.get_image_features(**img_inputs)
            feat = img_out.pooler_output if hasattr(img_out, "pooler_output") else img_out
            feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
        return feat[0]

    def _encode_pre_cached(self, pre_image_path: str | Path) -> Any | None:
        key = str(pre_image_path)
        if key in self._pre_emb_cache:
            return self._pre_emb_cache[key]
        p = Path(pre_image_path)
        if not p.exists():
            return None
        with Image.open(p) as im:
            feat = self._encode_image(im)
        self._pre_emb_cache[key] = feat
        return feat

    def _compute_probs(
        self,
        post_image: Image.Image,
        pre_image_path: str | Path | None = None,
    ) -> tuple[dict[str, float], float | None]:
        import torch

        self.load()
        post_feat = self._encode_image(post_image)
        with torch.no_grad():
            logit_scale = self._model.logit_scale.exp().clamp(max=100.0)
            logits = (logit_scale * (post_feat @ self._text_features.T)).cpu().numpy().astype(np.float64)

        clip_change_dist: float | None = None
        if pre_image_path is not None:
            pre_feat = self._encode_pre_cached(pre_image_path)
            if pre_feat is not None:
                cos_sim = float((post_feat * pre_feat).sum().item())
                clip_change_dist = float(np.clip(1.0 - cos_sim, 0.0, 1.0))
                # Hand-set pre/post logit adjustment:
                # When post-disaster CLIP embedding shifts markedly away from pre-disaster baseline
                # (and clouds aren't the reason), reduce the "Intact" log-odds proportionally so
                # CLIP's known negation overlap ("undamaged buildings" vs "destroyed buildings")
                # cannot override genuine semantic change detected by ViT itself.
                pre_probs = np.exp(logits - np.max(logits))
                pre_probs = pre_probs / np.sum(pre_probs)
                cloud_raw = float(pre_probs[CLASS_LABELS.index("Cloud Occluded")])
                if cloud_raw < 0.40 and clip_change_dist > 0.16:
                    intact_idx = CLASS_LABELS.index("Intact")
                    collapse_idx = CLASS_LABELS.index("Structural Collapse")
                    penalty = min(3.4, (clip_change_dist - 0.14) * 14.0)
                    logits[intact_idx] -= penalty
                    # Mild boost to structural collapse when semantic shift is very large (>0.25)
                    if clip_change_dist > 0.25:
                        logits[collapse_idx] += min(1.8, (clip_change_dist - 0.25) * 12.0)

        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        return (
            {CLASS_LABELS[i]: float(probs[i]) for i in range(len(CLASS_LABELS))},
            clip_change_dist,
        )

    @staticmethod
    def _estimate_visual_haze(image: Image.Image) -> float:
        arr = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
        brightness = np.mean(arr, axis=2)
        sat = np.max(arr, axis=2) - np.min(arr, axis=2)
        return float(np.mean((brightness > 0.72) & (sat < 0.16)))

    def _score_from_probs(
        self,
        class_probs: dict[str, float],
        haze_fraction: float,
        change_intensity: float | None = None,
        clip_change_dist: float | None = None,
    ) -> dict[str, Any]:
        cloud_occlusion_prob = float(np.clip(class_probs.get("Cloud Occluded", 0.0), 0.0, 1.0))

        clear_keys = ["Structural Collapse", "Flooded", "Minor Damage", "Intact"]
        clear_mass = sum(class_probs[k] for k in clear_keys)
        if clear_mass > 1e-6:
            clear_probs = {k: class_probs[k] / clear_mass for k in clear_keys}
        else:
            clear_probs = {k: 0.25 for k in clear_keys}

        s_img_raw = sum(clear_probs[k] * DAMAGE_ANCHOR_SCORES[k] for k in clear_keys)

        # Blend lightly with pre-vs-post CLIP embedding shift on clear-sky tiles
        if clip_change_dist is not None and cloud_occlusion_prob < 0.45:
            sem_change_score = float(np.clip((clip_change_dist - 0.03) / 0.30 * 100.0, 0.0, 100.0))
            s_img = 0.80 * s_img_raw + 0.20 * sem_change_score
        else:
            s_img = s_img_raw
        s_img = float(np.clip(s_img, 0.0, 100.0))

        # Visual confidence C_img (0-1) from inverse Shannon entropy penalized by cloud occlusion
        p_vec = np.array([max(class_probs[k], 1e-9) for k in CLASS_LABELS], dtype=np.float64)
        p_vec = p_vec / np.sum(p_vec)
        entropy = -float(np.sum(p_vec * np.log(p_vec)))
        max_entropy = float(np.log(len(CLASS_LABELS)))
        inv_entropy = float(np.clip(1.0 - entropy / max(max_entropy, 1e-9), 0.0, 1.0))
        base_conf = float(np.clip(0.38 + 0.62 * inv_entropy, 0.20, 0.96))
        cloud_penalty = float(np.clip(1.0 - 0.82 * cloud_occlusion_prob, 0.08, 1.0))
        c_img = float(np.clip(base_conf * cloud_penalty, 0.05, 0.96))

        top_class = max(class_probs.items(), key=lambda kv: kv[1])[0]
        damage_class = "Cloud Occluded" if cloud_occlusion_prob > 0.45 else top_class

        return {
            "S_img": round(s_img, 2),
            "C_img": round(c_img, 3),
            "cloud_occlusion_prob": round(cloud_occlusion_prob, 3),
            "haze_fraction": round(haze_fraction, 3),
            "clip_change_distance": round(clip_change_dist, 4) if clip_change_dist is not None else None,
            "damage_class": damage_class,
            "class_probs": {k: round(v, 4) for k, v in class_probs.items()},
            "inverse_entropy": round(inv_entropy, 3),
            "model": self._model_name,
        }

    def analyze_tile(
        self,
        post_image_path: str | Path,
        pre_image_path: str | Path | None = None,
        scenario_id: str = "default",
        zone_id: str = "zone",
        save_heatmap: bool = True,
    ) -> dict[str, Any]:
        post_path = Path(post_image_path)
        if not post_path.exists():
            return {
                "tile_available": False,
                "S_img": 0.0,
                "C_img": 0.0,
                "cloud_occlusion_prob": 0.0,
                "damage_class": "Missing Tile",
                "class_probs": {k: 0.0 for k in CLASS_LABELS},
                "heatmap_path": None,
                "change_intensity": 0.0,
                "model": self._model_name,
            }

        with Image.open(post_path) as img:
            post_img = img.convert("RGB")

        heatmap_path: str | None = None
        change_intensity: float | None = None
        if save_heatmap:
            out_path = Path(settings.HEATMAPS_DIR) / f"{scenario_id}_{zone_id}.png"
            pre_ref = pre_image_path if pre_image_path is not None else Path("__none__")
            heatmap_path, change_intensity = generate_change_heatmap(
                pre_image_path=pre_ref,
                post_image=post_img,
                output_path=out_path,
            )

        class_probs, clip_change_dist = self._compute_probs(post_img, pre_image_path)
        haze_fraction = self._estimate_visual_haze(post_img)
        result = self._score_from_probs(class_probs, haze_fraction, change_intensity, clip_change_dist)
        result["tile_available"] = True
        result["heatmap_path"] = heatmap_path
        result["change_intensity"] = change_intensity
        return result

    def analyze_pil_image(
        self,
        post_image: Image.Image,
        pre_image_path: str | Path | None = None,
        heatmap_output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        post_img = post_image.convert("RGB")
        heatmap_path: str | None = None
        change_intensity: float | None = None
        if heatmap_output_path is not None:
            pre_ref = pre_image_path if pre_image_path is not None else Path("__none__")
            heatmap_path, change_intensity = generate_change_heatmap(
                pre_image_path=pre_ref,
                post_image=post_img,
                output_path=heatmap_output_path,
            )
        class_probs, clip_change_dist = self._compute_probs(post_img, pre_image_path)
        haze_fraction = self._estimate_visual_haze(post_img)
        result = self._score_from_probs(class_probs, haze_fraction, change_intensity, clip_change_dist)
        result["tile_available"] = True
        result["heatmap_path"] = heatmap_path
        result["change_intensity"] = change_intensity
        return result


def get_clip_analyzer(load_immediately: bool = True) -> CLIPDamageAnalyzer:
    global _singleton_instance
    if _singleton_instance is None:
        with _singleton_lock:
            if _singleton_instance is None:
                _singleton_instance = CLIPDamageAnalyzer(load_immediately=load_immediately)
    elif load_immediately and not _singleton_instance.is_loaded:
        _singleton_instance.load()
    return _singleton_instance
