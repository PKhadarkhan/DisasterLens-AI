from __future__ import annotations

import copy
import io
import logging
import threading
import time
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

from PIL import Image

from app.classification.classifier import IncidentTextAnalyzer
from app.classification.classifier import get_classifier
from app.core.config import settings
from app.data.scenarios_builder import ALL_HAZARD_TAGS
from app.data.scenarios_builder import SCENARIO_CATALOG
from app.data.scenarios_builder import SCENARIO_OFFSETS
from app.data.scenarios_builder import STUDY_AREA_CENTER
from app.data.scenarios_builder import build_scenario_geojson
from app.data.scenarios_builder import derive_hazard_tag
from app.evaluation.benchmark import evaluate_scenario
from app.fusion.multimodal_fusion import fuse_zone_intelligence
from app.reasoning.llm_service import LLMService
from app.vision.clip_analyzer import CLIPDamageAnalyzer
from app.vision.clip_analyzer import get_clip_analyzer

_logger = logging.getLogger(__name__)
_engine_lock = threading.Lock()
_engine_singleton: MultimodalEngine | None = None


class MultimodalEngine:
    """Orchestrates CLIP Vision AI + MiniLM NLP AI + Fusion + Evaluation + Sandbox."""

    def __init__(self, preload_models: bool = True) -> None:
        self._vision: CLIPDamageAnalyzer | None = None
        self._classifier: IncidentTextAnalyzer | None = None
        self._llm = LLMService()
        self._cache_lock = threading.Lock()
        self._scenario_cache: dict[str, dict[str, Any]] = {}
        self._raw_geojson_cache: dict[str, dict[str, Any]] = {}
        self._last_inference_ms: float = 0.0
        self._last_run_utc: str | None = None

        if preload_models:
            self.load_models()

    @staticmethod
    def _detect_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def load_models(self) -> None:
        if self._classifier is None:
            self._classifier = get_classifier()
        if self._vision is None:
            self._vision = get_clip_analyzer(load_immediately=True)

    @property
    def vision_analyzer(self) -> CLIPDamageAnalyzer:
        if self._vision is None:
            self._vision = get_clip_analyzer(load_immediately=True)
        return self._vision

    @property
    def classifier(self) -> IncidentTextAnalyzer:
        if self._classifier is None:
            self._classifier = get_classifier()
        return self._classifier

    def get_status(self) -> dict[str, Any]:
        clip_ok = bool(self._vision is not None and self._vision.is_loaded)
        nlp_ok = bool(self._classifier is not None and self._classifier.is_loaded)
        return {
            "clip_loaded": clip_ok,
            "clip_model": settings.CLIP_MODEL_NAME,
            "nlp_loaded": nlp_ok,
            "nlp_model": self._classifier.backend_name if self._classifier else settings.MINILM_MODEL_NAME,
            "models_loaded": {
                settings.CLIP_MODEL_NAME: clip_ok,
                settings.MINILM_MODEL_NAME: nlp_ok,
            },
            "device": self._detect_device(),
            "inference_ms": self._last_inference_ms,
            "last_run_utc": self._last_run_utc,
            "study_area_center": STUDY_AREA_CENTER,
            "reasoning_mode": self._llm.mode,
            "cached_scenarios": sorted(self._scenario_cache.keys()),
        }

    def analyze_scenario(self, scenario_id: str, force_refresh: bool = False) -> dict[str, Any]:
        if scenario_id not in SCENARIO_CATALOG:
            raise ValueError(f"Unknown scenario_id: {scenario_id}")

        with self._cache_lock:
            if not force_refresh and scenario_id in self._scenario_cache:
                return copy.deepcopy(self._scenario_cache[scenario_id])

        t0 = time.perf_counter()
        raw_fc = build_scenario_geojson(scenario_id)
        vision = self.vision_analyzer
        nlp = self.classifier

        enriched_features: list[dict[str, Any]] = []
        for feature in raw_fc["features"]:
            props = dict(feature["properties"])
            zid = props["zone_id"]

            vision_res = vision.analyze_tile(
                post_image_path=props["post_path"],
                pre_image_path=props["pre_path"],
                scenario_id=scenario_id,
                zone_id=zid,
                save_heatmap=True,
            )
            text_res = nlp.analyze_reports(props.get("reports", []))
            fusion_res = fuse_zone_intelligence(
                zone_meta=props,
                vision_result=vision_res,
                text_result=text_res,
                llm_service=self._llm,
            )

            heatmap_url = (
                f"/static/heatmaps/{Path(vision_res['heatmap_path']).name}"
                if vision_res.get("heatmap_path")
                else None
            )

            hazard_tag = derive_hazard_tag(
                zone_type=str(props.get("zone_type", "")),
                damage_class=str(vision_res["damage_class"]),
                urgency_tags=list(text_res["urgency_tags"]),
            )

            merged_props = {
                **props,
                "hazard_tag": hazard_tag,
                # Vision fields
                "tile_available": vision_res.get("tile_available", True),
                "S_img": vision_res["S_img"],
                "C_img": vision_res["C_img"],
                "cloud_occlusion_prob": vision_res["cloud_occlusion_prob"],
                "damage_class": vision_res["damage_class"],
                "class_probs": vision_res["class_probs"],
                "change_intensity": vision_res.get("change_intensity", 0.0),
                "heatmap_url": heatmap_url,
                "heatmap_path": vision_res.get("heatmap_path"),
                # NLP fields
                "S_txt": text_res["S_txt"],
                "C_txt": text_res["C_txt"],
                "urgency_tags": text_res["urgency_tags"],
                "extracted_tags": text_res.get("extracted_tags", text_res["urgency_tags"]),
                "tag_scores": text_res.get("tag_scores", {}),
                "evidence_quotes": text_res["evidence_quotes"],
                "top_evidence_quotes": text_res.get("top_evidence_quotes", text_res["evidence_quotes"]),
                "report_count": text_res["report_count"],
                "verified_count": text_res["verified_count"],
                "max_credibility": text_res["max_credibility"],
                "is_single_low_cred": text_res["is_single_low_cred"],
                # Fusion fields
                "S_fused": fusion_res["S_fused"],
                "confidence": fusion_res["confidence"],
                "uncertainty_interval": fusion_res["uncertainty_interval"],
                "K_geo": fusion_res["K_geo"],
                "delta": fusion_res["delta"],
                "conflict_status": fusion_res["conflict_status"],
                "conflict_reason": fusion_res["conflict_reason"],
                "is_needs_recon": fusion_res["is_needs_recon"],
                "priority_band": fusion_res["priority_band"],
                "priority_color": fusion_res["priority_color"],
                "img_contribution": fusion_res["img_contribution"],
                "txt_contribution": fusion_res["txt_contribution"],
                "geo_contribution": fusion_res["geo_contribution"],
                "weights": fusion_res["weights"],
                "ai_rationale": fusion_res["ai_rationale"],
                "latest_action": None,
            }
            enriched_features.append(
                {
                    "type": "Feature",
                    "id": zid,
                    "geometry": feature["geometry"],
                    "properties": merged_props,
                }
            )

        # Compute AI priority ranks (1 = highest priority)
        ranked = sorted(
            enriched_features,
            key=lambda f: f["properties"]["S_fused"],
            reverse=True,
        )
        for rank_idx, feat in enumerate(ranked, start=1):
            feat["properties"]["ai_priority_rank"] = rank_idx

        elapsed_s = round(time.perf_counter() - t0, 3)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        run_utc = datetime.now(tz=timezone.utc).isoformat()
        with self._cache_lock:
            self._last_inference_ms = elapsed_ms
            self._last_run_utc = run_utc
        result = {
            "type": "FeatureCollection",
            "scenario": raw_fc["scenario"],
            "features": enriched_features,
            "model_status": self.get_status(),
            "inference_seconds": elapsed_s,
            "inference_ms": elapsed_ms,
            "last_run_utc": run_utc,
            "device": self._detect_device(),
            "hazard_tags": list(ALL_HAZARD_TAGS),
        }
        with self._cache_lock:
            self._scenario_cache[scenario_id] = result
            self._raw_geojson_cache[scenario_id] = raw_fc
        _logger.info(
            "Analyzed scenario=%s (%d zones) in %.2fs",
            scenario_id,
            len(enriched_features),
            elapsed_s,
        )
        return copy.deepcopy(result)

    def analyze_all_scenarios(self, force_refresh: bool = False) -> dict[str, Any]:
        """Merge all 3 scenarios (54 zones) with non-overlapping Visakhapatnam coastal offsets."""
        t0 = time.perf_counter()
        all_features: list[dict[str, Any]] = []
        total_ms = 0.0
        for sid in SCENARIO_CATALOG:
            sc_fc = self.analyze_scenario(sid, force_refresh=force_refresh)
            total_ms += float(sc_fc.get("inference_ms", 0.0))
            lat_off, lng_off, prefix, sector_label = SCENARIO_OFFSETS.get(
                sid, (0.0, 0.0, "Z", "Visakhapatnam Coast")
            )
            for feat in sc_fc["features"]:
                fcopy = copy.deepcopy(feat)
                p = fcopy["properties"]
                orig_zid = p["zone_id"]
                merged_id = f"{prefix}_{orig_zid}"
                fcopy["id"] = merged_id
                p["zone_id"] = merged_id
                p["base_zone_id"] = orig_zid
                p["sector_label"] = sector_label
                # Offset polygons so all 54 locations render distinctly with zero overlap
                if lat_off != 0.0 or lng_off != 0.0:
                    ring = fcopy["geometry"]["coordinates"][0]
                    fcopy["geometry"]["coordinates"][0] = [
                        [round(pt[0] + lng_off, 6), round(pt[1] + lat_off, 6)]
                        for pt in ring
                    ]
                    c_lat, c_lng = p["centroid"]
                    p["centroid"] = [round(c_lat + lat_off, 6), round(c_lng + lng_off, 6)]
                all_features.append(fcopy)

        ranked = sorted(all_features, key=lambda f: f["properties"]["S_fused"], reverse=True)
        for rank_idx, feat in enumerate(ranked, start=1):
            feat["properties"]["ai_priority_rank"] = rank_idx

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        display_ms = round(max(wall_ms, total_ms if force_refresh else self._last_inference_ms), 1)
        run_utc = self._last_run_utc or datetime.now(tz=timezone.utc).isoformat()
        if force_refresh:
            with self._cache_lock:
                self._last_inference_ms = display_ms
                self._last_run_utc = datetime.now(tz=timezone.utc).isoformat()
                run_utc = self._last_run_utc

        return {
            "type": "FeatureCollection",
            "scenario": {
                "scenario_id": "all",
                "name": "All Disaster Locations (Live Overview)",
                "description": (
                    "Combined view of all 54 AI-assessed zones across Cyclone Landfall (Central Vizag Port), "
                    "Flash Flood (North Rushikonda Corridor), and Cloud-Obscured Aftermath (South Gangavaram Coast)."
                ),
                "hazard_type": "All Hazards",
                "zone_count": len(all_features),
            },
            "features": all_features,
            "model_status": self.get_status(),
            "inference_seconds": round(display_ms / 1000.0, 3),
            "inference_ms": display_ms,
            "last_run_utc": run_utc,
            "device": self._detect_device(),
            "hazard_tags": list(ALL_HAZARD_TAGS),
        }

    def evaluate(self, scenario_id: str) -> dict[str, Any]:
        fc = (
            self.analyze_all_scenarios()
            if scenario_id == "all"
            else self.analyze_scenario(scenario_id)
        )
        eval_res = evaluate_scenario(fc["features"])
        return {
            "scenario": fc["scenario"],
            "model_status": fc["model_status"],
            **eval_res,
        }

    def analyze_sandbox(
        self,
        scenario_id: str,
        zone_id: str,
        image_bytes: bytes | None = None,
        custom_text: str | None = None,
        credibility: float = 0.85,
        source_type: str = "judge_live_input",
        verified: bool = False,
    ) -> dict[str, Any]:
        """Run live CLIP + MiniLM + Fusion inference on a judge-supplied image and/or text."""
        base_fc = self.analyze_scenario(scenario_id)
        target_feat = next(
            (f for f in base_fc["features"] if f["properties"]["zone_id"] == zone_id),
            None,
        )
        if target_feat is None:
            raise ValueError(f"Zone {zone_id} not found in scenario {scenario_id}")

        before = copy.deepcopy(target_feat["properties"])

        # Vision: run live on uploaded image if provided, else reuse zone tile result
        sandbox_heatmap_url = before.get("heatmap_url")
        if image_bytes:
            pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            out_dir = Path(settings.HEATMAPS_DIR)
            out_dir.mkdir(parents=True, exist_ok=True)
            ts_tag = int(time.time() * 1000)
            sb_post_path = Path(settings.TILES_DIR) / f"sandbox_{scenario_id}_{zone_id}_{ts_tag}.png"
            sb_heat_path = out_dir / f"sandbox_{scenario_id}_{zone_id}_{ts_tag}.png"
            pil_img.save(sb_post_path, format="PNG")
            vision_res = self.vision_analyzer.analyze_pil_image(
                post_image=pil_img,
                pre_image_path=before.get("pre_path"),
                heatmap_output_path=sb_heat_path,
            )
            sandbox_heatmap_url = f"/static/heatmaps/{sb_heat_path.name}"
            sandbox_post_url = f"/static/tiles/{sb_post_path.name}"
        else:
            vision_res = {
                "tile_available": before.get("tile_available", True),
                "S_img": before["S_img"],
                "C_img": before["C_img"],
                "cloud_occlusion_prob": before["cloud_occlusion_prob"],
                "damage_class": before["damage_class"],
                "class_probs": before["class_probs"],
                "heatmap_path": before.get("heatmap_path"),
                "change_intensity": before.get("change_intensity", 0.0),
            }
            sandbox_post_url = before.get("post_url")

        # NLP: append or replace with live custom text report if supplied
        reports = list(before.get("reports", []))
        clean_text = (custom_text or "").strip()
        if clean_text:
            reports = [
                {
                    "text": clean_text,
                    "source_type": source_type,
                    "credibility": float(credibility),
                    "verified": bool(verified),
                    "timestamp": "LIVE NOW",
                }
            ]
        text_res = self.classifier.analyze_reports(reports)

        fusion_res = fuse_zone_intelligence(
            zone_meta=before,
            vision_result=vision_res,
            text_result=text_res,
            llm_service=self._llm,
        )

        # Compute new priority rank against all other zones in the scenario
        other_scores = [
            f["properties"]["S_fused"]
            for f in base_fc["features"]
            if f["properties"]["zone_id"] != zone_id
        ]
        new_rank = 1 + sum(1 for s in other_scores if s > fusion_res["S_fused"])

        after = {
            **before,
            "S_img": vision_res["S_img"],
            "C_img": vision_res["C_img"],
            "cloud_occlusion_prob": vision_res["cloud_occlusion_prob"],
            "damage_class": vision_res["damage_class"],
            "class_probs": vision_res["class_probs"],
            "S_txt": text_res["S_txt"],
            "C_txt": text_res["C_txt"],
            "urgency_tags": text_res["urgency_tags"],
            "evidence_quotes": text_res["evidence_quotes"],
            "report_count": text_res["report_count"],
            "S_fused": fusion_res["S_fused"],
            "confidence": fusion_res["confidence"],
            "uncertainty_interval": fusion_res["uncertainty_interval"],
            "delta": fusion_res["delta"],
            "conflict_status": fusion_res["conflict_status"],
            "conflict_reason": fusion_res["conflict_reason"],
            "is_needs_recon": fusion_res["is_needs_recon"],
            "priority_band": fusion_res["priority_band"],
            "priority_color": fusion_res["priority_color"],
            "img_contribution": fusion_res["img_contribution"],
            "txt_contribution": fusion_res["txt_contribution"],
            "geo_contribution": fusion_res["geo_contribution"],
            "weights": fusion_res["weights"],
            "ai_rationale": fusion_res["ai_rationale"],
            "ai_priority_rank": new_rank,
            "heatmap_url": sandbox_heatmap_url,
            "post_url": sandbox_post_url,
        }

        return {
            "scenario_id": scenario_id,
            "zone_id": zone_id,
            "zone_name": before["name"],
            "used_custom_image": bool(image_bytes),
            "used_custom_text": bool(clean_text),
            "before": {
                "S_img": before["S_img"],
                "C_img": before["C_img"],
                "S_txt": before["S_txt"],
                "C_txt": before["C_txt"],
                "S_fused": before["S_fused"],
                "ai_priority_rank": before["ai_priority_rank"],
                "conflict_status": before["conflict_status"],
                "damage_class": before["damage_class"],
                "confidence": before["confidence"],
                "img_contribution": before["img_contribution"],
                "txt_contribution": before["txt_contribution"],
                "geo_contribution": before["geo_contribution"],
            },
            "after": {
                "S_img": after["S_img"],
                "C_img": after["C_img"],
                "S_txt": after["S_txt"],
                "C_txt": after["C_txt"],
                "S_fused": after["S_fused"],
                "ai_priority_rank": after["ai_priority_rank"],
                "conflict_status": after["conflict_status"],
                "conflict_reason": after["conflict_reason"],
                "damage_class": after["damage_class"],
                "cloud_occlusion_prob": after["cloud_occlusion_prob"],
                "class_probs": after["class_probs"],
                "urgency_tags": after["urgency_tags"],
                "evidence_quotes": after["evidence_quotes"],
                "confidence": after["confidence"],
                "uncertainty_interval": after["uncertainty_interval"],
                "delta": after["delta"],
                "img_contribution": after["img_contribution"],
                "txt_contribution": after["txt_contribution"],
                "geo_contribution": after["geo_contribution"],
                "weights": after["weights"],
                "ai_rationale": after["ai_rationale"],
                "heatmap_url": after["heatmap_url"],
                "post_url": after["post_url"],
            },
            "changes": {
                "delta_S_img": round(after["S_img"] - before["S_img"], 2),
                "delta_S_txt": round(after["S_txt"] - before["S_txt"], 2),
                "delta_S_fused": round(after["S_fused"] - before["S_fused"], 2),
                "rank_shift": before["ai_priority_rank"] - after["ai_priority_rank"],
                "conflict_changed": before["conflict_status"] != after["conflict_status"],
            },
        }


def get_multimodal_engine(preload_models: bool = True) -> MultimodalEngine:
    global _engine_singleton
    if _engine_singleton is None:
        with _engine_lock:
            if _engine_singleton is None:
                _engine_singleton = MultimodalEngine(preload_models=preload_models)
    elif preload_models:
        _engine_singleton.load_models()
    return _engine_singleton
