from __future__ import annotations

from typing import Any

import numpy as np

from app.reasoning.llm_service import build_deterministic_rationale


def compute_geo_criticality(
    population_density: float,
    hospital_proximity_km: float,
    critical_infra_count: int,
) -> float:
    """Compute static geospatial criticality K_geo in [0, 100].

    Combines normalized population density (45%), proximity to hospitals (30%),
    and density of critical infrastructure nodes (25%).
    """
    pop_norm = float(np.clip(population_density / 26000.0, 0.0, 1.0))
    # Closer to hospital = higher critical corridor importance
    hosp_norm = float(np.clip(1.0 - hospital_proximity_km / 8.0, 0.0, 1.0))
    infra_norm = float(np.clip(critical_infra_count / 6.0, 0.0, 1.0))
    k_geo = (0.45 * pop_norm + 0.30 * hosp_norm + 0.25 * infra_norm) * 100.0
    return round(float(np.clip(k_geo, 0.0, 100.0)), 2)


def fuse_zone_intelligence(
    zone_meta: dict[str, Any],
    vision_result: dict[str, Any],
    text_result: dict[str, Any],
    llm_service: Any | None = None,
) -> dict[str, Any]:
    """Confidence-weighted multimodal fusion with deterministic conflict detection.

    Guarantees the strict additive decomposition invariant:
        img_contribution + txt_contribution + geo_contribution == S_fused (within ±0.02)
    """
    zone_name = str(zone_meta.get("name", zone_meta.get("zone_id", "Zone")))
    pop_density = float(zone_meta.get("population_density", 8000.0))
    hosp_km = float(zone_meta.get("hospital_proximity_km", 2.5))
    infra_count = int(zone_meta.get("critical_infra_count", 2))

    k_geo = compute_geo_criticality(pop_density, hosp_km, infra_count)

    tile_available = bool(vision_result.get("tile_available", True))
    report_count = int(text_result.get("report_count", 0))
    has_text = report_count > 0

    s_img = float(vision_result.get("S_img", 0.0)) if tile_available else 0.0
    c_img = float(vision_result.get("C_img", 0.0)) if tile_available else 0.0
    cloud_prob = float(vision_result.get("cloud_occlusion_prob", 0.0)) if tile_available else 0.0
    damage_class = str(vision_result.get("damage_class", "Missing Tile"))

    s_txt = float(text_result.get("S_txt", 0.0)) if has_text else 0.0
    c_txt = float(text_result.get("C_txt", 0.0)) if has_text else 0.0
    urgency_tags = list(text_result.get("urgency_tags", []))
    is_single_low_cred = bool(text_result.get("is_single_low_cred", False))
    max_cred = float(text_result.get("max_credibility", 0.0))
    verified_count = int(text_result.get("verified_count", 0))

    delta = round(abs(s_img - s_txt), 2) if (tile_available and has_text) else 0.0

    # Adaptive 80/20 confidence weights: 80% split dynamically by C_img vs C_txt, 20% K_geo
    w_geo = 0.20
    dynamic_budget = 0.80

    conflict_status = "AGREED"
    conflict_reason = "Vision and text modalities agree within normal operational tolerance."
    is_needs_recon = False
    priority_cap: float | None = None

    # Base dynamic split
    if not tile_available and not has_text:
        w_img = 0.0
        w_txt = 0.0
        w_geo = 1.0
        conflict_status = "SINGLE_MODALITY_ONLY"
        conflict_reason = "Both satellite tile and ground text reports are unavailable; falling back to static K_geo."
        is_needs_recon = True
    elif not tile_available or not has_text:
        if not tile_available:
            w_img = 0.0
            w_txt = dynamic_budget
            conflict_status = "SINGLE_MODALITY_ONLY"
            conflict_reason = "Missing satellite/aerial tile — scoring driven by text reports and K_geo only."
        else:
            w_img = dynamic_budget
            w_txt = 0.0
            conflict_status = "SINGLE_MODALITY_ONLY"
            conflict_reason = "Missing incident text reports — scoring driven by CLIP imagery and K_geo only."
        is_needs_recon = True
    else:
        total_conf = c_img + c_txt
        if total_conf <= 1e-6:
            w_img = dynamic_budget * 0.5
            w_txt = dynamic_budget * 0.5
        else:
            w_img = dynamic_budget * (c_img / total_conf)
            w_txt = dynamic_budget * (c_txt / total_conf)

        # Evaluate deterministic conflict rules in priority order
        # Rule 1: VISUAL_OCCLUDED
        if cloud_prob > 0.45 and s_txt > 60.0:
            conflict_status = "VISUAL_OCCLUDED"
            conflict_reason = (
                f"Cloud/smoke occlusion ({cloud_prob:.0%}) blocks satellite view while ground text signals "
                f"high severity (S_txt={s_txt:.1f}). Dynamically down-weighting imagery."
            )
            # Down-weight imagery heavily so SOS text priority is preserved
            eff_c_img = c_img * max(0.10, 1.0 - cloud_prob) * 0.25
            eff_c_txt = max(c_txt, 0.55)
            denom = eff_c_img + eff_c_txt
            w_img = dynamic_budget * (eff_c_img / denom)
            w_txt = dynamic_budget * (eff_c_txt / denom)
            is_needs_recon = True

        # Rule 2: NEEDS_VERIFICATION (rumor guard)
        elif c_img > 0.70 and s_img < 25.0 and s_txt > 65.0 and (
            is_single_low_cred or (verified_count == 0 and max_cred < 0.48)
        ):
            conflict_status = "NEEDS_VERIFICATION"
            conflict_reason = (
                f"Rumor guard: clear imagery (S_img={s_img:.1f}, C_img={c_img:.2f}) contradicts "
                f"unverified low-credibility report (S_txt={s_txt:.1f}, max_cred={max_cred:.2f}). "
                f"Priority spike capped pending field confirmation."
            )
            # Strongly favor high-confidence clear imagery and cap total score spike
            w_img = dynamic_budget * 0.82
            w_txt = dynamic_budget * 0.18
            priority_cap = 44.0
            is_needs_recon = True

        # Rule 3: CONFLICT_DETECTED (genuine high-confidence hard disagreement)
        elif delta > 35.0 and c_img >= 0.48 and c_txt >= 0.48:
            conflict_status = "CONFLICT_DETECTED"
            conflict_reason = (
                f"Hard disagreement (Delta={delta:.1f} > 35) between high-confidence Vision "
                f"(S_img={s_img:.1f}, C_img={c_img:.2f}) and high-confidence Text "
                f"(S_txt={s_txt:.1f}, C_txt={c_txt:.2f}). Both scores preserved; pinned to Needs Recon."
            )
            is_needs_recon = True

        # Soft handling for clouds even when text is moderate
        elif cloud_prob > 0.45:
            eff_c_img = c_img * max(0.15, 1.0 - cloud_prob) * 0.35
            eff_c_txt = max(c_txt, 0.35)
            denom = eff_c_img + eff_c_txt
            w_img = dynamic_budget * (eff_c_img / denom)
            w_txt = dynamic_budget * (eff_c_txt / denom)
            conflict_status = "VISUAL_OCCLUDED" if s_txt >= 45.0 else "LOW_VISIBILITY"
            conflict_reason = (
                f"Satellite tile partially/heavily occluded by cloud/smoke ({cloud_prob:.0%}); "
                f"weighting shifted toward text reports and K_geo."
            )
            is_needs_recon = s_txt >= 45.0

    # Compute exact additive contributions
    raw_img_contrib = w_img * s_img
    raw_txt_contrib = w_txt * s_txt
    raw_geo_contrib = w_geo * k_geo
    raw_fused = raw_img_contrib + raw_txt_contrib + raw_geo_contrib

    if priority_cap is not None and raw_fused > priority_cap:
        scale = priority_cap / max(raw_fused, 1e-6)
        raw_img_contrib *= scale
        raw_txt_contrib *= scale
        raw_geo_contrib *= scale
        raw_fused = priority_cap

    # Round cleanly while guaranteeing img + txt + geo == S_fused to 0.01 precision
    img_contrib = round(float(raw_img_contrib), 2)
    txt_contrib = round(float(raw_txt_contrib), 2)
    geo_contrib = round(float(raw_geo_contrib), 2)
    s_fused = round(float(np.clip(img_contrib + txt_contrib + geo_contrib, 0.0, 100.0)), 2)

    # Overall fused confidence (0-1)
    if conflict_status == "SINGLE_MODALITY_ONLY":
        overall_conf = 0.38 * max(c_img, c_txt) + 0.10
    elif conflict_status == "VISUAL_OCCLUDED":
        overall_conf = 0.72 * c_txt + 0.18 * (1.0 - cloud_prob)
        overall_conf = min(overall_conf, 0.68)
    elif conflict_status == "NEEDS_VERIFICATION":
        overall_conf = 0.56
    elif conflict_status == "CONFLICT_DETECTED":
        overall_conf = min(0.54, 0.5 * (c_img + c_txt) * 0.68)
    else:
        agreement = float(np.clip(1.0 - delta / 100.0, 0.45, 1.0))
        overall_conf = (0.50 * c_img + 0.50 * c_txt) * (0.72 + 0.28 * agreement)

    overall_conf = round(float(np.clip(overall_conf, 0.08, 0.96)), 3)

    # Uncertainty interval widens with low confidence, cloud occlusion, and disagreement
    base_half_width = (1.0 - overall_conf) * 18.0
    if conflict_status == "CONFLICT_DETECTED":
        half_width = max(base_half_width, 0.38 * delta + 6.0)
    elif conflict_status == "VISUAL_OCCLUDED":
        half_width = max(base_half_width, 14.0 + 12.0 * cloud_prob)
    elif conflict_status == "NEEDS_VERIFICATION":
        half_width = max(base_half_width, 16.0)
    elif conflict_status == "SINGLE_MODALITY_ONLY":
        half_width = max(base_half_width, 18.0)
    else:
        half_width = max(4.0, base_half_width)

    unc_low = round(float(np.clip(s_fused - half_width, 0.0, 100.0)), 1)
    unc_high = round(float(np.clip(s_fused + half_width, 0.0, 100.0)), 1)

    rationale_kwargs = dict(
        zone_name=zone_name,
        s_img=s_img,
        c_img=c_img,
        damage_class=damage_class,
        cloud_occlusion_prob=cloud_prob,
        s_txt=s_txt,
        c_txt=c_txt,
        urgency_tags=urgency_tags,
        k_geo=k_geo,
        s_fused=s_fused,
        conflict_status=conflict_status,
        conflict_reason=conflict_reason,
        img_contribution=img_contrib,
        txt_contribution=txt_contrib,
        geo_contribution=geo_contrib,
        population_density=pop_density,
        hospital_proximity_km=hosp_km,
    )
    if llm_service is not None and hasattr(llm_service, "generate_zone_rationale"):
        ai_rationale = llm_service.generate_zone_rationale(**rationale_kwargs)
    else:
        ai_rationale = build_deterministic_rationale(**rationale_kwargs)

    # Priority band for tactical map styling
    if s_fused >= 75:
        priority_band = "Critical"
        priority_color = "#f85149"
    elif s_fused >= 50:
        priority_band = "High"
        priority_color = "#d29922"
    elif s_fused >= 25:
        priority_band = "Moderate"
        priority_color = "#58a6ff"
    else:
        priority_band = "Low"
        priority_color = "#64748b"

    return {
        "S_fused": s_fused,
        "confidence": overall_conf,
        "uncertainty_interval": [unc_low, unc_high],
        "K_geo": k_geo,
        "delta": delta,
        "conflict_status": conflict_status,
        "conflict_reason": conflict_reason,
        "is_needs_recon": is_needs_recon,
        "priority_band": priority_band,
        "priority_color": priority_color,
        "img_contribution": img_contrib,
        "txt_contribution": txt_contrib,
        "geo_contribution": geo_contrib,
        "weights": {
            "w_img": round(float(w_img), 3),
            "w_txt": round(float(w_txt), 3),
            "w_geo": round(float(w_geo), 3),
        },
        "ai_rationale": ai_rationale,
    }
