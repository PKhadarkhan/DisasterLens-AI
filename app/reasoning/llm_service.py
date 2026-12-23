from __future__ import annotations

from typing import Any


def build_deterministic_rationale(
    zone_name: str,
    s_img: float,
    c_img: float,
    damage_class: str,
    cloud_occlusion_prob: float,
    s_txt: float,
    c_txt: float,
    urgency_tags: list[str],
    k_geo: float,
    s_fused: float,
    conflict_status: str,
    conflict_reason: str,
    img_contribution: float,
    txt_contribution: float,
    geo_contribution: float,
    population_density: float | None = None,
    hospital_proximity_km: float | None = None,
) -> str:
    """Generate a structured, deterministic tactical rationale with zero paid API keys."""
    tags_str = ", ".join(urgency_tags[:3]) if urgency_tags else "General monitoring"
    if s_fused >= 75:
        tier = "CRITICAL (Tier 1 Immediate Dispatch)"
        action = "Deploy USAR, medical triage, and water-rescue assets immediately."
    elif s_fused >= 50:
        tier = "HIGH PRIORITY (Tier 2 Rapid Response)"
        action = "Dispatch field assessment unit and stage relief supplies."
    elif s_fused >= 25:
        tier = "MODERATE (Tier 3 Monitor & Clear)"
        action = "Route municipal clearance crews and keep zone under live watch."
    else:
        tier = "LOW / ROUTINE (Tier 4 Baseline)"
        action = "Maintain passive monitoring; reserve assets for higher-tier zones."

    if conflict_status == "VISUAL_OCCLUDED":
        tactical_note = (
            f"Imagery is cloud-occluded ({cloud_occlusion_prob:.0%}), so fusion dynamically shifts weight "
            f"to ground reports ({txt_contribution:.1f} pts vs {img_contribution:.1f} pts visual) and recommends "
            f"SAR/drone pass or ground confirmation."
        )
    elif conflict_status == "NEEDS_VERIFICATION":
        tactical_note = (
            "Rumor guard triggered: clear satellite imagery contradicts an unverified low-credibility report. "
            "Priority spike is capped until a second independent or official source confirms."
        )
    elif conflict_status == "CONFLICT_DETECTED":
        tactical_note = (
            f"High-confidence disagreement ({conflict_reason}) — zone is pinned to the Needs Recon queue "
            "with widened uncertainty bounds for rapid drone/human verification."
        )
    elif conflict_status == "SINGLE_MODALITY_ONLY":
        tactical_note = (
            "Only one sensor modality is available for this zone; overall confidence is reduced "
            "pending complementary satellite or field data."
        )
    else:
        tactical_note = (
            "Visual and textual modalities are aligned within operational tolerance; "
            "fused priority is supported by corroborating evidence."
        )

    geo_detail = f"K_geo={k_geo:.1f}/100"
    if hospital_proximity_km is not None:
        geo_detail += f", {hospital_proximity_km:.1f} km from hospital"
    if population_density is not None:
        geo_detail += f", pop {int(population_density):,}/km²"

    return (
        f"[{tier}] {zone_name}: S_fused={s_fused:.1f}/100 "
        f"(Visual {img_contribution:.1f} + Text {txt_contribution:.1f} + Geo {geo_contribution:.1f}). "
        f"Vision AI (CLIP): {damage_class}, S_img={s_img:.1f} (conf {c_img:.2f}, cloud {cloud_occlusion_prob:.0%}). "
        f"NLP AI (MiniLM): S_txt={s_txt:.1f} (conf {c_txt:.2f}, tags: {tags_str}). "
        f"Context: {geo_detail}. {tactical_note} Action: {action}"
    )


class LLMService:
    """Zero-key deterministic tactical rationale generator for DisasterLens AI."""

    @property
    def mode(self) -> str:
        return "deterministic-local"

    def generate_zone_rationale(self, **kwargs: Any) -> str:
        return build_deterministic_rationale(**kwargs)
