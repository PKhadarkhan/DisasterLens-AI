from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.classification.classifier import get_classifier
from app.data.scenarios_builder import ensure_scenario_tiles
from app.fusion.multimodal_fusion import fuse_zone_intelligence

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as tc:
        yield tc


def test_zero_old_brand_or_upstream_repo_references() -> None:
    """Confirm zero leftover old brand names, author names, or upstream URLs exist."""
    forbidden = (
        "crisislens",
        "aegisgeo",
        "anandhu-p-tec",
        "rajaswa/crisis-nlp",
    )
    skip_dirs = {".git", "__pycache__", ".pytest_cache", "tiles", "heatmaps"}
    violations: list[str] = []

    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".db", ".pyc"}:
            continue
        if path.resolve() in {
            Path(__file__).resolve(),
            (REPO_ROOT / "tests" / "test_master_audit.py").resolve(),
            (REPO_ROOT / "scripts" / "verify_judge_readiness.py").resolve(),
        }:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for token in forbidden:
            if token in text:
                violations.append(f"{path.relative_to(REPO_ROOT)} contains '{token}'")

    assert not violations, "Leftover legacy references found:\n" + "\n".join(violations)


def test_scenarios_endpoint_and_model_status(client: TestClient) -> None:
    resp = client.get("/api/scenarios")
    assert resp.status_code == 200
    data = resp.json()
    ids = {s["scenario_id"] for s in data["scenarios"]}
    assert ids == {"cyclone_landfall", "flash_flood", "cloud_obscured_aftermath"}
    assert data["model_status"]["reasoning_mode"] == "deterministic-local"


def test_zones_endpoint_clip_minilm_and_additive_fusion(client: TestClient) -> None:
    for scenario in ("cyclone_landfall", "flash_flood", "cloud_obscured_aftermath"):
        resp = client.get("/api/zones", params={"scenario": scenario})
        assert resp.status_code == 200
        payload = resp.json()
        features = payload["features"]
        assert len(features) == 18

        for feat in features:
            p = feat["properties"]
            assert 0.0 <= p["S_img"] <= 100.0
            assert 0.0 <= p["C_img"] <= 1.0
            assert 0.0 <= p["cloud_occlusion_prob"] <= 1.0
            assert 0.0 <= p["S_txt"] <= 100.0
            assert 0.0 <= p["C_txt"] <= 1.0
            assert len(p["evidence_quotes"]) >= 1
            assert Path(p["heatmap_path"]).exists()

            total = p["img_contribution"] + p["txt_contribution"] + p["geo_contribution"]
            assert abs(total - p["S_fused"]) <= 0.1
            assert p["uncertainty_interval"][0] <= p["S_fused"] <= p["uncertainty_interval"][1]
            assert len(p["ai_rationale"]) > 20


def test_conflict_guardrails_all_four_rules(client: TestClient) -> None:
    cyc = {
        f["properties"]["zone_id"]: f["properties"]
        for f in client.get("/api/zones", params={"scenario": "cyclone_landfall"}).json()["features"]
    }
    assert cyc["Z07"]["conflict_status"] == "VISUAL_OCCLUDED"
    assert cyc["Z16"]["conflict_status"] == "NEEDS_VERIFICATION"
    assert cyc["Z16"]["S_fused"] <= 45.0

    ff = {
        f["properties"]["zone_id"]: f["properties"]
        for f in client.get("/api/zones", params={"scenario": "flash_flood"}).json()["features"]
    }
    assert ff["Z11"]["conflict_status"] == "CONFLICT_DETECTED"
    assert ff["Z11"]["delta"] > 35.0
    assert ff["Z11"]["is_needs_recon"] is True

    cloud = client.get("/api/zones", params={"scenario": "cloud_obscured_aftermath"}).json()["features"]
    assert sum(1 for f in cloud if f["properties"]["cloud_occlusion_prob"] > 0.45) >= 6

    # Verify SINGLE_MODALITY_ONLY rule directly via fusion engine
    single = fuse_zone_intelligence(
        zone_meta={"zone_id": "Z99", "name": "Test Zone", "population_density": 10000, "hospital_proximity_km": 2.0, "critical_infra_count": 3},
        vision_result={"tile_available": False, "S_img": 0.0, "C_img": 0.0, "cloud_occlusion_prob": 0.0, "damage_class": "Missing Tile"},
        text_result={"S_txt": 72.0, "C_txt": 0.85, "urgency_tags": ["Flooding"], "report_count": 2, "verified_count": 1, "max_credibility": 0.9, "is_single_low_cred": False},
    )
    assert single["conflict_status"] == "SINGLE_MODALITY_ONLY"
    assert abs(single["img_contribution"] + single["txt_contribution"] + single["geo_contribution"] - single["S_fused"]) <= 0.1


def test_zone_action_persistence_and_exports(client: TestClient) -> None:
    act = client.post(
        "/api/zones/Z07/action",
        json={
            "scenario_id": "cyclone_landfall",
            "action": "Escalated to Recon",
            "notes": "Dispatched drone unit",
            "actor": "compliance_test",
        },
    )
    assert act.status_code == 200
    assert act.json()["action"]["action"] == "Escalated to Recon"

    filtered = client.get("/api/zones", params={"scenario": "cyclone_landfall", "min_confidence": 0.72}).json()
    assert filtered["filtered_zones"] < filtered["total_zones"]
    assert all(f["properties"]["confidence"] >= 0.72 for f in filtered["features"])

    csv_resp = client.get("/api/export", params={"scenario": "cyclone_landfall", "min_confidence": 0.5, "format": "csv"})
    assert csv_resp.status_code == 200
    assert "S_fused" in csv_resp.text.splitlines()[0]

    json_resp = client.get("/api/export", params={"scenario": "cyclone_landfall", "min_confidence": 0.5, "format": "json"})
    assert json_resp.status_code == 200
    assert json_resp.json()["row_count"] == len(json_resp.json()["zones"])
    assert all(z["is_verified_gt"] is False and z["reference_type"]=="synthetic_demo"
               for z in json_resp.json()["zones"])
    assert "reference_type" in csv_resp.text.splitlines()[0]


def test_evaluation_endpoint_returns_three_baselines(client: TestClient) -> None:
    resp = client.get("/api/evaluation", params={"scenario": "cyclone_landfall"})
    assert resp.status_code == 200
    data = resp.json()
    for name in ("Multimodal Fusion", "Vision-Only (CLIP)", "Text-Only (MiniLM)"):
        m = data["metrics"][name]
        for k in ("precision", "recall", "f1_score", "spearman_rho", "ndcg_at_10"):
            assert k in m
        assert 0.0 <= m["f1_score"] <= 1.0
        assert -1.0 <= m["spearman_rho"] <= 1.0
        assert 0.0 <= m["ndcg_at_10"] <= 1.0
    assert len(data["comparison_table"]) == 18


def test_sandbox_analyze_endpoint_live_rescoring(client: TestClient) -> None:
    tiles = ensure_scenario_tiles("cyclone_landfall")
    collapse_bytes = Path(tiles["Z01"]["post_path"]).read_bytes()

    resp = client.post(
        "/api/sandbox/analyze",
        data={
            "scenario_id": "cyclone_landfall",
            "zone_id": "Z18",
            "custom_text": "URGENT SOS: Building collapsed completely, civilians trapped under rubble needing immediate rescue!",
            "credibility": "0.95",
            "source_type": "official_live",
            "verified": "true",
        },
        files={"image": ("collapse.png", io.BytesIO(collapse_bytes), "image/png")},
    )
    assert resp.status_code == 200
    out = resp.json()
    assert out["after"]["S_fused"] > out["before"]["S_fused"] + 30.0
    assert out["changes"]["rank_shift"] > 0
    assert out["used_custom_image"] is True
    assert out["used_custom_text"] is True


def test_nlp_direct_scoring_and_health(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["service"] == "DisasterLens AI"

    clf = get_classifier()
    res = clf.analyze_reports(
        [
            {
                "text": "Bridge collapsed and hospital ambulance cut off, medical SOS.",
                "source_type": "traffic_police",
                "credibility": 0.94,
                "verified": True,
                "timestamp": "NOW",
            }
        ]
    )
    assert res["S_txt"] >= 55.0
    assert 0.0 <= res["C_txt"] <= 1.0
    assert res["urgency_tags"]
