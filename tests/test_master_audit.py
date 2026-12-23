from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.classification.classifier import get_classifier
from app.core.config import settings
from app.data.scenarios_builder import ensure_scenario_tiles
from app.fusion.multimodal_fusion import fuse_zone_intelligence

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as tc:
        yield tc


def test_audit_01_zero_legacy_references() -> None:
    forbidden = ("crisislens", "anandhu", "rajaswa/crisis-nlp")
    skip_dirs = {".git", "__pycache__", ".pytest_cache", "tiles", "heatmaps"}
    hits: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(p in skip_dirs for p in path.parts):
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".db", ".pyc"}:
            continue
        if path.resolve() in {
            Path(__file__).resolve(),
            (REPO_ROOT / "tests" / "test_ps4_compliance.py").resolve(),
            (REPO_ROOT / "scripts" / "verify_judge_readiness.py").resolve(),
        }:
            continue
        txt = path.read_text(encoding="utf-8", errors="ignore").lower()
        for tok in forbidden:
            if tok in txt:
                hits.append(f"{path.relative_to(REPO_ROOT)}:{tok}")
    assert not hits, f"Legacy references found: {hits}"


def test_audit_02_team_codenove_identity_and_api_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["project"] == "DisasterLens AI"
    assert data["team"] == "Team CodeNove"
    assert "P. Khadar Khan" in data["members"]
    assert "N. Satheesh Reddy" in data["members"]
    assert data["repository"] == "https://github.com/PKhadarkhan/DisasterLens-AI"
    assert data["models_loaded"][settings.CLIP_MODEL_NAME] is True
    assert data["models_loaded"][settings.MINILM_MODEL_NAME] is True
    assert data["device"] == "cpu"


def test_audit_03_clip_vision_live_and_heatmap(client: TestClient) -> None:
    r = client.get("/api/zones", params={"scenario": "cyclone_landfall"})
    assert r.status_code == 200
    feats = r.json()["features"]
    assert len(feats) == 18
    for f in feats:
        p = f["properties"]
        assert 0.0 <= p["S_img"] <= 100.0
        assert 0.0 <= p["C_img"] <= 1.0
        assert 0.0 <= p["cloud_occlusion_prob"] <= 1.0
        assert Path(p["heatmap_path"]).exists()
        assert client.get(p["heatmap_url"]).status_code == 200


def test_audit_04_minilm_nlp_live_with_similarity_scores() -> None:
    clf = get_classifier()
    res = clf.analyze_reports(
        [
            {
                "text": "URGENT MEDICAL SOS: Concrete roof collapsed, civilians trapped needing oxygen and rescue.",
                "source_type": "official_ndrf",
                "credibility": 0.95,
                "verified": True,
                "timestamp": "12:00 UTC",
            }
        ]
    )
    assert 60.0 <= res["S_txt"] <= 100.0
    assert 0.0 <= res["C_txt"] <= 1.0
    assert res["extracted_tags"]
    assert res["top_evidence_quotes"]
    assert 0.0 <= res["top_evidence_quotes"][0]["similarity_score"] <= 1.0
    assert res["top_evidence_quotes"][0]["credibility_tier"] == "Official Responder"


def test_audit_05_additive_fusion_all_18_zones_three_scenarios(client: TestClient) -> None:
    for sid in ("cyclone_landfall", "flash_flood", "cloud_obscured_aftermath"):
        r = client.get("/api/zones", params={"scenario": sid})
        assert r.status_code == 200
        feats = r.json()["features"]
        assert len(feats) == 18
        for f in feats:
            p = f["properties"]
            assert p["is_verified_gt"] is False
            assert p["reference_type"] == "synthetic_demo"
            assert p["gt_damage_class"]
            assert 1 <= p["gt_priority_rank"] <= 18
            total = p["img_contribution"] + p["txt_contribution"] + p["geo_contribution"]
            assert abs(total - p["S_fused"]) <= 0.1
            assert p["uncertainty_interval"][0] <= p["S_fused"] <= p["uncertainty_interval"][1]


def test_audit_06_all_four_conflict_rules(client: TestClient) -> None:
    cyc = {
        f["properties"]["zone_id"]: f["properties"]
        for f in client.get("/api/zones", params={"scenario": "cyclone_landfall"}).json()["features"]
    }
    assert cyc["Z07"]["conflict_status"] == "VISUAL_OCCLUDED"
    assert cyc["Z16"]["conflict_status"] == "NEEDS_VERIFICATION"

    ff = {
        f["properties"]["zone_id"]: f["properties"]
        for f in client.get("/api/zones", params={"scenario": "flash_flood"}).json()["features"]
    }
    assert ff["Z11"]["conflict_status"] == "CONFLICT_DETECTED"

    single = fuse_zone_intelligence(
        zone_meta={"zone_id": "Z99", "name": "Missing Tile Test", "population_density": 9000, "hospital_proximity_km": 2.0, "critical_infra_count": 2},
        vision_result={"tile_available": False, "S_img": 0.0, "C_img": 0.0, "cloud_occlusion_prob": 0.0, "damage_class": "Missing Tile"},
        text_result={"S_txt": 65.0, "C_txt": 0.80, "urgency_tags": ["Flooding"], "report_count": 2, "verified_count": 1, "max_credibility": 0.9, "is_single_low_cred": False},
    )
    assert single["conflict_status"] == "SINGLE_MODALITY_ONLY"


def test_audit_07_evaluation_three_baselines(client: TestClient) -> None:
    r = client.get("/api/evaluation", params={"scenario": "cyclone_landfall"})
    assert r.status_code == 200
    assert r.json()["is_verified_gt"] is False
    assert r.json()["reference_type"] == "synthetic_demo"
    metrics = r.json()["metrics"]
    for name in ("Multimodal Fusion", "Vision-Only (CLIP)", "Text-Only (MiniLM)"):
        m = metrics[name]
        for k in ("precision", "recall", "f1_score", "spearman_rho", "ndcg_at_10"):
            assert k in m


def test_audit_08_sandbox_live_update(client: TestClient) -> None:
    tiles = ensure_scenario_tiles("cyclone_landfall")
    collapse_bytes = Path(tiles["Z01"]["post_path"]).read_bytes()
    r = client.post(
        "/api/sandbox/analyze",
        data={
            "scenario_id": "cyclone_landfall",
            "zone_id": "Z18",
            "custom_text": "Severe building collapse, trapped civilians crying for urgent rescue SOS!",
            "credibility": "0.95",
            "verified": "true",
        },
        files={"image": ("collapse.png", io.BytesIO(collapse_bytes), "image/png")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["after"]["S_fused"] > body["before"]["S_fused"] + 30.0
    assert body["changes"]["rank_shift"] > 0


def test_audit_09_confidence_filter_export_and_sqlite_persistence(client: TestClient) -> None:
    save = client.post(
        "/api/zones/Z07/action",
        json={"scenario_id": "cyclone_landfall", "action": "Verified", "notes": "Master audit check", "actor": "auditor"},
    )
    assert save.status_code == 200
    reloaded = client.get("/api/zones/Z07/actions", params={"scenario": "cyclone_landfall"}).json()
    assert any(a["action"] == "Verified" and a["actor"] == "auditor" for a in reloaded["history"])

    filt = client.get("/api/zones", params={"scenario": "cyclone_landfall", "min_confidence": 0.72}).json()
    assert filt["filtered_zones"] < filt["total_zones"]

    csv_r = client.get("/api/export", params={"scenario": "cyclone_landfall", "min_confidence": 0.5, "format": "csv"})
    assert csv_r.status_code == 200 and len(csv_r.text.strip().splitlines()) >= 2

    json_r = client.get("/api/export", params={"scenario": "cyclone_landfall", "min_confidence": 0.5, "format": "json"})
    assert json_r.status_code == 200 and json_r.json()["row_count"] == len(json_r.json()["zones"])
