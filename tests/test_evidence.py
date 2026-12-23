import csv
import io
import json

import numpy as np
import pytest

from engine import encoders, service
from engine.analysis import array_evidence, fuse, report_evidence
from engine.export import export_csv, export_geojson, export_json, export_pdf


def test_weight_and_gap():
    a = fuse(90, 20, .3, .9)
    b = fuse(90, 20, .9, .3)
    assert a["priority_score"] < b["priority_score"]
    assert a["disagreement"] == 70 and a["review_required"]
    assert a["image_contribution"] + a["text_contribution"] == pytest.approx(a["priority_score"])
    assert fuse(None, 0)["disagreement"] is None
    assert fuse(None, None)["priority_score"] is None


def test_fallback(monkeypatch):
    monkeypatch.setattr(encoders, "encoder", lambda name: (None, "test"))
    a = np.zeros((64, 64, 3), dtype=np.uint8)
    assert "fallback" in array_evidence(a, a, True)[2]
    assert array_evidence(a+255, a, True)[0] is None
    assert "fallback" in report_evidence("urgent rescue")[2]
    assert report_evidence("xyzzy")[0] is None


def test_demo_exports():
    rows, metrics = service.run_scenario("vijayawada_floods", ":memory:")
    assert json.loads(export_json(rows, "demo", metrics))["locations"] == rows
    assert json.loads(export_geojson(rows))["features"][0]["properties"]["image_weight"] == rows[0]["image_weight"]
    assert "text_evidence" in next(csv.DictReader(io.StringIO(export_csv(rows).decode("utf-8-sig"))))
    pdf = export_pdf(rows, "demo", metrics)
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")


def test_cached_models():
    if not all(encoders.encoder(name)[0] for name in (encoders.VISION, encoders.TEXT)):
        pytest.skip("Both local snapshots required")
    rows, _ = service.run_scenario("vijayawada_floods", ":memory:")
    r = rows[0]
    assert np.shape(r["patch_distances"]) == (7, 7)
    assert r["clip_delta"] == pytest.approx(r["clip_after"] - r["clip_before"])
    assert 0 <= r["refit_p10"] <= r["refit_p90"] <= 100
    assert r["passage"] in r["report"]
    assert "_pair" not in r
    assert "clip_delta" in json.loads(export_geojson(rows))["features"][0]["properties"]
    assert "clip_delta" in next(csv.DictReader(io.StringIO(export_csv(rows).decode("utf-8-sig"))))
    assert "CLIP" in r["image_evidence"] and "MiniLM" in r["text_evidence"]
    assert report_evidence("People trapped, urgent rescue needed")[0] > report_evidence("no one trapped all safe")[0]


def test_current_pages(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(service, "DATABASE", tmp_path / "ui.sqlite3")
    app = AppTest.from_file(str(service.ROOT / "app.py"), default_timeout=120).run()
    assert not app.error and not app.exception
    for name in ("Image Analysis", "AI Text Analysis", "Evidence Fusion", "Download Centre"):
        next(b for b in app.button if b.label == name).click().run()
        assert not app.exception and not app.error
        if name == "Image Analysis" and encoders.encoder(encoders.VISION)[0]:
            assert app.get("plotly_chart")
        if name == "AI Text Analysis":
            app.button(key="nlp2_btn").click().run()
            assert not app.exception and app.get("progress")
        if name == "Evidence Fusion":
            assert any("disagree" in w.value for w in app.warning) or not any(
                r["conflict"] for r in next(iter(app.session_state["runs"].values())).rows)

    app.button(key="gen_pdf").click().run()
    assert not app.exception and len(app.get("download_button")) >= 4


def test_regional_fusion(monkeypatch):
    from engine import pipeline
    from PIL import Image
    from engine.satellite import image_change_stats

    monkeypatch.setattr(encoders, "encoder", lambda name: (None, "test"))
    pair = Image.new("RGB", (64, 64), "green")
    data = {"image_anal": image_change_stats(pair, pair),
            "reports": [{"summary": "normal traffic"}, {"summary": "urgent rescue people trapped"}]}

    class Run:
        result = staticmethod(data.get)

    data["text_anal"] = pipeline._stage_text_analysis(Run())
    result = pipeline._stage_fusion(Run())
    assert result["image_score"] == 0 and result["review_required"]
    assert result["conflict"] and "urgent rescue" in result["text_evidence"]
    assert "unverified" in result["explanation"]

def test_missing_and_fallback_provenance(monkeypatch):
    from engine.analysis import analyze
    monkeypatch.setattr(encoders, "encoder", lambda name: (None, "disabled"))
    case = dict(before_image_path="assets/scenes/before.png", image_path="assets/scenes/water.png",
                report="urgent rescue")
    row = analyze(case, True)
    assert row["image_method"] == "colour only" and row["text_method"] == "TF-IDF logistic regression"
    assert "clip_delta" not in row and "refit_p90" not in row
    for key in ("report", "image_path"):
        single = analyze({**case, key: None}, True)
        assert single["review_required"] and single["disagreement"] is None
        assert "clip_delta" not in single
    assert analyze(dict.fromkeys(case), True)["priority"] == "Unassessed"


def test_shared_historical_image():
    rows, metrics = service.run_scenario("pakistan_floods", ":memory:")
    assert metrics is None and len({r["image_path"] for r in rows}) == 1
    for r in rows:
        assert r["image_quality"] <= .25 and r["review_required"]
        assert "Shared regional" in r["image_evidence"]


def test_hazard_filter_ignores_reference():
    from app.data.scenarios_builder import derive_hazard_tag
    for zone in ("bridge", "residential"):
        args = zone, "Intact", ["Trapped Civilians"]
        assert derive_hazard_tag(*args, "Structural Collapse") == derive_hazard_tag(*args, "Intact")


def test_joint_projection_changes_with_text():
    from engine.analysis import analyze
    if not all(encoders.encoder(name)[0] for name in (encoders.VISION, encoders.TEXT)):
        pytest.skip("Both snapshots required")
    case = dict(before_image_path="assets/scenes/before.png", image_path="assets/scenes/water.png")
    first, second = [analyze(dict(case, report=t), True) for t in ("dry safe no flooding", "major flooding submerged road")]
    assert first["image_score"] == second["image_score"]
    assert first["clip_delta"] != pytest.approx(second["clip_delta"])
    assert first["text_score"] < second["text_score"]
    same = analyze(dict(case, image_path=case["before_image_path"], report="major flooding submerged road"), True)
    assert same["clip_delta"] == 0 and same["image_score"] == 0
    assert not np.any(same["patch_distances"])
