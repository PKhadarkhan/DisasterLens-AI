import csv
from io import StringIO
import sys
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from frontend.records import (FIELDS, ROOT, SCENARIOS, csv_bytes, exports, local_path,
                              ranked, urgent, valid_metrics, validate)
from frontend.integration import PREVIEW, BACKEND, assess
from frontend.geo import marker_location


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_preview(scenario):
    rows = assess(PREVIEW, scenario).rows
    assert len(rows) >= 3 and all(r["data_kind"] == "simulated" for r in rows)
    for row in rows:
        for field in ("image_path", "before_image_path"):
            if row[field]:
                assert local_path(row[field]).is_file()
        assert row["location"] == marker_location({"last_object_clicked": {
            "lat": row["latitude"], "lng": row["longitude"]}}, rows)
    visible = ranked(rows, 80, ["Critical", "Low"])
    for kind, group in exports(rows, visible).items():
        data = list(csv.DictReader(StringIO(csv_bytes(group).decode("utf-8-sig"))))
        assert [r["location"] for r in data] == [r["location"] for r in group]
        assert all(set(r) == set(FIELDS) and r["scenario_id"] == scenario for r in data)
        if kind == "Critical":
            assert all(r["priority"] == kind for r in data)
        if kind == "Conflict":
            assert data and all(r["conflict"] == "True" for r in data)


@pytest.mark.parametrize("field,value", [("latitude", 95), ("longitude", float("nan")),
    ("image_path", "../test.png"), ("image_path", "https://example.org/image.png"),
    ("assessment_timestamp", "2026-01-01"), ("review_required", False), ("confidence", True)])
def test_invalid(field, value):
    row = assess(PREVIEW, "cyclone").rows[0]
    with pytest.raises(ValueError):
        validate([{**row, field: value}], "cyclone")


def test_missing_and_empty():
    rows = assess(PREVIEW, "flood").rows
    assert ranked(rows)[-1]["priority"] == "Unassessed"
    assert not ranked(rows, 100)
    assert len(csv_bytes([]).splitlines()) == 1
    assert not valid_metrics({"n": 1})
    assert not local_path("assets/missing.png").exists()


def app():
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    a.session_state["mode"] = PREVIEW
    return a.run()


def click(a, label):
    next(b for b in a.button if b.label == label).click().run()
    assert not a.exception


def test_navigation_and_filters():
    a = app()
    assert not a.exception and a.selectbox(key="mode").value == PREVIEW
    assert len(a.dataframe[0].value) == 7
    a.slider(key="minimum").set_value(90).run()
    assert len(a.dataframe[0].value) == 3
    assert any(b.key == "urgent_Madhurawada" for b in a.button)
    a.button(key="urgent_Madhurawada").click().run()
    assert a.session_state["selected"] == "Madhurawada"
    assert any("Sources disagree" in w.value for w in a.warning)
    click(a, "Reset Filters")
    for page in ("Interactive Map", "Rescue Priority", "Evidence Fusion",
                 "Model Evaluation", "Download Centre", "About", "Dashboard Overview"):
        click(a, page)
        assert a.session_state["page"] == page
        if page == "Model Evaluation":
            assert a.subheader[0].value == "Model Evaluation" and any("Unavailable" in w.value for w in a.warning)
        if page == "Download Centre":
            assert {"dl_csv_full", "dl_geojson", "dl_json"} <= {d.key for d in a.get("download_button")}
            assert a.button(key="gen_pdf")
    for scenario in ("landslide", "flood"):
        a.selectbox(key="scenario").select(scenario).run()
        a.button(key="run").click().run()
        assert a.session_state["selected"] is None
    click(a, "Rescue Priority")
    assert len(a.dataframe) == 1 and len(a.dataframe[0].value) == 7
    a.multiselect(key="priorities").set_value(["Unassessed"]).run()
    assert len(a.dataframe[0].value) == 1
    click(a, "Evidence Analysis")
    a.selectbox(key="evidence_location").select("Simhachalam").run()
    assert any("No image" in i.value for i in a.info)


def test_backend_boundary(monkeypatch):
    monkeypatch.setitem(sys.modules, "backend.service", None)
    a = app()
    a.selectbox(key="mode").select(BACKEND).run()
    a.button(key="run").click().run()
    assert "Backend unavailable" in a.error[0].value and not a.dataframe
    calls = []
    def mock(sid):
        calls.append(sid)
        return [{**assess(PREVIEW, sid).rows[0], "image_path": "assets/broken.png"}]
    monkeypatch.setitem(sys.modules, "backend.service",
                        SimpleNamespace(analyze_scenario=mock, get_evaluation=lambda sid: None))
    click(a, "Retry")
    click(a, "Evidence Analysis")
    assert any("Image unavailable" in w.value for w in a.warning)
    a.slider(key="minimum").set_value(100).run()
    click(a, "Interactive Map")
    assert calls == ["cyclone"] and not a.dataframe
