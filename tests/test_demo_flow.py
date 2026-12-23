"""Tests for the dashboard used in the Problem 4 demonstration."""
import csv
import io
import json

import pytest
from streamlit.testing.v1 import AppTest

from engine import service
from engine.incidents import get_demo_reports
from engine.export import export_csv, export_json
from frontend.integration import LOCAL
from frontend.records import ranked


def test_pair_order_skips_ties():
    ratings = dict(a=30, b=10, c=20, d=20)
    matched = [(dict(location=k, priority_score=v), False)
               for k,v in zip(ratings, (50,40,30,40))]
    assert service.rank_agreement(matched, ratings) == dict(agreed=3, compared=4, fraction=.75)
    assert service.rank_agreement(matched[:1], ratings)["fraction"] is None


@pytest.mark.parametrize("sid", service.SCENARIOS)
def test_inputs_and_exports(sid):
    rows, metrics = service.run_scenario(sid, ":memory:")
    reports = {r["location"]: r["summary"] for r in get_demo_reports(sid)}
    assert reports == {r["location"]: r["report"] for r in rows if r["report"]}
    assert all(r["data_kind"] == ("mixed" if sid in service.HISTORICAL else "simulated") for r in rows)
    selected = ranked(rows, minimum=10, locations=[r["location"] for r in rows[:4]])
    assert selected
    output = list(csv.DictReader(io.StringIO(export_csv(selected).decode("utf-8-sig"))))
    assert [r["location"] for r in output] == [r["location"] for r in selected]
    assert [int(r["rank"]) for r in output] == list(range(1,len(selected)+1))
    for r in output:
        assert r["scenario_id"] == sid and float(r["confidence"]) >= 10
        assert sum(float(r[x] or 0) for x in ("image_contribution","text_contribution")) == pytest.approx(float(r["priority_score"]))
    assert json.loads(export_json(rows,sid,metrics))["evaluation"] == metrics
    if sid in service.HISTORICAL:
        assert metrics is None
    else:
        assert len(metrics["matched_labels"]) == metrics["n"]
        for key in ("fused","image_only","text_only"):
            assert sum(metrics[key][field] for field in ("tp","tn","fp","fn")) == metrics["n"]
        assert bool(metrics["rank_agreement"]) == (sid in service.ARCHIVE)


def test_cyclone_review_and_filtered_export(tmp_path,monkeypatch):
    monkeypatch.setattr(service,"DATABASE",tmp_path/"walkthrough.sqlite")
    app=AppTest.from_file(str(service.ROOT/"app.py"), default_timeout=100).run()
    assert not app.error and not app.exception
    assert len(app.selectbox(key="scenario").options)==len(service.SCENARIOS)
    rows=app.session_state["runs"][(LOCAL,"cyclone")].rows
    app.button(key="judge_gap").click().run()
    selected=app.session_state["selected"]
    row=next(r for r in rows if r["location"]==selected)
    assert row["conflict"] and row["review_required"]
    assert app.warning and not app.exception
    app.button(key="nav_query_stats").click().run()
    assert not app.exception
    assert len(app.dataframe[0].value)==3 and len(app.dataframe[1].value)==len(rows)
    if any(b.label=="Inspect model error" for b in app.button):
        next(b for b in app.button if b.label=="Inspect model error").click().run()
        assert app.session_state["page"]=="Evidence Analysis"
    app.button(key="nav_leaderboard").click().run()
    app.slider(key="minimum").set_value(100).run()
    assert not app.exception and not app.dataframe
    assert "rank_csv" not in [d.key for d in app.get("download_button")]
    assert any(b.key=="urgent_Madhurawada" for b in app.button)
    app.button(key="clear_active").click().run()
    assert len(app.dataframe[0].value)==len(rows)
    app.selectbox(key="scenario").select("pakistan_floods").run()
    app.button(key="nav_query_stats").click().run()
    assert not app.exception and not app.dataframe and app.warning


def test_other_pages_and_no_silent_pairing(tmp_path, monkeypatch):
    monkeypatch.setattr(service,"DATABASE",tmp_path/"pages.sqlite")
    app=AppTest.from_file(str(service.ROOT/"app.py"), default_timeout=100).run()
    app.selectbox(key="scenario").select("flood").run()
    for page in ("Satellite Intelligence","Incident Reports","Image Analysis","AI Text Analysis",
                 "Evidence Fusion","Damage Assessment","Interactive Map","Download Centre"):
        next(b for b in app.button if b.label == page).click().run()
        assert not app.exception and not app.error
        if page == "Satellite Intelligence":
            app.checkbox(key="custom_flood").check().run()
            assert not app.exception and any("both images" in c.value for c in app.caption)
        if page == "Download Centre":
            app.slider(key="minimum").set_value(100).run()
            assert "dl_csv_filtered" not in [d.key for d in app.get("download_button")]
            assert "dl_csv_full" in [d.key for d in app.get("download_button")]
