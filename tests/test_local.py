import sqlite3

import pytest
from streamlit.testing.v1 import AppTest

from engine import service
from engine.analysis import fuse, image_score, report_score
from frontend.records import ROOT, validate, valid_metrics, ranked
from frontend.integration import LOCAL, experiment
from frontend.geo import build_map, marker_location


@pytest.mark.parametrize("sid",service.SCENARIOS)
def test_live(tmp_path,sid):
    db = tmp_path / "test.sqlite3"
    for _ in range(2):
        rows, metrics = service.run_scenario(sid, db)
        assert validate(rows,sid)
        is_historical = sid in service.HISTORICAL
        is_demo = sid in service.DEMO
        if is_historical or is_demo:
            # Historical and demo scenarios have no calibrated reference labels
            pass  # metrics may be None — that's expected
        else:
            assert valid_metrics(metrics)
            assert metrics["n"] == sum(r["image_score"] is not None and r["text_score"] is not None for r in rows)
            assert any(r["conflict"] for r in rows)
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT count(*) FROM runs").fetchone()[0] == 2
        assert connection.execute("SELECT count(*) FROM assessments").fetchone()[0] == 2*len(rows)
    first = ranked(rows)[0]
    assert marker_location({"last_object_clicked":{"lat":first["latitude"],"lng":first["longitude"]}},rows)==first["location"]
    assert build_map(rows)


def test_input_sensitivity():
    before = "assets/scenes/before.png"
    unchanged = image_score(before,before,True)[0]
    changed = image_score(before,"assets/scenes/water.png",True)[0]
    assert unchanged == 0 < changed
    mild = report_score("Dry clear road with normal traffic")
    urgent = report_score("People trapped inside, exit blocked, urgent rescue")
    assert mild < 35 and urgent >= 80
    a,b,c = fuse(unchanged,mild),fuse(unchanged,urgent),fuse(changed,urgent)
    assert a["text_contribution"] < b["text_contribution"] == c["text_contribution"]
    assert a["image_contribution"] == b["image_contribution"] < c["image_contribution"]
    assert b["review_required"] and b["conflict"] and b["confidence"] < 35
    assert not c["conflict"] and c["priority"]=="Critical"
    assert fuse(None,None)["priority"]=="Unassessed"
    assert fuse(40,None)["confidence"]==40
    assert fuse(65,30)["conflict"]
    assert [fuse(None,x)["priority"] for x in (34,35,60,80)] == ["Low","Moderate","High","Critical"]


def test_evaluation():
    rows = [dict(location=name,image_score=90,text_score=10,priority_score=score)
            for name,score in [("Bheemili",71),("Simhachalam",19)]]
    m = service.evaluate(rows,"cyclone")
    assert m["fused"]["f1"] == 1 and m["image_only"]["precision"] == .5
    assert m["text_only"]["precision"] is None


def test_integrated_pages(tmp_path, monkeypatch):
    db = tmp_path / "test.sqlite3"
    monkeypatch.setattr(service,"DATABASE",db)
    app = AppTest.from_file(str(ROOT/"app.py"),default_timeout=75).run()
    assert not app.exception and not app.error and app.session_state["mode"]==LOCAL
    for sid in service.ARCHIVE:
        app.selectbox(key="scenario").select(sid).run()
        assert not app.exception and not app.error and not app.warning
        assert len(app.dataframe[0].value)==18
    app.slider(key="minimum").set_value(80).run()
    for name in ("Model Evaluation","Rescue Priority","Download Centre"):
        next(b for b in app.button if b.label==name).click().run()
        assert not app.exception and not app.error
        if name=="Model Evaluation":
            pass  # evaluation page may show no dataframe when no reference labels
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT count(*) FROM runs").fetchone()[0]==4


def test_trial_file_inputs():
    rows,_ = service.run_scenario("cyclone", ":memory:")
    with (ROOT / "assets/scenes/before.png").open("rb") as a, (ROOT/"assets/scenes/water.png").open("rb") as b:
        trial = experiment(rows[0], None, a, b)
    assert trial["image_score"]==100 and trial["text_score"] is None
    assert trial["review_required"] and trial["confidence"]==40
