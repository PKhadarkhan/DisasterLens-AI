"""Isolated test doubles only. No test row is an event observation or a shipped label."""
import copy
import csv
import io
import json

import pytest
from streamlit.testing.v1 import AppTest

from engine import service, references
from engine.references import COLUMNS, LIMIT, UNITS, classification, compare, template

SID = "pakistan_floods"


@pytest.fixture(autouse=True)
def fixture_domain(monkeypatch):
    # The real importer blocks reserved domains. Use example.org only in isolated tests.
    monkeypatch.setattr(references, "RESERVED_DOMAINS", tuple(
        domain for domain in references.RESERVED_DOMAINS if domain != "example.org"))


def records(sid=SID):
    return list(csv.DictReader(io.StringIO(template(sid).decode("utf-8-sig"))))


def file(*rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def stub(i=0, sid=SID):
    # Reserved subdomain for a local parser test. Never sent to any server.
    return dict(records(sid)[i], priority="High", publisher="Parser test fixture",
                dataset="Isolated unit test", release_date="2023-01-01",
                record_id=f"stub-{i}", source_url="https://fixture.example.org/test",
                definition="Unit test of the four priority categories only")


def predictions(sid=SID):
    return [dict(scenario_id=sid, location=name, image_score=59, text_score=81,
                 priority_score=60, data_kind="mixed", assessment_timestamp="2026-01-01T00:00:00Z")
            for name in UNITS[sid]]


def check(*entries):
    return compare(predictions(), SID, file(*entries), reviewed=True)


@pytest.mark.parametrize("sid", list(UNITS))
def test_empty_template_and_gate(sid):
    rows = predictions(sid)
    assert all(not r["priority"] and not r["source_url"] for r in records(sid))
    assert not compare(rows,sid,template(sid),reviewed=True)["available"]
    r = compare(rows, sid, file(stub(0,sid)))
    assert not r["available"] and not r["cohorts"] and r["eligible"] == 1
    assert not r["independently_verified_by_app"]
    assert service.evaluate(rows,sid) is None


@pytest.mark.parametrize("field,value", [
    ("scenario_id","cyclone"), ("location","Sukkur"), ("location","Jacobabad Area"),
    ("spatial_unit","point"), ("as_of_date","2022-08-27"), ("target","flood_extent"),
    ("priority",""), ("priority","High Flood"), ("priority","75"), ("priority","Unassessed"),
    ("source_url","https://test.example.com/input"), ("source_url","http://insecure.org"), ("source_url","not a URL"),
    ("source_url","https://science.nasa.gov/input"), ("source_url","https://user:pass@fixture.example.org"),
    ("release_date","2022-08-27"), ("release_date","2022-02-30"), ("release_date","2999-01-01"),
    ("publisher",""), ("definition","unknown"), ("record_id",""), ("dataset","Synthetic exercise")
])
def test_exclusions(field,value):
    r = check({**stub(), field:value})
    assert not r["available"] and r["rejected_rows"] == 1 and r["excluded_locations"] == 4
    assert r["row_audit"][0]["errors"]
    assert all(row["exclusions"] for row in r["coverage"])


@pytest.mark.parametrize("bad", [b"", b"\xff", b"\x00", b"x"*(LIMIT+1), b"priority,priority\nA,B\n",
    (",".join(COLUMNS)+"\n").encode(), template(SID)+b'bad,row\n', template(SID)+b'"unclosed'])
def test_reject_bad_csv(bad):
    with pytest.raises(ValueError):
        compare(predictions(), SID, bad, reviewed=True)


def test_duplicate_exclusion_and_row_vs_site_counts():
    r=check(stub(), dict(stub(),priority="Low"), stub(1), dict(stub(),location="Unknown",record_id="absent"))
    assert (r["imported"],r["rejected_rows"],r["evaluated"],r["excluded_locations"]) == (4,3,1,3)
    assert all("Duplicate" in r["row_audit"][i]["errors"][0] for i in [0,1])
    assert r["cohorts"][0]["locations"] == ["Sukkur District"]
    assert not check(stub(),dict(stub(1),record_id="stub-0"))["available"]


def test_single_case_counts_no_pooling_and_no_mutation():
    rows = predictions()
    original = copy.deepcopy(rows)
    data = file(stub(),dict(stub(1),priority="Moderate"))
    report = compare(rows,SID,data,reviewed=True)
    assert rows == original
    assert len(report["cohorts"]) == 2 and report["evaluated"]==2
    a,b = report["cohorts"]
    assert a["methods"]["image_only"]["fn"]==1 and a["methods"]["image_only"]["precision"] is None
    assert a["methods"]["fused"]["tp"]==1 and a["methods"]["fused"]["precision"]==1
    assert b["methods"]["fused"]["fp"]==1 and b["methods"]["fused"]["recall"] is None
    assert b["methods"]["image_only"]["tn"]==1 and b["methods"]["image_only"]["f1"] is None
    assert json.loads(json.dumps(report,allow_nan=False))==report
    assert len(report["sha256"])==64 and report["row_audit"][0]["record"]==stub()
    assert report["coverage"][0]["fused_result"]=="TP"
    assert service.evaluate(rows,SID) is None


@pytest.mark.parametrize("value",[None,True,float("inf"),float("nan"),-1,101,"60"])
def test_incomplete_or_invalid_score(value):
    rows=predictions()
    rows[0]["text_score"]=value
    report=compare(rows,SID,file(stub()),reviewed=True)
    assert not report["available"] and "text_score" in report["coverage"][0]["exclusions"][0]


def test_no_demo_or_mixed_runs():
    with pytest.raises(ValueError):
        template("vijayawada_floods")
    with pytest.raises(ValueError):
        compare(predictions(),"cyclone",file(stub()),reviewed=True)
    for field,val in [("data_kind","simulated"),("scenario_id","flood"),("assessment_timestamp","another run"),
                      ("location","Sukkur District")]:
        rows=predictions()
        rows[0][field]=val
        with pytest.raises(ValueError):
            compare(rows,SID,file(stub()),reviewed=True)


def test_common_threshold_and_denominators():
    matches=[(dict(image_score=score,text_score=score,priority_score=score),truth)
             for score, truth in [(60,True),(59,True),(90,False),(12,False),(65,True)]]
    for m in classification(matches).values():
        assert (m["tp"],m["fp"],m["fn"],m["tn"])==(2,1,1,1)
        assert m["precision"]==m["recall"]==m["f1"]==pytest.approx(2/3)


def test_upload_ui_review_and_replacement(tmp_path,monkeypatch):
    monkeypatch.setattr(service,"DATABASE",tmp_path/"isolated.sqlite")
    app=AppTest.from_file(str(service.ROOT/"app.py"),default_timeout=120)
    app.session_state["page"]="Model Evaluation"
    app.session_state["scenario"]=SID
    app.run()
    assert not app.exception and not app.dataframe and app.warning
    app.file_uploader[0].upload("review.csv",file(stub())).run()
    assert not app.exception and len(app.dataframe)==2
    assert not app.checkbox[0].value
    app.checkbox[0].check().run()
    assert not app.exception and len(app.dataframe)==4
    assert "Precision" in app.dataframe[2].value
    assert app.session_state["runs"][("Local Analysis",SID)].metrics is None
    app.button(key="run").click().run()
    assert not app.checkbox[0].value and len(app.dataframe)==2
    app.file_uploader[0].clear().run()
    assert not app.dataframe and app.warning
    app.file_uploader[0].upload("review.csv",file(dict(stub(),priority="Low"))).run()
    assert not app.checkbox[0].value and len(app.dataframe)==2
    app.selectbox(key="scenario").select("india_fani").run()
    assert not app.exception and not app.dataframe and app.warning
    app.selectbox(key="scenario").select("cyclone").run()
    assert not app.file_uploader and len(app.dataframe[0].value)==3
    assert any("Demo metrics only" in m.value for m in app.info)

