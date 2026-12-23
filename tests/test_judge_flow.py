from streamlit.testing.v1 import AppTest
from engine import service
from engine.response import response_pdf
from engine.isro import evaluate_against_reference
from frontend.records import ranked
from pathlib import Path
import tempfile
def test_judge(tmp_path,monkeypatch):
    monkeypatch.setattr(service,'DATABASE',tmp_path/'judge.sqlite')
    a=AppTest.from_file(str(service.ROOT/'app.py'),default_timeout=100).run()
    def check():
        assert not a.exception and not a.error
    check()
    a.selectbox(key="scenario").select("vijayawada_floods").run()
    check()
    result = a.session_state["runs"][("Local Analysis","vijayawada_floods")]
    rows = result.rows
    assert result.metrics["n"] == 5
    assert result.metrics["fused"]["f1"] == evaluate_against_reference(rows, "vijayawada_floods")["fused"]["f1"]
    a.selectbox(key='judge_zone').select('Ibrahimpatnam').run()
    a.button(key='load_zone').click().run()
    check()
    assert a.session_state['selected']=='Ibrahimpatnam' and a.warning
    for label in ('Return to map','Dashboard Overview','Inspect disagreement','Compare priority rankings','Model Evaluation','Download Centre'):
        next(b for b in a.button if b.label==label).click().run()
        check()
        if label=='Compare priority rankings':
            assert 'Image rank' in a.dataframe[0].value
        if label=='Model Evaluation':
            assert len(a.dataframe[0].value)==3
    minimum = int(max(r["confidence"] for r in rows))
    assert 0 < len(ranked(rows,minimum)) < len(rows)
    a.slider(key='minimum').set_value(minimum).run()
    check()
    assert 'dl_response' in [d.key for d in a.get('download_button')]
    assert "dl_csv_filtered" in [d.key for d in a.get("download_button")]
    assert response_pdf(rows,'vijayawada_floods',0,len(rows),'Local Analysis').startswith(b'%PDF-')

