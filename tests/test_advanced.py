import pytest
from engine import encoders, service
from engine.analysis import analyze
from streamlit.testing.v1 import AppTest


def test_advanced_switch(tmp_path, monkeypatch):
    if not all(encoders.encoder(n)[0] for n in (encoders.DINO, encoders.BGE, encoders.VISION, encoders.TEXT)):
        pytest.skip("Local snapshots required")
    monkeypatch.setattr(service, "DATABASE", tmp_path / "runs.sqlite")
    app = AppTest.from_file(str(service.ROOT/"app.py"), default_timeout=120).run()

    def first():
        assert not app.exception and not app.error
        return next(iter(app.session_state["runs"].values())).rows[0]

    initial = first()
    assert "MiniLM" in initial["text_method"]
    app.toggle(key="advanced_models").set_value(True).run()
    row = first()
    assert "DINOv2" in row["image_method"] and "BGE" in row["text_method"]
    assert len(row["patch_distances"]) == 16 and "clip_delta" in row
    assert row["image_contribution"] + row["text_contribution"] == pytest.approx(row["priority_score"])
    for label in ("Image Analysis", "AI Text Analysis", "Evidence Fusion", "Download Centre"):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception and not app.error
    assert "dl_response" in [d.key for d in app.get("download_button")]
    app.toggle(key="advanced_models").set_value(False).run()
    assert first()["priority_score"] == pytest.approx(initial["priority_score"])
    assert first()["image_method"] == initial["image_method"]


def test_encoder_fallback(monkeypatch):
    old = encoders.encoder
    if not all(old(n)[0] for n in (encoders.VISION, encoders.TEXT)):
        pytest.skip("Legacy snapshots required")
    monkeypatch.setattr(encoders, "encoder", lambda n: (None, "test") if n in (encoders.DINO, encoders.BGE) else old(n))
    token = encoders.advanced.set(True)
    try:
        row = analyze(dict(before_image_path="assets/scenes/before.png", image_path="assets/scenes/water.png",
                           report="urgent rescue people trapped"), True)
        assert "CLIP" in row["image_method"] and "MiniLM" in row["text_method"]
        assert "unavailable" in row["explanation"]
    finally:
        encoders.advanced.reset(token)
