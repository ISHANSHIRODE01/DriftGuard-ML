from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_standalone_dashboard(monkeypatch):
    monkeypatch.delenv("DG_API_URL", raising=False)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "dashboard/dashboard.py")).run(timeout=20)
    assert not app.exception and not app.error
    assert app.session_state["source"] is None
    assert len(app.tabs) == 5
    first = app.session_state["result"][2]["predictions"][0]
    app.number_input(key="nswprice").set_value(0.001)
    next(btn for btn in app.button if btn.label == "Run prediction").click().run()
    assert not app.exception and not app.error
    assert app.session_state["result"][2]["predictions"][0] != first
    assert not any("Restore model" in btn.label for btn in app.button)
