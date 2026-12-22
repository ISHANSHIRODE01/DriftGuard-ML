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


def test_csv_workspace_runs_without_backend(monkeypatch):
    monkeypatch.setenv("DG_API_URL", "http://testserver")
    monkeypatch.setenv("DG_API_KEY", "key")
    monkeypatch.setattr("httpx.Client", lambda **kwargs: (_ for _ in ()).throw(ValueError()))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "dashboard/app.py")).run(timeout=20)
    next(x for x in app.segmented_control if x.label == "Workspace").set_value("Compare CSVs").run()
    next(x for x in app.button if x.label == "Try sample data").click().run(timeout=20)
    assert not app.exception and not app.error
    assert app.session_state["csv_workspaces"]["Sample activity"]["report"]["flagged"] == 2
    assert len(app.metric) == 3
    next(x for x in app.checkbox if "Remove this project" in x.label).check().run()
    next(x for x in app.button if x.label == "Remove project").click().run()
    assert not app.exception and not app.session_state["csv_workspaces"]
