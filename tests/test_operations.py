import uuid

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app as web
from src.data.loader import FEATURES
from src.db.repository import DriftRepository
from src.models.trainer import train_model
from src.pipeline.monitor import DriftMonitor, MonitorConfig


@pytest.fixture
def service(tmp_path, monkeypatch):
    repo = DriftRepository(f"sqlite:///{tmp_path/'ops.db'}")
    repo.create_schema()
    monkeypatch.setattr(web, "_repo", repo)
    web._recent.clear()
    X = pd.DataFrame(np.random.default_rng(45).random((300, 7)), columns=FEATURES)
    X.day = 3
    y = (X.nswprice > .5).astype(int)
    for v in (1, 2):
        m = train_model(X, y, v, tmp_path, n_estimators=3, log_to_mlflow=False)
        mid = repo.register_model(v, m.algorithm, m.n_train_rows, 1, m.val_accuracy,
                                  m.val_f1, m.val_roc_auc, m.artifact_path)
        repo.promote(mid, "test")
    with TestClient(web.app, headers={"X-API-Key": "test-client"}) as client:
        try:
            yield client, {"records": [X.iloc[0].to_dict()]}
        finally:
            repo.engine.dispose()


def test_delayed_outcomes(service):
    client, payload = service
    assert client.post("/predict", json={"records":[]}).status_code == 422
    res = client.post("/predict", json=payload)
    assert res.headers["X-Trace-ID"] and res.headers["X-Request-ID"]
    uid = res.json()["predictions"][0]["prediction_id"]
    assert client.get("/operations").json()["pending"] == 1
    for label, code in [(0,200),(0,200),(1,409)]:
        assert client.post("/labels/"+uid,json={"label":label}).status_code == code
    state = client.get("/operations").json()
    assert state["pending"] == 0 and state["outcomes"][0]["count"] == 1
    assert client.post(f"/labels/{uuid.uuid4()}",json={"label":0}).status_code == 404


def test_rollback_and_integrity(service, tmp_path):
    client, payload = service
    body = {"version":1, "reason":"recovery"}
    assert client.post("/rollback",json=body).status_code == 403
    assert client.post("/rollback", json={"version":1, "reason":"   "},
                       headers={"X-Admin-Key":"test-operator"}).status_code == 422
    result = client.post("/rollback",json=body,headers={"X-Admin-Key":"test-operator"})
    assert result.json()["version"] == 1
    path = tmp_path / "model_v1.joblib"
    path.write_bytes(path.read_bytes()+b"damage")
    assert client.get("/readyz").status_code == 503
    assert client.post("/predict",json=payload).status_code == 503
    assert client.get("/operations").json()["alerts"]


def test_quota(service, monkeypatch):
    client, _ = service
    monkeypatch.setenv("DG_RATE", "1")
    assert client.get("/models", headers={"X-API-Key":"wrong"}).status_code == 401
    assert client.get("/metrics").status_code == 200
    assert client.get("/models").status_code == 429


@pytest.mark.parametrize("wins", [True,False])
def test_two_windows(wins):
    from types import SimpleNamespace
    from unittest.mock import Mock
    monitor = DriftMonitor(Mock(), MonitorConfig())
    batch = SimpleNamespace(index=4, X=None, y=pd.Series(np.ones(300)),raw=pd.DataFrame({"a":[1]}))
    monitor.champion = Mock()
    monitor.champion.predict.return_value = np.zeros(300)
    candidate = SimpleNamespace(version=2,model=Mock(),val_accuracy=.8)
    candidate.model.predict.return_value = np.ones(300) if wins else np.zeros(300)
    monitor.pending = (candidate,2,[batch],[])
    assert not monitor._compare(batch)[0]
    batch.index += 1
    assert monitor._compare(batch)[0] == wins
    assert monitor.repo.promote.called == wins


def test_migration_roundtrip(tmp_path, monkeypatch):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import inspect
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path/'migration.db'}")
    cfg = Config("alembic.ini")
    repo = DriftRepository()
    try:
        command.upgrade(cfg, "head")
        command.downgrade(cfg, "base")
        assert "observations" not in inspect(repo.engine).get_table_names()
        command.upgrade(cfg, "head")
        assert "observations" in inspect(repo.engine).get_table_names()
    finally:
        repo.engine.dispose()



def test_preview_does_not_create_pending_outcomes(service):
    client, payload = service
    preview = client.post("/predict?preview=true", json=payload).json()
    prediction = preview["predictions"][0]
    assert prediction["prediction_id"] is None
    assert client.get("/operations").json()["pending"] == 0
    saved = client.post("/predict", json=payload).json()["predictions"][0]
    assert prediction["probability_up"] == saved["probability_up"]
    assert prediction["prediction"] == saved["prediction"]


def test_archive_restart_and_integrity(service, tmp_path, monkeypatch):
    from src.db.archive import restore_promoted
    from src.db.models import ModelArchive

    client, payload = service
    monkeypatch.setenv("DG_ARTIFACTS", str(tmp_path))
    repo = web.repo()
    restore_promoted(repo)
    for path in tmp_path.glob("model_v*.*"):
        path.unlink()
    restore_promoted(repo)
    assert client.get("/readyz").json()["version"] == 2
    assert client.post("/rollback", headers={"X-Admin-Key": "test-operator"},
                       json={"version": 1, "reason": "restore test"}).status_code == 200
    assert client.post("/predict", json=payload).json()["model_version"] == 1
    path = tmp_path / "model_v1.joblib"
    path.unlink()
    with repo.session() as session:
        session.get(ModelArchive, 1).manifest = b"{}"
    with pytest.raises((ValueError, KeyError)):
        restore_promoted(repo)
    assert not path.exists()


def test_dashboard_save_and_outcome(service, monkeypatch):
    monkeypatch.setenv("DG_STREAMLIT_WRITES", "1")
    import httpx
    from contextlib import nullcontext
    from streamlit.testing.v1 import AppTest

    client, _ = service
    monkeypatch.setenv("DG_API_URL", "http://testserver")
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: nullcontext(client))
    monkeypatch.setattr(httpx, "post", client.post)
    app = AppTest.from_file("../dashboard/app.py").run(timeout=20)
    assert not app.exception and not app.error
    assert client.get("/operations").json()["pending"] == 0
    next(b for b in app.button if b.label == "Save prediction").click().run()
    assert not app.exception
    assert client.get("/operations").json()["pending"] == 1
    app.radio[0].set_value("Above average").run()
    next(b for b in app.button if b.label == "Submit outcome").click().run()
    assert not app.exception and not app.error
    state = client.get("/operations").json()
    assert state["pending"] == 0 and state["outcomes"][0]["count"] == 1


def test_monitoring_snapshot_reused_and_invalidated(service):
    client, payload = service
    def read():
        return client.get("/monitoring/snapshot").raise_for_status().json()
    first = read()
    assert read() == first
    client.post("/predict?preview=true", json=payload).raise_for_status()
    assert read() == first
    uid = client.post("/predict", json=payload).json()["predictions"][0]["prediction_id"]
    assert read()["state"]["pending"] == 1
    client.post("/labels/" + uid, json={"label": 1}).raise_for_status()
    assert read()["state"]["pending"] == 0


def test_background_monitor_serves_cached_read_during_refresh(service):
    from threading import Event, Thread
    from src.api.monitoring import Monitor
    monitor = Monitor(30)
    repository = web.repo()
    old = monitor.read(repository)
    started, release = Event(), Event()
    collect = monitor.collect

    def delayed(source):
        started.set()
        release.wait(2)
        collect(source)

    monitor.collect = delayed
    # Trigger one background cycle without depending on the scheduler's timing.
    from unittest.mock import Mock
    monitor.stop.wait = Mock(side_effect=[False, True])
    thread = Thread(target=monitor.run)
    thread.start()
    try:
        assert started.wait(1)
        assert monitor.read(repository) is old
    finally:
        monitor.stop.set()
        release.set()
        thread.join(3)
    assert monitor.current is not old
    assert not thread.is_alive()


def test_streamlit_is_read_only_by_default(service, monkeypatch):
    import httpx
    from contextlib import nullcontext
    from streamlit.testing.v1 import AppTest

    client, _ = service
    monkeypatch.delenv("DG_STREAMLIT_WRITES", raising=False)
    monkeypatch.setenv("DG_API_URL", "http://testserver")
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: nullcontext(client))
    monkeypatch.setattr(httpx, "post", client.post)
    app = AppTest.from_file("../dashboard/app.py").run(timeout=20)
    assert not app.exception and app.session_state.source == "http://testserver"
    assert not {"Save prediction", "Submit outcome", "Restore model"} & {b.label for b in app.button}
    assert client.get("/operations").json()["pending"] == 0


def test_restore_database_and_signed_models(service, tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from src.db.archive import restore_promoted

    client, payload = service
    monkeypatch.setenv("DG_ARTIFACTS", str(tmp_path))
    restore_promoted(web.repo())
    saved = client.post("/predict", json=payload).json()
    uid = saved["predictions"][0]["prediction_id"]
    target = tmp_path / "recovered.db"
    with closing(sqlite3.connect(tmp_path / "ops.db")) as source, closing(sqlite3.connect(target)) as copy:
        source.backup(copy)
        assert copy.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    recovered = DriftRepository(f"sqlite:///{target}")
    try:
        for path in tmp_path.glob("model_v*.*"):
            path.unlink()
        monkeypatch.setattr(web, "_repo", recovered)
        web._cache.clear()
        restore_promoted(recovered)
        assert client.get("/readyz").json()["version"] == saved["model_version"]
        result = client.post("/predict?preview=true", json=payload).json()
        assert result["predictions"][0]["probability_up"] == saved["predictions"][0]["probability_up"]
        assert client.post(f"/labels/{uid}", json={"label": 1}).status_code == 200
        assert client.get("/operations").json()["pending"] == 0
    finally:
        recovered.engine.dispose()
