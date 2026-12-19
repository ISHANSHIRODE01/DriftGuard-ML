import pytest


@pytest.fixture(autouse=True)
def isolated_secrets(monkeypatch):
    monkeypatch.setenv("DG_SIGNING_KEY", "tests-only-" * 4)
    monkeypatch.setenv("DG_API_KEY", "test-client")
    monkeypatch.setenv("DG_ADMIN_KEY", "test-operator")
