from fastapi.testclient import TestClient

from src.api.app import app


def test_console_auth_and_preview():
    with TestClient(app) as client:
        assert client.get("/console/benchmark").status_code == 401
        client.headers["X-API-Key"] = "test-client"
        assert client.get("/console/benchmark").json()["timeline"]
        record = dict(nswprice=.1, nswdemand=.3, vicprice=.2, vicdemand=.5,
                      transfer=.7, period=.3, day=4)
        result = client.post("/console/preview", json=record).json()
        assert 0 <= result["predictions"][0]["probability_up"] <= 1


def test_console_reports():
    with TestClient(app, headers={"X-API-Key": "test-client"}) as client:
        def post(**body):
            return client.post("/console/compare", json=body)

        assert post().status_code == 422
        assert post(example=True).json()["reference"]["rows"] == 400
        assert post(example=True, selected=["converted"], target="converted").status_code == 422
        result = post(example=True, selected=["visits"], name="<script>").json()
        assert result["report"]["flagged"] == 1
        assert "&lt;script&gt;" in result["html"]
        assert post(reference="x\n1", incoming="x\n2", selected=["x"]).json()["report"]["skipped"] == 1