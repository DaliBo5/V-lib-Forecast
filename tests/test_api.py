"""Tests de l'API (nécessitent fastapi + httpx et des modèles entraînés : `make demo`)."""
import os
from pathlib import Path

import pytest

os.environ.setdefault("VELIB_OFFLINE", "1")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "models" / "model_h1.joblib").exists():
    pytest.skip("modèles absents : lance `make demo` d'abord", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_one_and_all(client):
    sid = client.get("/stations").json()[0]["station_id"]
    r = client.get("/predict", params={"station_id": sid, "horizon": 3})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["bikes_pred"] <= body["capacity"]
    assert len(client.get("/predict/all", params={"horizon": 24}).json()) > 0


def test_bad_inputs(client):
    assert client.get("/predict", params={"station_id": 1, "horizon": 7}).status_code == 400
    assert client.get("/predict", params={"station_id": -1, "horizon": 1}).status_code == 404
