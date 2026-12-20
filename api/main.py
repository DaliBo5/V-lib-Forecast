"""API de prévision Vélib'.

Lancer :  uvicorn api.main:app --reload
Docs   :  http://localhost:8000/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.predict import Predictor

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = Predictor()
    yield
    state.clear()


app = FastAPI(
    title="Vélib' Forecast API",
    description="Prévision du nombre de vélos disponibles par station Vélib' (1 h, 3 h, 24 h).",
    version="1.0.0",
    lifespan=lifespan,
)


class Prediction(BaseModel):
    station_id: int
    name: str
    cluster_name: str
    from_ts: str
    target_ts: str
    capacity: int
    bikes_now: float
    bikes_pred: float
    fill_pred: float
    risk_empty: bool
    risk_full: bool


def _records(df) -> list[dict]:
    df = df.assign(from_ts=df["from_ts"].astype(str), target_ts=df["target_ts"].astype(str),
                   capacity=df["capacity"].astype(int))
    return df[list(Prediction.model_fields)].to_dict(orient="records")


@app.get("/health")
def health():
    p: Predictor = state["predictor"]
    return {"status": "ok", "horizons": p.horizons, "last_data": str(p.last_ts),
            "n_stations": int(len(p.stations))}


@app.get("/stations")
def stations():
    p: Predictor = state["predictor"]
    cols = ["station_id", "name", "lat", "lon", "capacity", "cluster_name"]
    return p.stations[cols].to_dict(orient="records")


@app.get("/predict", response_model=Prediction)
def predict_one(station_id: int, horizon: int = Query(1, description="Horizon en heures (1, 3 ou 24)")):
    p: Predictor = state["predictor"]
    if horizon not in p.horizons:
        raise HTTPException(400, f"horizon doit être parmi {p.horizons}")
    df = p.predict_latest(horizon, [station_id])
    if df.empty:
        raise HTTPException(404, f"Station {station_id} inconnue ou sans données récentes")
    return _records(df)[0]


@app.get("/predict/all", response_model=list[Prediction])
def predict_all(horizon: int = 1, only_risk: bool = Query(False, description="Seulement les stations à risque")):
    p: Predictor = state["predictor"]
    if horizon not in p.horizons:
        raise HTTPException(400, f"horizon doit être parmi {p.horizons}")
    df = p.predict_latest(horizon)
    if only_risk:
        df = df[df["risk_empty"] | df["risk_full"]]
    return _records(df)


@app.post("/reload")
def reload():
    """Recharge les données (à appeler après une nouvelle collecte / un nouveau `src.data.load`)."""
    state["predictor"].reload()
    return health()
