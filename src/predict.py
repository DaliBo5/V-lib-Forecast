"""Prédictions à partir des dernières données disponibles (utilisé par l'API et le dashboard)."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import HORIZONS, MODELS_DIR, PROCESSED_DIR
from src.features.build import build_dataset
from src.io import load_table

log = logging.getLogger(__name__)

HISTORY_HOURS = 168 + 24 + 6   # assez d'historique pour "même heure la semaine dernière"


class Predictor:
    def __init__(self, models_dir: Path = MODELS_DIR, processed_dir: Path = PROCESSED_DIR):
        self.bundles = {}
        for h in HORIZONS:
            path = models_dir / f"model_h{h}.joblib"
            if path.exists():
                self.bundles[h] = joblib.load(path)
        if not self.bundles:
            raise FileNotFoundError("Aucun modèle trouvé : lance d'abord `python -m src.models.train`.")
        self.processed_dir = processed_dir
        self.reload()

    # ------------------------------------------------------------------ données
    def reload(self) -> None:
        """(Re)charge l'historique horaire, les stations et la météo."""
        self.stations = load_table(self.processed_dir / "stations_clusters")
        hourly = load_table(self.processed_dir / "hourly", parse_dates=["ts"])
        self.last_ts = hourly["ts"].max()
        self.hourly = hourly[hourly["ts"] > self.last_ts - pd.Timedelta(hours=HISTORY_HOURS)]
        self.weather = self._load_weather()

    def _load_weather(self) -> pd.DataFrame | None:
        frames = []
        try:
            frames.append(load_table(self.processed_dir / "weather", parse_dates=["ts"]))
        except FileNotFoundError:
            pass
        if os.environ.get("VELIB_OFFLINE") != "1":
            try:  # prévisions météo des prochaines heures
                from src.data.weather import fetch_recent_and_forecast
                frames.insert(0, fetch_recent_and_forecast(past_days=2, forecast_days=2))
            except Exception as err:
                log.warning("Prévision météo indisponible : %s", err)
        if not frames:
            return None
        return pd.concat(frames).drop_duplicates("ts", keep="first")

    # ------------------------------------------------------------------ prédictions
    @property
    def horizons(self) -> list[int]:
        return sorted(self.bundles)

    def predict_latest(self, horizon: int, station_ids: list | None = None) -> pd.DataFrame:
        if horizon not in self.bundles:
            raise KeyError(f"Horizon {horizon} h non disponible (choix : {self.horizons})")
        b = self.bundles[horizon]
        ds = build_dataset(self.hourly, self.stations, self.weather, horizon, b["profile"])
        ds = ds[(ds["ts"] == self.last_ts) & ds["lag0"].notna()]
        if station_ids is not None:
            ds = ds[ds["station_id"].isin(station_ids)]
        pred = np.clip(b["model"].predict(ds[b["features"]]), 0, ds["capacity"].to_numpy())
        out = ds[["station_id", "ts", "target_ts", "lag0", "capacity"]].rename(
            columns={"lag0": "bikes_now", "ts": "from_ts"})
        out["bikes_pred"] = pred.round(1)
        out["fill_pred"] = (pred / out["capacity"]).round(3)
        out["risk_empty"] = pred <= 1.5
        out["risk_full"] = pred >= out["capacity"] - 1.5
        return out.merge(self.stations[["station_id", "name", "lat", "lon", "cluster_name"]], on="station_id")

    def history(self, station_id: int, days: int = 7) -> pd.DataFrame:
        h = self.hourly[self.hourly["station_id"] == station_id]
        return h[h["ts"] > self.last_ts - pd.Timedelta(days=days)][["ts", "bikes"]]
