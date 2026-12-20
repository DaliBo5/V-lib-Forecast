"""Météo horaire à Paris via Open-Meteo (gratuit, sans clé).

- Historique : archive-api.open-meteo.com (disponible avec quelques jours de décalage) ;
- Jours récents + prévisions : api.open-meteo.com avec past_days (jusqu'à 92 jours).

Pour l'entraînement on utilise la météo observée ; en production, la météo prévue.
C'est une petite approximation (les prévisions sont moins exactes) à mentionner dans le README.

Usage : python -m src.data.weather --start 2026-11-01 --end 2026-12-15
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta

import pandas as pd
import requests

from src.config import PARIS_LAT, PARIS_LON, PROCESSED_DIR, TIMEZONE
from src.io import save_table

log = logging.getLogger(__name__)

HOURLY_VARS = ["temperature_2m", "precipitation", "wind_speed_10m"]
RENAME = {"temperature_2m": "temp", "precipitation": "precip", "wind_speed_10m": "wind"}
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def _to_frame(payload: dict) -> pd.DataFrame:
    h = payload["hourly"]
    df = pd.DataFrame({"ts": pd.to_datetime(h["time"])} | {RENAME[v]: h[v] for v in HOURLY_VARS})
    return df.dropna(subset=["temp"])


def fetch_archive(start: date, end: date) -> pd.DataFrame:
    params = {"latitude": PARIS_LAT, "longitude": PARIS_LON, "start_date": start.isoformat(),
              "end_date": end.isoformat(), "hourly": ",".join(HOURLY_VARS), "timezone": TIMEZONE}
    r = requests.get(ARCHIVE_URL, params=params, timeout=30)
    r.raise_for_status()
    return _to_frame(r.json())


def fetch_recent_and_forecast(past_days: int = 92, forecast_days: int = 3) -> pd.DataFrame:
    params = {"latitude": PARIS_LAT, "longitude": PARIS_LON, "past_days": past_days,
              "forecast_days": forecast_days, "hourly": ",".join(HOURLY_VARS), "timezone": TIMEZONE}
    r = requests.get(FORECAST_URL, params=params, timeout=30)
    r.raise_for_status()
    return _to_frame(r.json())


def fetch_weather(start: date, end: date) -> pd.DataFrame:
    """Combine archive (période ancienne) et prévisions (jours récents + à venir)."""
    frames = []
    archive_end = min(end, date.today() - timedelta(days=6))
    if start <= archive_end:
        frames.append(fetch_archive(start, archive_end))
    frames.append(fetch_recent_and_forecast())
    df = pd.concat(frames).drop_duplicates("ts", keep="first").sort_values("ts")
    return df[df["ts"] >= pd.Timestamp(start)].reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=date.fromisoformat, required=True)
    p.add_argument("--end", type=date.fromisoformat, default=date.today())
    a = p.parse_args()
    path = save_table(fetch_weather(a.start, a.end), PROCESSED_DIR / "weather")
    log.info("Météo enregistrée dans %s", path)


if __name__ == "__main__":
    main()
