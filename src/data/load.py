"""Transforme les instantanés bruts (toutes les ~10 min) en série horaire par station.

Entrée  : data/raw/status/**/*.csv.gz  +  data/raw/stations.csv
Sortie  : data/processed/hourly.(parquet|csv.gz)   colonnes : station_id, ts, bikes, mechanical, ebike, docks
          data/processed/stations.(parquet|csv.gz)

Choix :
- l'heure est exprimée en heure locale de Paris (les usages suivent l'heure locale) ;
- la valeur horaire est la moyenne des relevés de l'heure ;
- les stations non installées (is_installed = 0) sont ignorées ;
- les trous de collecte de 2 h maximum sont comblés par la dernière valeur connue.

Usage : python -m src.data.load
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import MAX_FFILL_HOURS, PROCESSED_DIR, RAW_DIR, TIMEZONE
from src.io import save_table

log = logging.getLogger(__name__)

STATUS_COLS = ["snapshot_ts", "station_id", "num_bikes_available", "num_mechanical",
               "num_ebike", "num_docks_available", "is_installed"]


def read_raw_status(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    files = sorted((raw_dir / "status").rglob("*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"Aucun fichier dans {raw_dir / 'status'}")
    log.info("Lecture de %d fichiers bruts", len(files))
    frames = [pd.read_csv(f, usecols=lambda c: c in STATUS_COLS) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df["snapshot_ts"] = pd.to_datetime(df["snapshot_ts"], utc=True, format="ISO8601")
    return df


def to_hourly(raw: pd.DataFrame, max_ffill: int = MAX_FFILL_HOURS) -> pd.DataFrame:
    df = raw.copy()
    if "is_installed" in df:
        df = df[df["is_installed"].fillna(1).astype(int) == 1]
    df["ts"] = df["snapshot_ts"].dt.tz_convert(TIMEZONE).dt.tz_localize(None).dt.floor("h")
    agg = (
        df.groupby(["station_id", "ts"], as_index=False)
        .agg(bikes=("num_bikes_available", "mean"),
             mechanical=("num_mechanical", "mean"),
             ebike=("num_ebike", "mean"),
             docks=("num_docks_available", "mean"))
    )
    return complete_grid(agg, max_ffill)


def complete_grid(hourly: pd.DataFrame, max_ffill: int = MAX_FFILL_HOURS) -> pd.DataFrame:
    """Une ligne par (station, heure) sur toute la période ; petits trous comblés."""
    hours = pd.date_range(hourly["ts"].min(), hourly["ts"].max(), freq="h")
    grid = pd.MultiIndex.from_product([hourly["station_id"].unique(), hours], names=["station_id", "ts"])
    out = hourly.set_index(["station_id", "ts"]).reindex(grid).sort_index()
    value_cols = [c for c in out.columns]
    out[value_cols] = out.groupby(level="station_id")[value_cols].ffill(limit=max_ffill)
    return out.reset_index()


def load_stations(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    st = pd.read_csv(raw_dir / "stations.csv")
    st = st.drop_duplicates("station_id", keep="last")
    st["capacity"] = st["capacity"].clip(lower=1)
    return st[["station_id", "name", "lat", "lon", "capacity"]]


def main() -> None:
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR,
                   help="dossier des données brutes (data/synthetic/raw pour la démo)")
    a = p.parse_args()
    hourly = to_hourly(read_raw_status(a.raw_dir))
    stations = load_stations(a.raw_dir)
    hourly = hourly[hourly["station_id"].isin(stations["station_id"])]
    p1 = save_table(hourly, PROCESSED_DIR / "hourly")
    p2 = save_table(stations, PROCESSED_DIR / "stations")
    log.info("%d lignes horaires, %d stations, du %s au %s -> %s, %s",
             len(hourly), hourly["station_id"].nunique(), hourly["ts"].min(), hourly["ts"].max(), p1, p2)


if __name__ == "__main__":
    main()
