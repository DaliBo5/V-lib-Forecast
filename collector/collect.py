"""Collecte d'un instantané de l'état des stations Vélib' Métropole (flux GBFS).

Chaque exécution :
  1. télécharge station_status.json (état temps réel) ;
  2. l'aplatit en un tableau (une ligne par station) ;
  3. l'enregistre dans data/raw/status/AAAA-MM-JJ/HHMMSS.csv.gz ;
  4. met à jour data/raw/stations.csv (nom, position, capacité).

Usage :
    python -m collector.collect                 # un instantané
    python -m collector.collect --loop 600      # un instantané toutes les 10 min
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://velib-metropole-opendata.smovengo.cloud/opendata/Velib_Metropole"
STATUS_URL = f"{BASE_URL}/station_status.json"
INFO_URL = f"{BASE_URL}/station_information.json"

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

log = logging.getLogger("collector")


def fetch_json(url: str, retries: int = 3, timeout: int = 20) -> dict:
    """Télécharge un flux JSON avec quelques tentatives en cas d'erreur réseau."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "velib-forecast/1.0"})
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as err:
            last_err = err
            log.warning("Tentative %d/%d échouée pour %s : %s", attempt, retries, url, err)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Impossible de récupérer {url}") from last_err


def _bike_types(types: list | dict | None) -> tuple[int | None, int | None]:
    """Le flux Vélib' donne [{"mechanical": n}, {"ebike": m}] ; on gère aussi un dict."""
    mech = ebike = None
    if isinstance(types, dict):
        types = [types]
    for item in types or []:
        if not isinstance(item, dict):
            continue
        if "mechanical" in item:
            mech = item["mechanical"]
        if "ebike" in item:
            ebike = item["ebike"]
    return mech, ebike


def parse_status(payload: dict, snapshot_ts: datetime) -> pd.DataFrame:
    """Aplatit station_status.json en DataFrame (une ligne par station)."""
    rows = []
    for s in payload.get("data", {}).get("stations", []):
        mech, ebike = _bike_types(s.get("num_bikes_available_types"))
        rows.append(
            {
                "snapshot_ts": snapshot_ts.isoformat(),
                "station_id": s.get("station_id"),
                "station_code": s.get("stationCode"),
                "num_bikes_available": s.get("num_bikes_available", s.get("numBikesAvailable")),
                "num_mechanical": mech,
                "num_ebike": ebike,
                "num_docks_available": s.get("num_docks_available", s.get("numDocksAvailable")),
                "is_installed": s.get("is_installed"),
                "is_renting": s.get("is_renting"),
                "is_returning": s.get("is_returning"),
                "last_reported": s.get("last_reported"),
            }
        )
    return pd.DataFrame(rows)


def parse_information(payload: dict) -> pd.DataFrame:
    """Aplatit station_information.json (caractéristiques fixes des stations)."""
    rows = [
        {
            "station_id": s.get("station_id"),
            "station_code": s.get("stationCode"),
            "name": s.get("name"),
            "lat": s.get("lat"),
            "lon": s.get("lon"),
            "capacity": s.get("capacity"),
        }
        for s in payload.get("data", {}).get("stations", [])
    ]
    return pd.DataFrame(rows)


def collect_once(raw_dir: Path = RAW_DIR, refresh_info: bool = True) -> Path:
    """Prend un instantané et l'écrit sur disque. Renvoie le chemin du fichier."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    status = parse_status(fetch_json(STATUS_URL), now)
    if status.empty:
        raise RuntimeError("Flux station_status vide : instantané ignoré.")

    out_dir = raw_dir / "status" / now.strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{now.strftime('%H%M%S')}.csv.gz"
    status.to_csv(out_path, index=False, compression="gzip")
    log.info("%d stations enregistrées dans %s", len(status), out_path)

    info_path = raw_dir / "stations.csv"
    if refresh_info or not info_path.exists():
        info = parse_information(fetch_json(INFO_URL))
        if not info.empty:
            info.to_csv(info_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loop", type=int, default=0, help="Intervalle en secondes (0 = une seule collecte)")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.loop <= 0:
        collect_once(args.raw_dir)
        return
    n = 0
    while True:
        try:
            # Les infos stations changent rarement : on les rafraîchit une fois par heure environ.
            collect_once(args.raw_dir, refresh_info=(n % max(1, 3600 // args.loop) == 0))
        except Exception as err:  # on ne veut jamais arrêter la boucle
            log.error("Collecte échouée : %s", err)
        n += 1
        time.sleep(args.loop)


if __name__ == "__main__":
    main()
