"""Génère des données Vélib' *synthétiques* au même format que le collecteur.

But : tester tout le pipeline (chargement -> modèles -> API -> dashboard) avant d'avoir
accumulé assez de vraies données. Les chiffres obtenus sur ces données ne doivent PAS
être présentés comme des résultats : ce ne sont pas des données réelles.

Quatre profils de stations sont simulés :
  - résidentielle : se vide le matin en semaine, se remplit le soir ;
  - bureaux       : l'inverse ;
  - loisirs       : se remplit l'après-midi les jours non travaillés ;
  - mixte         : variations faibles.
La pluie réduit l'usage (le remplissage revient vers sa valeur moyenne).

Usage : python -m src.data.synthetic --stations 150 --days 42
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, PROCESSED_DIR
from src.features.calendar import french_holidays
from src.io import save_table

log = logging.getLogger(__name__)

H = np.arange(25)  # 0..24 pour interpoler en boucle
PROFILES = {
    #               0h                          6h                                12h                               18h                          24h
    "residential": ([.80,.82,.84,.85,.85,.84,.80,.60,.30,.22,.22,.24,.26,.27,.27,.28,.30,.40,.58,.70,.76,.78,.79,.80,.80],
                    [.75,.77,.78,.78,.78,.78,.77,.74,.70,.62,.55,.48,.44,.42,.42,.44,.48,.54,.60,.66,.70,.72,.74,.75,.75]),
    "business":    ([.18,.17,.16,.16,.16,.17,.20,.40,.72,.85,.86,.84,.80,.82,.84,.83,.75,.50,.28,.22,.20,.19,.18,.18,.18],
                    [.25,.25,.25,.25,.25,.25,.25,.26,.28,.30,.32,.33,.33,.33,.32,.31,.30,.29,.28,.27,.26,.26,.25,.25,.25]),
    "leisure":     ([.45,.45,.46,.46,.46,.46,.45,.44,.42,.42,.44,.48,.52,.54,.55,.56,.55,.52,.50,.48,.47,.46,.45,.45,.45],
                    [.40,.40,.40,.40,.40,.40,.40,.40,.42,.48,.58,.68,.76,.82,.85,.85,.82,.74,.62,.52,.46,.43,.41,.40,.40]),
    "mixed":       ([.50,.51,.52,.52,.52,.52,.50,.46,.42,.44,.48,.50,.52,.53,.53,.52,.50,.47,.46,.48,.50,.51,.51,.50,.50],
                    [.50,.50,.50,.50,.50,.50,.50,.50,.49,.48,.48,.49,.50,.50,.51,.51,.51,.50,.50,.50,.50,.50,.50,.50,.50]),
}
TYPE_WEIGHTS = {"residential": .40, "business": .25, "leisure": .15, "mixed": .20}


def make_stations(n: int, rng: np.random.Generator) -> pd.DataFrame:
    types = rng.choice(list(TYPE_WEIGHTS), size=n, p=list(TYPE_WEIGHTS.values()))
    return pd.DataFrame({
        "station_id": rng.choice(np.arange(10_000_000, 99_999_999), size=n, replace=False),
        "station_code": [f"{i:05d}" for i in range(n)],
        "name": [f"Station test {i:03d}" for i in range(n)],
        "lat": 48.8566 + rng.normal(0, 0.025, n),
        "lon": 2.3522 + rng.normal(0, 0.04, n),
        "capacity": rng.integers(18, 65, n),
        "sim_type": types,
        "sim_amp": rng.uniform(0.7, 1.15, n),       # amplitude propre à la station
        "sim_offset": rng.normal(0, 0.05, n),       # décalage propre à la station
    })


def make_weather(index: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    hours = pd.date_range(index.min().floor("h"), index.max().ceil("h"), freq="h")
    n = len(hours)
    day_frac = np.arange(n) / 24
    temp = 14 - 0.12 * day_frac + 4 * np.sin(2 * np.pi * (hours.hour - 9) / 24) + rng.normal(0, 1.2, n).cumsum() * 0.05
    rainy = np.zeros(n, dtype=bool)
    for i in range(1, n):  # chaîne de Markov : périodes pluvieuses de quelques heures
        rainy[i] = rng.random() < (0.80 if rainy[i - 1] else 0.04)
    precip = np.where(rainy, rng.gamma(1.5, 0.8, n), 0.0)
    wind = np.clip(rng.normal(14, 5, n), 0, None)
    return pd.DataFrame({"ts": hours, "temp": temp.round(1), "precip": precip.round(1), "wind": wind.round(1)})


def simulate(n_stations: int = 150, days: int = 42, end: str | None = None, seed: int = 42):
    rng = np.random.default_rng(seed)
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.now().normalize()
    idx = pd.date_range(end_ts - pd.Timedelta(days=days), end_ts, freq="10min", inclusive="left")
    stations = make_stations(n_stations, rng)
    weather = make_weather(idx, rng)

    hour_float = idx.hour + idx.minute / 60
    holidays = {d for y in range(idx.year.min(), idx.year.max() + 1) for d in french_holidays(y)}
    offday = (idx.dayofweek >= 5) | pd.Index(idx.date).isin(holidays)
    w = weather.set_index("ts").reindex(idx.floor("h"))
    rain_damp = np.clip(w["precip"].to_numpy() / 2.0, 0, 0.6)   # 0 = pas d'effet, 0.6 = usage très réduit
    cold_damp = np.clip((8 - w["temp"].to_numpy()) / 20, 0, 0.3)
    damp = np.clip(rain_damp + cold_damp, 0, 0.7)

    frames = []
    for st in stations.itertuples():
        work, off = (np.interp(hour_float, H, np.array(p)) for p in PROFILES[st.sim_type])
        base = np.where(offday, off, work)
        mean_level = base.mean()
        ratio = mean_level + (base - mean_level) * st.sim_amp * (1 - damp) + st.sim_offset
        noise = np.zeros(len(idx))
        eps = rng.normal(0, 0.025, len(idx))
        for i in range(1, len(idx)):  # bruit AR(1) : les écarts persistent quelques heures
            noise[i] = 0.97 * noise[i - 1] + eps[i]
        ratio = np.clip(ratio + noise, 0, 1)
        bikes = np.clip(np.round(ratio * st.capacity), 0, st.capacity).astype(int)
        ebike = rng.binomial(bikes, 0.35)
        installed = np.ones(len(idx), dtype=int)
        if rng.random() < 0.05:  # quelques stations en maintenance une demi-journée
            s = rng.integers(0, len(idx) - 72)
            installed[s:s + 72] = 0
        frames.append(pd.DataFrame({
            "snapshot_ts": idx.tz_localize("Europe/Paris", ambiguous="NaT", nonexistent="NaT").tz_convert("UTC"),
            "station_id": st.station_id, "station_code": st.station_code,
            "num_bikes_available": bikes, "num_mechanical": bikes - ebike, "num_ebike": ebike,
            "num_docks_available": st.capacity - bikes, "is_installed": installed,
            "is_renting": installed, "is_returning": installed,
        }))
    status = pd.concat(frames, ignore_index=True).dropna(subset=["snapshot_ts"])
    return status, stations, weather


def write(status: pd.DataFrame, stations: pd.DataFrame, weather: pd.DataFrame, raw_dir: Path) -> None:
    status_dir = raw_dir / "status"
    day = status["snapshot_ts"].dt.strftime("%Y-%m-%d")
    for d, part in status.groupby(day):
        out = status_dir / d
        out.mkdir(parents=True, exist_ok=True)
        part.assign(snapshot_ts=part["snapshot_ts"].map(lambda t: t.isoformat())).to_csv(
            out / "synthetic.csv.gz", index=False, compression="gzip")
    stations.drop(columns=[c for c in stations if c.startswith("sim_")]).to_csv(raw_dir / "stations.csv", index=False)
    # profil "vérité" gardé à part pour l'analyse (non utilisé par le modèle)
    stations[["station_id", "sim_type"]].rename(columns={"sim_type": "true_type"}).to_csv(raw_dir / "true_types.csv", index=False)
    save_table(weather, PROCESSED_DIR / "weather")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--stations", type=int, default=150)
    p.add_argument("--days", type=int, default=42)
    p.add_argument("--end", default=None, help="date de fin AAAA-MM-JJ (défaut : aujourd'hui)")
    p.add_argument("--raw-dir", type=Path, default=DATA_DIR / "synthetic" / "raw")
    a = p.parse_args()
    status, stations, weather = simulate(a.stations, a.days, a.end)
    write(status, stations, weather, a.raw_dir)
    log.info("%d relevés synthétiques écrits dans %s", len(status), a.raw_dir)


if __name__ == "__main__":
    main()
