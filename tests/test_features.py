import os
from datetime import date

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("VELIB_OFFLINE", "1")

from src.data.load import complete_grid, to_hourly  # noqa: E402
from src.data.synthetic import simulate  # noqa: E402
from src.features.build import FEATURES, build_dataset, compute_profile  # noqa: E402
from src.features.calendar import add_calendar_features, easter, french_holidays  # noqa: E402
from src.features.clustering import assign_clusters, fit_clusters, station_profiles  # noqa: E402


def test_easter_and_holidays():
    assert easter(2026) == date(2026, 4, 5)
    assert easter(2027) == date(2027, 3, 28)
    h = french_holidays(2026)
    assert date(2026, 5, 14) in h      # Ascension
    assert date(2026, 5, 25) in h      # lundi de Pentecôte
    assert date(2026, 11, 11) in h
    assert len(h) == 11


def test_calendar_features():
    df = pd.DataFrame({"ts": pd.to_datetime(["2026-11-11 08:00", "2026-11-14 18:00", "2026-11-12 08:00"])})
    out = add_calendar_features(df, "ts")
    assert out["is_holiday"].tolist() == [1, 0, 0]
    assert out["is_offday"].tolist() == [1, 1, 0]


def _toy_hourly(n_hours=24 * 10, n_stations=2):
    ts = pd.date_range("2026-10-01", periods=n_hours, freq="h")
    rows = [pd.DataFrame({"station_id": s, "ts": ts, "bikes": np.arange(n_hours, dtype=float) + 1000 * s})
            for s in range(n_stations)]
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("h", [1, 3, 24])
def test_build_dataset_alignment_no_leakage(h):
    hourly = _toy_hourly()
    stations = pd.DataFrame({"station_id": [0, 1], "capacity": 5000, "lat": 0, "lon": 0, "cluster": 0})
    ds = build_dataset(hourly, stations, None, h, compute_profile(hourly))
    row = ds[(ds["station_id"] == 1) & (ds["ts"] == pd.Timestamp("2026-10-09 12:00"))].iloc[0]
    now = row["lag0"]
    assert row["target"] == now + h                       # la cible est bien dans h heures
    assert row["lag1"] == now - 1
    assert row["same_hour_yesterday"] == now + h - 24     # même heure que la cible, la veille
    assert row["same_hour_lastweek"] == now + h - 168
    assert set(FEATURES) <= set(ds.columns)
    # les stations ne se mélangent pas : la 1re ligne d'une station n'a pas de lag
    first = ds[ds["station_id"] == 1].iloc[0]
    assert np.isnan(first["lag1"])


def test_complete_grid_fills_small_gaps_only():
    ts = pd.to_datetime(["2026-10-01 00:00", "2026-10-01 01:00", "2026-10-01 06:00"])
    df = pd.DataFrame({"station_id": 1, "ts": ts, "bikes": [3.0, 4.0, 9.0]})
    g = complete_grid(df, max_ffill=2).set_index("ts")["bikes"]
    assert len(g) == 7
    assert g["2026-10-01 03:00"] == 4.0 and np.isnan(g["2026-10-01 04:00"])


def test_end_to_end_small_synthetic():
    from sklearn.ensemble import HistGradientBoostingRegressor
    status, stations, weather = simulate(n_stations=12, days=16, end="2026-11-10", seed=1)
    hourly = to_hourly(status)
    stations = stations.drop(columns=[c for c in stations if c.startswith("sim_")])
    km = fit_clusters(station_profiles(hourly, stations), k=3)
    clusters = assign_clusters(km, station_profiles(hourly, stations)).rename("cluster").reset_index()
    stations = stations.merge(clusters, on="station_id")
    ds = build_dataset(hourly, stations, weather, 3, compute_profile(hourly)).dropna(subset=["target", "lag0"])
    model = HistGradientBoostingRegressor(max_iter=50).fit(ds[FEATURES], ds["target"])
    pred = model.predict(ds[FEATURES])
    assert np.mean(np.abs(pred - ds["target"])) < np.mean(np.abs(ds["lag0"] - ds["target"]))
