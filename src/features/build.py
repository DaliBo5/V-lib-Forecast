"""Construction du jeu de données supervisé pour un horizon h (en heures).

Pour chaque (station, heure t) :
  - cible   : nombre de vélos disponibles à t + h ;
  - entrées : situation à t (vélos, tendance récente), même heure la veille et la semaine
              précédente, profil habituel de la station, calendrier et météo à t + h,
              caractéristiques fixes (capacité, position, groupe de stations).

Important : toutes les entrées sont connues à l'instant t (pas de fuite d'information du futur),
sauf la météo à t + h, qui sera remplacée par la prévision météo en production.
"""
from __future__ import annotations

import pandas as pd

from src.features.calendar import add_calendar_features

FEATURES = [
    # situation actuelle
    "lag0", "lag1", "lag2", "lag3", "delta1", "delta3", "fill0", "roll24_mean", "roll24_std",
    # saisonnalité
    "same_hour_yesterday", "same_hour_lastweek", "profile_bikes",
    # calendrier à l'heure visée
    "t_hour", "t_hour_sin", "t_hour_cos", "t_dow", "t_is_weekend", "t_is_holiday",
    "t_is_school_holiday", "t_is_offday",
    # météo à l'heure visée
    "temp", "precip", "wind",
    # station
    "capacity", "lat", "lon", "cluster",
]


def compute_profile(hourly: pd.DataFrame, until: pd.Timestamp | None = None) -> pd.DataFrame:
    """Nombre moyen de vélos par (station, type de jour, heure), calculé sur le passé uniquement."""
    df = hourly.dropna(subset=["bikes"])
    if until is not None:
        df = df[df["ts"] < until]
    df = add_calendar_features(df[["station_id", "ts", "bikes"]].copy(), "ts")
    return (df.groupby(["station_id", "is_offday", "hour"], as_index=False)["bikes"].mean()
              .rename(columns={"is_offday": "t_is_offday", "hour": "t_hour", "bikes": "profile_bikes"}))


def build_dataset(hourly: pd.DataFrame, stations: pd.DataFrame, weather: pd.DataFrame | None,
                  horizon: int, profile: pd.DataFrame) -> pd.DataFrame:
    """hourly doit être une grille complète (une ligne par station et par heure)."""
    if not 1 <= horizon <= 24:
        raise ValueError("horizon doit être entre 1 et 24 heures")
    df = hourly[["station_id", "ts", "bikes"]].sort_values(["station_id", "ts"]).reset_index(drop=True)
    g = df.groupby("station_id")["bikes"]

    df["lag0"] = df["bikes"]
    for k in (1, 2, 3):
        df[f"lag{k}"] = g.shift(k)
    df["delta1"] = df["lag0"] - df["lag1"]
    df["delta3"] = df["lag0"] - df["lag3"]
    df["same_hour_yesterday"] = g.shift(24 - horizon)     # valeur à (t + h) - 24 h
    df["same_hour_lastweek"] = g.shift(168 - horizon)     # valeur à (t + h) - 7 jours
    df["roll24_mean"] = g.transform(lambda s: s.rolling(24, min_periods=12).mean())
    df["roll24_std"] = g.transform(lambda s: s.rolling(24, min_periods=12).std())
    df["target"] = g.shift(-horizon)

    df["target_ts"] = df["ts"] + pd.Timedelta(hours=horizon)
    df = add_calendar_features(df, "target_ts", prefix="t_")

    if weather is not None and not weather.empty:
        df = df.merge(weather[["ts", "temp", "precip", "wind"]].rename(columns={"ts": "target_ts"}),
                      on="target_ts", how="left")
    else:
        df[["temp", "precip", "wind"]] = float("nan")

    df = df.merge(stations[["station_id", "capacity", "lat", "lon", "cluster"]], on="station_id", how="left")
    df["fill0"] = df["lag0"] / df["capacity"]
    df = df.merge(profile, on=["station_id", "t_is_offday", "t_hour"], how="left")
    return df
