"""Regroupe les stations selon leur profil horaire de remplissage (KMeans).

Chaque station est décrite par 48 valeurs : taux de remplissage moyen à chaque heure
d'un jour travaillé, puis d'un jour non travaillé. On obtient typiquement des groupes
"résidentiel" (se vide le matin), "bureaux" (se remplit le matin), "loisirs", etc.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.config import N_CLUSTERS
from src.features.calendar import add_calendar_features


def station_profiles(hourly: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    df = hourly.dropna(subset=["bikes"]).merge(stations[["station_id", "capacity"]], on="station_id")
    df["fill"] = (df["bikes"] / df["capacity"]).clip(0, 1)
    df = add_calendar_features(df, "ts")
    prof = df.pivot_table(index="station_id", columns=["is_offday", "hour"], values="fill", aggfunc="mean")
    # une station sans aucune donnée de week-end (rare) reçoit la moyenne de ses heures
    return prof.apply(lambda r: r.fillna(r.mean()), axis=1)


def fit_clusters(profiles: pd.DataFrame, k: int = N_CLUSTERS, seed: int = 0) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(profiles.to_numpy())


def assign_clusters(km: KMeans, profiles: pd.DataFrame) -> pd.Series:
    return pd.Series(km.predict(profiles.to_numpy()), index=profiles.index, name="cluster")


def describe_cluster(center: np.ndarray) -> str:
    """Donne un nom lisible à un groupe à partir de la forme de son profil moyen (jours travaillés)."""
    work = center[:24]
    morning, night = work[9:12].mean(), work[0:5].mean()
    if night - morning > 0.25:
        return "résidentiel"
    if morning - night > 0.25:
        return "bureaux"
    off = center[24:]
    if off[12:17].mean() - off[0:5].mean() > 0.2:
        return "loisirs"
    return "mixte"
