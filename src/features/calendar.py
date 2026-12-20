"""Variables de calendrier : jours fériés français et vacances scolaires (Paris, zone C)."""
from __future__ import annotations

import logging
import os
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

SCHOOL_API = ("https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/"
              "fr-en-calendrier-scolaire/records")


def easter(year: int) -> date:
    """Date de Pâques (algorithme de Meeus / Jones / Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def french_holidays(year: int) -> set[date]:
    e = easter(year)
    fixed = [(1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11), (12, 25)]
    days = {date(year, m, d) for m, d in fixed}
    days |= {e + timedelta(days=1), e + timedelta(days=39), e + timedelta(days=50)}
    return days


@lru_cache(maxsize=1)
def school_holiday_periods() -> tuple[tuple[pd.Timestamp, pd.Timestamp], ...]:
    """Vacances scolaires de Paris via l'open data de l'Éducation nationale.

    Optionnel : si l'API est injoignable, la variable vaut 0 et le modèle fonctionne quand même.
    """
    if os.environ.get("VELIB_OFFLINE") == "1":
        return ()
    try:
        r = requests.get(SCHOOL_API, params={"where": 'location="Paris"', "limit": 100,
                                             "order_by": "start_date desc"}, timeout=15)
        r.raise_for_status()
        periods = []
        for rec in r.json().get("results", []):
            if rec.get("population") == "Enseignants":
                continue
            start = pd.Timestamp(rec["start_date"]).tz_convert("Europe/Paris").tz_localize(None).normalize()
            end = pd.Timestamp(rec["end_date"]).tz_convert("Europe/Paris").tz_localize(None).normalize()
            periods.append((start, end))
        return tuple(periods)
    except Exception as err:  # réseau absent, format changé...
        log.warning("Vacances scolaires indisponibles (%s) : variable mise à 0.", err)
        return ()


def add_calendar_features(df: pd.DataFrame, ts_col: str, prefix: str = "") -> pd.DataFrame:
    """Ajoute heure, jour, week-end, férié, vacances, encodage cyclique de l'heure."""
    ts = df[ts_col]
    out = df
    out[f"{prefix}hour"] = ts.dt.hour
    out[f"{prefix}dow"] = ts.dt.dayofweek
    out[f"{prefix}is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    out[f"{prefix}month"] = ts.dt.month
    years = range(ts.dt.year.min(), ts.dt.year.max() + 1)
    holidays = {d for y in years for d in french_holidays(y)}
    days = ts.dt.normalize()
    out[f"{prefix}is_holiday"] = ts.dt.date.isin(holidays).astype(int)
    school = pd.Series(0, index=df.index)
    for start, end in school_holiday_periods():
        school |= ((days >= start) & (days < end)).astype(int)
    out[f"{prefix}is_school_holiday"] = school
    # jour "non travaillé" = week-end ou férié : c'est ce qui change vraiment les usages
    out[f"{prefix}is_offday"] = (out[f"{prefix}is_weekend"] | out[f"{prefix}is_holiday"]).astype(int)
    angle = 2 * np.pi * ts.dt.hour / 24
    out[f"{prefix}hour_sin"] = np.sin(angle)
    out[f"{prefix}hour_cos"] = np.cos(angle)
    return out
