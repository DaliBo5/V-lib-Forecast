"""Lecture/écriture de tableaux : Parquet si pyarrow est installé, sinon CSV compressé."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

try:
    import pyarrow  # noqa: F401
    HAS_PARQUET = True
except ImportError:  # pragma: no cover - dépend de l'environnement
    HAS_PARQUET = False


def save_table(df: pd.DataFrame, path_no_ext: Path) -> Path:
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    if HAS_PARQUET:
        path = path_no_ext.with_suffix(".parquet")
        df.to_parquet(path, index=False)
    else:
        path = path_no_ext.with_suffix(".csv.gz")
        df.to_csv(path, index=False, compression="gzip")
    return path


def load_table(path_no_ext: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    pq = path_no_ext.with_suffix(".parquet")
    if pq.exists() and HAS_PARQUET:
        return pd.read_parquet(pq)
    csv = path_no_ext.with_suffix(".csv.gz")
    if csv.exists():
        return pd.read_csv(csv, parse_dates=parse_dates)
    raise FileNotFoundError(f"Ni {pq} ni {csv} n'existent. Lance d'abord `python -m src.data.load`.")
