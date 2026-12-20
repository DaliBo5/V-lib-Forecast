"""Entraînement et évaluation des modèles (un modèle par horizon : 1 h, 3 h, 24 h).

Validation chronologique : on entraîne sur le passé et on teste sur la dernière semaine,
jamais au hasard (sinon le modèle "verrait" le futur et les scores seraient trop beaux).

Chaque modèle est comparé à des références simples :
  - persistance       : "dans h heures, il y aura autant de vélos que maintenant" ;
  - veille            : même heure la veille ;
  - semaine dernière  : même heure 7 jours plus tôt ;
  - profil            : moyenne habituelle de la station à cette heure et ce type de jour.

Usage : python -m src.models.train [--run-name demo]
"""
from __future__ import annotations

import argparse
import json
import logging

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import EMPTY_THRESHOLD, HORIZONS, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, TEST_DAYS  # noqa: E402
from src.features.build import FEATURES, build_dataset, compute_profile  # noqa: E402
from src.features.clustering import assign_clusters, describe_cluster, fit_clusters, station_profiles  # noqa: E402
from src.io import load_table, save_table  # noqa: E402

log = logging.getLogger(__name__)

try:
    import lightgbm as lgb
    BACKEND = "lightgbm"
except ImportError:  # repli si LightGBM n'est pas installé
    from sklearn.ensemble import HistGradientBoostingRegressor
    BACKEND = "sklearn-hgb"

try:
    import mlflow
except ImportError:
    mlflow = None

BASELINES = {"persistance": "lag0", "veille": "same_hour_yesterday",
             "semaine_derniere": "same_hour_lastweek", "profil": "profile_bikes"}


# --------------------------------------------------------------------------- données
def load_inputs():
    hourly = load_table(PROCESSED_DIR / "hourly", parse_dates=["ts"])
    stations = load_table(PROCESSED_DIR / "stations")
    try:
        weather = load_table(PROCESSED_DIR / "weather", parse_dates=["ts"])
    except FileNotFoundError:
        log.warning("Pas de météo : les variables météo seront vides.")
        weather = None
    return hourly, stations, weather


def add_clusters(hourly, stations, until):
    profiles = station_profiles(hourly[hourly["ts"] < until], stations)
    km = fit_clusters(profiles)
    clusters = assign_clusters(km, profiles)
    names = {i: describe_cluster(c) for i, c in enumerate(km.cluster_centers_)}
    st = stations.merge(clusters.rename("cluster").reset_index(), on="station_id", how="left")
    st["cluster"] = st["cluster"].fillna(-1).astype(int)
    st["cluster_name"] = st["cluster"].map(names).fillna("inconnu")
    return st, km, names, profiles


# --------------------------------------------------------------------------- modèle
def fit_model(train: pd.DataFrame, val: pd.DataFrame):
    X, y = train[FEATURES], train["target"]
    if BACKEND == "lightgbm":
        model = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=63,
                                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, verbose=-1)
        model.fit(X, y, eval_set=[(val[FEATURES], val["target"])], eval_metric="l1",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        model = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, max_leaf_nodes=63,
                                              min_samples_leaf=50, early_stopping=True,
                                              validation_fraction=0.1, n_iter_no_change=30, random_state=0)
        model.fit(X, y)
    return model


def predict(model, df: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(df[FEATURES]), 0, df["capacity"].to_numpy())


# --------------------------------------------------------------------------- métriques
def regression_metrics(y, p) -> dict:
    err = np.asarray(p) - np.asarray(y)
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}


def empty_station_metrics(y, p) -> dict:
    """La station sera-t-elle vide (<= 1 vélo) ? Vu comme une classification."""
    actual = np.asarray(y) <= EMPTY_THRESHOLD
    pred = np.asarray(p) <= EMPTY_THRESHOLD + 0.5
    tp = int((actual & pred).sum()); fp = int((~actual & pred).sum()); fn = int((actual & ~pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "n_empty": int(actual.sum())}


def importance(model) -> pd.Series:
    if BACKEND == "lightgbm":
        vals = model.booster_.feature_importance(importance_type="gain")
        return pd.Series(vals, index=FEATURES).sort_values(ascending=False)
    return pd.Series(dtype=float)


# --------------------------------------------------------------------------- figures
def plot_reports(results: dict, preds: dict[int, pd.DataFrame], imp: dict[int, pd.Series], names: dict, profiles_km) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    km, profiles = profiles_km

    # 1. MAE modèle vs références, par horizon
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = ["modele"] + list(BASELINES)
    width = 0.8 / len(labels)
    for i, lab in enumerate(labels):
        vals = [results[h]["mae"][lab] for h in HORIZONS]
        ax.bar(np.arange(len(HORIZONS)) + i * width, vals, width, label=lab)
    ax.set_xticks(np.arange(len(HORIZONS)) + width * (len(labels) - 1) / 2, [f"{h} h" for h in HORIZONS])
    ax.set_ylabel("Erreur moyenne (vélos)")
    ax.set_title("Erreur absolue moyenne sur la semaine de test")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(REPORTS_DIR / "mae_par_horizon.png", dpi=130); plt.close(fig)

    # 2. erreur selon l'heure de la journée (horizon 3 h)
    h = 3 if 3 in preds else HORIZONS[0]
    p = preds[h].assign(err=lambda d: (d["pred"] - d["target"]).abs(), hour=lambda d: d["target_ts"].dt.hour)
    fig, ax = plt.subplots(figsize=(8, 4))
    p.groupby("hour")["err"].mean().plot(ax=ax, marker="o")
    ax.set_xlabel("Heure visée"); ax.set_ylabel("MAE (vélos)")
    ax.set_title(f"Erreur selon l'heure de la journée (horizon {h} h)")
    fig.tight_layout(); fig.savefig(REPORTS_DIR / "mae_par_heure.png", dpi=130); plt.close(fig)

    # 3. importance des variables
    if not imp[h].empty:
        fig, ax = plt.subplots(figsize=(7, 6))
        imp[h].head(15).iloc[::-1].plot.barh(ax=ax)
        ax.set_title(f"Variables les plus utiles (horizon {h} h)")
        fig.tight_layout(); fig.savefig(REPORTS_DIR / "importance_variables.png", dpi=130); plt.close(fig)

    # 4. profils des groupes de stations
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for i, c in enumerate(km.cluster_centers_):
        axes[0].plot(range(24), c[:24], label=f"{i} – {names[i]}")
        axes[1].plot(range(24), c[24:], label=f"{i} – {names[i]}")
    axes[0].set_title("Jours travaillés"); axes[1].set_title("Week-ends et jours fériés")
    for a in axes:
        a.set_xlabel("Heure"); a.set_xticks(range(0, 24, 3))
    axes[0].set_ylabel("Taux de remplissage moyen")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Profils types des stations (KMeans)")
    fig.tight_layout(); fig.savefig(REPORTS_DIR / "profils_stations.png", dpi=130); plt.close(fig)


# --------------------------------------------------------------------------- principal
def run(run_name: str = "train") -> dict:
    hourly, stations, weather = load_inputs()
    end = hourly["ts"].max()
    cutoff = (end - pd.Timedelta(days=TEST_DAYS)).ceil("D")
    val_start = cutoff - pd.Timedelta(days=3)
    log.info("Données du %s au %s | test à partir du %s | backend %s", hourly["ts"].min(), end, cutoff, BACKEND)

    stations, km, names, profiles = add_clusters(hourly, stations, cutoff)
    profile = compute_profile(hourly, until=cutoff)
    save_table(stations, PROCESSED_DIR / "stations_clusters")

    results, preds, imps = {}, {}, {}
    if mlflow:
        mlflow.set_experiment("velib-forecast")
    for h in HORIZONS:
        ds = build_dataset(hourly, stations, weather, h, profile)
        ds = ds.dropna(subset=["target", "lag0"])
        train_all = ds[ds["target_ts"] < cutoff]
        test = ds[ds["ts"] >= cutoff]
        fit_part, val = train_all[train_all["target_ts"] < val_start], train_all[train_all["ts"] >= val_start]

        model = fit_model(fit_part, val)
        if BACKEND == "lightgbm":   # ré-entraînement sur tout le passé avec le bon nombre d'arbres
            best = model.best_iteration_ or model.n_estimators
            model = lgb.LGBMRegressor(**{**model.get_params(), "n_estimators": best}).fit(
                train_all[FEATURES], train_all["target"])
        p = predict(model, test)

        res = {"mae": {}, "rmse": {}, "empty": {}}
        m = regression_metrics(test["target"], p)
        res["mae"]["modele"], res["rmse"]["modele"] = m["mae"], m["rmse"]
        res["empty"]["modele"] = empty_station_metrics(test["target"], p)
        for name, col in BASELINES.items():
            b = test[col].fillna(test["lag0"])
            mb = regression_metrics(test["target"], b)
            res["mae"][name], res["rmse"][name] = mb["mae"], mb["rmse"]
        res["empty"]["persistance"] = empty_station_metrics(test["target"], test["lag0"])
        best_baseline = min(BASELINES, key=lambda k: res["mae"][k])
        res["meilleure_reference"] = best_baseline
        res["gain_vs_meilleure_reference_pct"] = 100 * (1 - res["mae"]["modele"] / res["mae"][best_baseline])
        res["n_train"], res["n_test"] = int(len(train_all)), int(len(test))
        results[h] = res
        imps[h] = importance(model)
        preds[h] = test[["station_id", "ts", "target_ts", "target"]].assign(pred=p)

        log.info("h=%2d h | MAE modèle %.2f | meilleure référence (%s) %.2f | gain %.1f %% | "
                 "stations vides : précision %.2f rappel %.2f",
                 h, res["mae"]["modele"], best_baseline, res["mae"][best_baseline],
                 res["gain_vs_meilleure_reference_pct"], res["empty"]["modele"]["precision"],
                 res["empty"]["modele"]["recall"])

        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump({"model": model, "features": FEATURES, "horizon": h, "backend": BACKEND,
                     "profile": profile, "trained_until": str(end)}, MODELS_DIR / f"model_h{h}.joblib")
        save_table(preds[h], REPORTS_DIR / f"test_predictions_h{h}")

        if mlflow:
            with mlflow.start_run(run_name=f"{run_name}-h{h}"):
                mlflow.log_params({"horizon": h, "backend": BACKEND, "cutoff": str(cutoff),
                                   "n_features": len(FEATURES)})
                mlflow.log_metrics({"mae": res["mae"]["modele"], "rmse": res["rmse"]["modele"],
                                    "gain_pct": res["gain_vs_meilleure_reference_pct"],
                                    "empty_f1": res["empty"]["modele"]["f1"]})

    joblib.dump({"kmeans": km, "names": names}, MODELS_DIR / "clusters.joblib")
    summary = {"run": run_name, "backend": BACKEND, "periode": [str(hourly["ts"].min()), str(end)],
               "debut_test": str(cutoff), "n_stations": int(hourly["station_id"].nunique()),
               "groupes": {str(k): v for k, v in names.items()},
               "horizons": {str(h): r for h, r in results.items()}}
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_reports(results, preds, imps, names, (km, profiles))
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default="train")
    run(p.parse_args().run_name)


if __name__ == "__main__":
    main()
