"""Dashboard Vélib' Forecast.

Lancer : streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import REPORTS_DIR  # noqa: E402
from src.io import load_table  # noqa: E402
from src.predict import Predictor  # noqa: E402

st.set_page_config(page_title="Vélib' Forecast", page_icon="🚲", layout="wide")


@st.cache_resource
def get_predictor() -> Predictor:
    return Predictor()


@st.cache_data(ttl=600)
def predictions(horizon: int) -> pd.DataFrame:
    return get_predictor().predict_latest(horizon)


def fill_color(fill: float) -> list[int]:
    """Rouge = vide, orange = presque vide, vert = correct, bleu = pleine."""
    if fill <= 0.1:
        return [214, 69, 69, 210]
    if fill <= 0.25:
        return [242, 153, 0, 210]
    if fill < 0.9:
        return [46, 125, 50, 200]
    return [79, 156, 249, 210]


# Bandeaux « landing page » inspirés du template Figma Whitepace (bleu nuit, jaune, Inter).
HERO_CSS = """
<style>
.wp-hero{background:#043873;color:#fff;border-radius:16px;padding:56px 48px;position:relative;overflow:hidden}
.wp-hero:after{content:"";position:absolute;right:-80px;top:-80px;width:320px;height:320px;border-radius:50%;
  background:radial-gradient(circle,#4F9CF9 0%,rgba(79,156,249,0) 70%);opacity:.55}
.wp-nav{display:flex;align-items:center;gap:10px;font-weight:800;font-size:1.25rem;margin-bottom:40px}
.wp-nav .dot{width:28px;height:28px;border-radius:8px;background:#FFE492;color:#043873;display:grid;place-items:center}
.wp-hero h1{color:#fff;font-size:3.2rem;line-height:1.1;font-weight:800;margin:0 0 18px;max-width:780px;padding:0}
.wp-mark{position:relative;white-space:nowrap}
.wp-mark:after{content:"";position:absolute;left:0;right:0;bottom:-4px;height:10px;border-radius:10px;
  background:#FFE492;z-index:-1}
.wp-mark{z-index:1;color:#fff}
.wp-hero p{color:#DCEBFE;font-size:1.1rem;max-width:620px;margin:0 0 28px}
.wp-chips{display:flex;flex-wrap:wrap;gap:12px}
.wp-chip{background:#4F9CF9;color:#fff;border-radius:8px;padding:10px 18px;font-weight:600}
.wp-chip.alt{background:#FFE492;color:#043873}
.wp-foot{background:#043873;color:#DCEBFE;border-radius:16px;padding:28px 48px;margin-top:24px;
  display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;font-size:.95rem}
.wp-foot b{color:#fff}
@media (max-width:700px){.wp-hero{padding:36px 24px}.wp-hero h1{font-size:2.2rem}}
</style>
"""

p = get_predictor()
st.html(HERO_CSS + f"""
<section class="wp-hero">
  <div class="wp-nav"><span class="dot">V</span>Vélib' Forecast</div>
  <h1>Anticipez la disponibilité des <span class="wp-mark">vélos</span></h1>
  <p>Prévisions station par station du nombre de vélos disponibles à Paris, à 1 h et 24 h,
     pour repérer les stations bientôt vides ou pleines.</p>
  <div class="wp-chips">
    <span class="wp-chip alt">{len(p.stations)} stations</span>
    <span class="wp-chip">Données du {p.last_ts:%d/%m/%Y %H:%M}</span>
  </div>
</section>
""")
st.space("small")

tab_map, tab_station, tab_perf = st.tabs([":material/map: Carte", ":material/pedal_bike: Une station",
                                          ":material/query_stats: Performance du modèle"])

# ----------------------------------------------------------------------------- carte
with tab_map:
    horizon = st.radio("Horizon de prévision", p.horizons, format_func=lambda h: f"dans {h} h", horizontal=True)
    df = predictions(horizon).copy()
    df["color"] = df["fill_pred"].map(fill_color)
    df["radius"] = 40 + df["capacity"] * 2

    c1, c2, c3 = st.columns(3)
    c1.metric("Stations bientôt vides", int(df["risk_empty"].sum()), border=True)
    c2.metric("Stations bientôt pleines", int(df["risk_full"].sum()), border=True)
    c3.metric("Vélos prévus (total)", f"{df['bikes_pred'].sum():,.0f}".replace(",", " "), border=True)

    st.pydeck_chart(pdk.Deck(
        map_style=None,
        initial_view_state=pdk.ViewState(latitude=df["lat"].mean(), longitude=df["lon"].mean(), zoom=11.5),
        layers=[pdk.Layer("ScatterplotLayer", data=df, get_position="[lon, lat]", get_fill_color="color",
                          get_radius="radius", pickable=True)],
        tooltip={"text": "{name}\nMaintenant : {bikes_now} vélos\nPrévu : {bikes_pred} / {capacity}"},
    ))
    st.caption("🔴 vide · 🟠 presque vide · 🟢 correct · 🔵 pleine")

    st.subheader("Stations à surveiller", icon=":material/warning:")
    risk = df[df["risk_empty"] | df["risk_full"]].sort_values("fill_pred")
    st.dataframe(risk[["name", "cluster_name", "bikes_now", "bikes_pred", "capacity", "target_ts"]],
                 hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- station
with tab_station:
    names = p.stations.sort_values("name").set_index("name")["station_id"]
    name = st.selectbox("Station", names.index)
    sid = int(names[name])
    info = p.stations.set_index("station_id").loc[sid]
    st.write(f"**Capacité** : {int(info['capacity'])} bornettes · **Profil** : {info['cluster_name']}")

    hist = p.history(sid).assign(type="observé")
    fut = pd.concat([predictions(h).query("station_id == @sid") for h in p.horizons])
    fut = fut.rename(columns={"target_ts": "ts", "bikes_pred": "bikes"})[["ts", "bikes"]].assign(type="prévu")
    now = hist.tail(1).assign(type="prévu")
    chart_df = pd.concat([hist, now, fut]).sort_values("ts")
    chart = alt.Chart(chart_df).mark_line(point=True).encode(
        x=alt.X("ts:T", title=None), y=alt.Y("bikes:Q", title="Vélos disponibles"),
        color=alt.Color("type:N", title=None), strokeDash="type:N")
    st.altair_chart(chart, width="stretch")

# ----------------------------------------------------------------------------- performance
with tab_perf:
    metrics_path = REPORTS_DIR / "metrics.json"
    if not metrics_path.exists():
        st.info("Lance `python -m src.models.train` pour générer les métriques.")
    else:
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.write(f"Semaine de test à partir du **{m['debut_test'][:10]}** · {m['n_stations']} stations · "
                 f"modèle : `{m['backend']}`")
        rows = []
        for h, r in m["horizons"].items():
            rows.append({"horizon": f"{h} h", "MAE modèle": r["mae"]["modele"],
                         "meilleure référence": r["meilleure_reference"],
                         "MAE référence": r["mae"][r["meilleure_reference"]],
                         "gain (%)": r["gain_vs_meilleure_reference_pct"],
                         "station vide : précision": r["empty"]["modele"]["precision"],
                         "station vide : rappel": r["empty"]["modele"]["recall"]})
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")
        cols = st.columns(2)
        for i, img in enumerate(["mae_par_horizon.png", "mae_par_heure.png",
                                 "profils_stations.png", "importance_variables.png"]):
            if (REPORTS_DIR / img).exists():
                cols[i % 2].image(str(REPORTS_DIR / img), alt=img.removesuffix(".png").replace("_", " "))

        h_sel = st.selectbox("Comparer prévu / réel sur la semaine de test", p.horizons,
                             format_func=lambda h: f"horizon {h} h")
        tp = load_table(REPORTS_DIR / f"test_predictions_h{h_sel}", parse_dates=["target_ts"])
        tp = tp[tp["station_id"] == sid].melt(id_vars="target_ts", value_vars=["target", "pred"],
                                              var_name="série", value_name="vélos")
        st.caption(f"Station : {name}")
        st.altair_chart(alt.Chart(tp).mark_line().encode(x=alt.X("target_ts:T", title=None), y="vélos:Q",
                                                         color="série:N"), width="stretch")

st.html("""
<footer class="wp-foot">
  <span><b>Vélib' Forecast</b> · prévision de disponibilité des stations</span>
  <span>Données Vélib' Métropole (open data) · prévisions à 1 h et 24 h</span>
</footer>
""")
