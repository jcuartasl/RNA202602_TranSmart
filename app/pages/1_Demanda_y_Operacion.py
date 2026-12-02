from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from app.ui_theme import apply_transmart_theme, render_sidebar_footer
from transport_ai.common.paths import CONFIGS, FORECASTING_ARTIFACTS, FORECASTING_PROCESSED
from transport_ai.forecasting.infer import MODELOS, forecast, rutas_disponibles
from transport_ai.operations.calculator import plan_operations
from transport_ai.operations.config import OpsConfig, load_ops_config

st.set_page_config(
    page_title="M1 · Demanda y Operación | TranSmart AI",
    page_icon="📈",
    layout="wide",
)

apply_transmart_theme()
render_sidebar_footer()

st.title("📈 Módulo 1: Pronóstico de Demanda y Operación (Colombia)")


@st.cache_data
def _load_routes_catalog() -> pd.DataFrame:
    return rutas_disponibles()


@st.cache_data
def _load_route_history(route_id: str, origin_iso: str, days: int = 30) -> pd.DataFrame:
    series = pd.read_parquet(FORECASTING_PROCESSED / "series.parquet")
    origin_ts = pd.Timestamp(origin_iso)
    sub = series[(series["route_id"] == route_id) & (series["fecha"] <= origin_ts)].sort_values("fecha")
    return sub.tail(days)[["fecha", "pasajeros"]].rename(
        columns={"fecha": "date", "pasajeros": "Histórico observado"}
    )


@st.cache_resource
def _load_base_ops_config() -> OpsConfig:
    return load_ops_config(CONFIGS / "operations.yaml", allow_illustrative=True)


required_paths = [
    FORECASTING_ARTIFACTS / "metadata.json",
    FORECASTING_PROCESSED / "series.parquet",
    CONFIGS / "operations.yaml",
]
missing = [str(p.relative_to(ROOT_DIR)) for p in required_paths if not p.exists()]
if missing:
    st.error("Faltan artefactos requeridos para M1: " + ", ".join(f"`{m}`" for m in missing))
    st.stop()

routes_df = _load_routes_catalog()
ops_base_cfg = _load_base_ops_config()

route_labels = {
    row["route_id"]: f"{row['route_id']} — {row['origen_nombre']} → {row['destino_nombre']}"
    for _, row in routes_df.iterrows()
}
route_bounds = routes_df.set_index("route_id")[["origin_min", "origin_max"]].to_dict(orient="index")

ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([2.0, 1.1, 1.0, 1.1, 1.0])

with ctrl1:
    route_id = st.selectbox(
        "Corredor / Ruta (DIVIPOLA)",
        options=list(route_labels.keys()),
        format_func=lambda r: route_labels[r],
    )

bounds = route_bounds[route_id]
min_date = pd.Timestamp(bounds["origin_min"]).date()
max_date = pd.Timestamp(bounds["origin_max"]).date()

with ctrl2:
    origin_date = st.date_input(
        "Fecha origen (corte)",
        value=max_date,
        min_value=min_date,
        max_value=max_date,
    )

with ctrl3:
    model_name = st.selectbox(
        "Modelo (P1)",
        options=list(MODELOS),
        index=0,
        format_func=lambda m: m.upper(),
    )

with ctrl4:
    occupancy_target = st.slider(
        "Ocupación objetivo",
        min_value=0.50,
        max_value=0.95,
        value=float(ops_base_cfg.occupancy_target),
        step=0.05,
        help="Control operativo (P2): ajusta la ocupación objetivo por despacho.",
    )

with ctrl5:
    quantile = st.select_slider(
        "Cuantil de planeación",
        options=[0.75, 0.85, 0.90, 0.95],
        value=0.90,
        help="Control operativo (P1/P2): nivel cuantil para dimensionar flota.",
    )

if st.button("🔄 Recalcular solo motor de operación", type="primary"):
    st.toast("Operación recalculada con los parámetros actuales.", icon="✅")

try:
    fc_df = forecast(
        route_id=route_id,
        origin_date=origin_date,
        horizon=30,
        quantile=float(quantile),
        model=model_name,
    )
    q_col = f"upper_q{int(round(float(quantile) * 100))}"
    fc_for_ops = fc_df.copy()
    fc_for_ops[q_col] = fc_for_ops["upper_quantile"]

    ops_cfg = ops_base_cfg.with_params(occupancy_target=float(occupancy_target))
    ops_plan = plan_operations(fc_for_ops, ops_cfg, quantile=float(quantile), horizon=30)
except Exception as exc:
    st.error(f"Error al ejecutar M1 (P1/P2): {exc}")
    st.stop()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric(
    "Pasajeros 30d (Puntual)",
    f"{int(round(fc_df['point'].sum())):,}",
)
kpi2.metric(
    f"Pasajeros 30d (P{int(round(float(quantile) * 100))})",
    f"{int(round(fc_df['upper_quantile'].sum())):,}",
)
kpi3.metric(
    "Despachos / día (prom.)",
    f"{ops_plan['departures'].mean():.1f}",
)
kpi4.metric(
    "Pico vehículos / conductores",
    f"{int(ops_plan['vehicles'].max())} veh · {int(ops_plan['drivers'].max())} cond",
)

st.subheader("Serie histórica (30 días) y pronóstico a 30 días")

hist_df = _load_route_history(route_id, origin_date.isoformat(), days=30).set_index("date")
fc_plot = fc_df.set_index("date")[["point", "upper_quantile"]].rename(
    columns={
        "point": f"Pronóstico puntual ({model_name.upper()})",
        "upper_quantile": f"Pronóstico P{int(round(float(quantile) * 100))}",
    }
)
combined_chart = pd.concat([hist_df, fc_plot], axis=0)
st.line_chart(combined_chart, use_container_width=True)

st.subheader("Plan operativo diario por circuito (P2 · 30 días)")
display_cols = [
    "date",
    "circuit_id",
    "demand_out",
    "departures",
    "vehicles",
    "drivers",
    "capacity_offered",
    "scenario",
]
schedule_display = ops_plan[display_cols].rename(
    columns={
        "date": "Fecha",
        "circuit_id": "Circuito",
        "demand_out": "Demanda ida (pax)",
        "departures": "Viajes redondos",
        "vehicles": "Vehículos",
        "drivers": "Conductores",
        "capacity_offered": "Capacidad ofrecida",
        "scenario": "Escenario",
    }
).drop(columns=["Escenario"])
st.dataframe(schedule_display, use_container_width=True, hide_index=True)

st.caption(
        "Todos los resultados de M1 fueron calculados con parámetros basados en normas y literatura asociada, no están validados con datos de operación real."
        "Por lo tanto, los resultados son solo ilustrativos y son marcados como tal"
    )

if ops_base_cfg.scenario_label == "ILUSTRATIVO":
    st.caption(
        "Nota (P2): `configs/operations.yaml` usa valores ilustrativos para parámetros sin fuente verificada; "
        "la salida operativa se marca como `ILUSTRATIVO`."
    )
