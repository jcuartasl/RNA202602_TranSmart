from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

from transport_ai.common.paths import CONFIGS
from transport_ai.forecasting.infer import forecast, rutas_disponibles
from transport_ai.operations.calculator import plan_operations
from transport_ai.operations.config import load_ops_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_m1_p1_forecast_connects_to_p2_operations() -> None:
    routes_df = rutas_disponibles()
    assert len(routes_df) >= 1
    first_route = str(routes_df.iloc[0]["route_id"])
    origin_max = str(routes_df.iloc[0]["origin_max"])

    fc_df = forecast(first_route, origin_max, horizon=30, quantile=0.90, model="mlp")
    assert len(fc_df) == 30
    assert (fc_df["upper_quantile"] >= fc_df["point"]).all()

    fc_adapted = fc_df.copy()
    fc_adapted["upper_q90"] = fc_adapted["upper_quantile"]
    ops_cfg = load_ops_config(CONFIGS / "operations.yaml", allow_illustrative=True)
    plan_df = plan_operations(fc_adapted, ops_cfg, quantile=0.90, horizon=30)

    assert len(plan_df) == 30
    assert (plan_df["departures"] >= 1).all()
    assert (plan_df["vehicles"] >= 1).all()
    assert (plan_df["drivers"] >= plan_df["vehicles"]).all()


def test_streamlit_page1_uses_real_m1_pipeline() -> None:
    at = AppTest.from_file(str(REPO_ROOT / "app/pages/1_Demanda_y_Operacion.py"))
    at.run(timeout=30)
    assert not at.exception
    assert len(at.dataframe) >= 1
