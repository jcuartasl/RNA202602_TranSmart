"""Pipeline operativo sobre marcos con el ESQUEMA REAL de P1 (rutas DIVIPOLA, fecha/pasajeros, split val/test).

Los numeros son sinteticos y viven solo en este test (fixture): no se reportan. Verifican que CLI + servicio
funcionan con los nombres reales de rutas/modelos/columnas, sin depender de torch ni de parquet.
"""
import numpy as np
import pandas as pd
import pytest
import yaml

from transport_ai.operations import cli
from transport_ai.operations.config import load_ops_config
from transport_ai.operations.real_data import (forecast_to_ops_frame, load_eval_frame, load_series,
                                               select_best_by_validation)
from transport_ai.operations.service import plan_route

ROUTES = ["50001-11001", "11001-50001", "66001-63001", "63001-66001", "15238-15759", "73001-11001"]
MODELS = {"naive": 0.30, "ridge": 0.15, "mlp": 0.10, "gru": 0.12}   # ruido relativo por modelo


def synthetic_ops_config(tmp_path):
    """Escenario fijo de test; no hereda parámetros de configs/operations.yaml."""
    raw = {
        "scenario_label": "ILUSTRATIVO", "default_vehicle_class": "bus",
        "vehicle_classes": {"bus": {"seats": {"value": 40}}},
        "occupancy_target": {"value": 0.85}, "physical_occupancy_limit": {"value": 1.0},
        "hours_operation_day": {"value": 12}, "default_round_trip_cycle_hours": {"value": 4},
        "hours_effective_per_driver": {"value": 8}, "absenteeism_rate": {"value": 0.05},
        "absenteeism_on_simultaneous": {"value": True}, "min_service_departures": {"value": 0},
        "circuits": [
            {"id": "C01", "outbound": "50001-11001", "return": "11001-50001",
             "vehicle_class": "bus", "round_trip_cycle_hours": {"value": 8}},
            {"id": "C02", "outbound": "66001-63001", "return": "63001-66001",
             "vehicle_class": "bus", "round_trip_cycle_hours": {"value": 3}},
            {"id": "C03", "outbound": "15238-15759", "return": "15759-15238",
             "vehicle_class": "bus", "round_trip_cycle_hours": {"value": 2.5}},
        ],
        "costs": {"cost_unserved_passenger_cop": {"value": 60000},
                  "cost_excess_vehicle_day_cop": {"value": 150000}},
        "fleet_options": {"own": {"cost_per_vehicle_day": {"value": 400000},
                                    "carry_all_year": True, "max_vehicles": None},
                          "rental": {"cost_per_vehicle_day": {"value": 900000},
                                     "carry_all_year": False, "max_vehicles": None}},
    }
    path = tmp_path / "synthetic_operations.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def make_real_shaped(tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2021-01-01", "2023-12-31")
    base = {r: 400 + 300 * i for i, r in enumerate(ROUTES)}
    rows = []
    for r in ROUTES:
        dow = 1 + 0.25 * (days.dayofweek >= 4)
        y = rng.poisson(base[r] * dow).astype(float)
        rows.append(pd.DataFrame({"route_id": r, "fecha": days, "pasajeros": y}))
    series = pd.concat(rows, ignore_index=True)
    series.loc[series.sample(20, random_state=1).index, "pasajeros"] = np.nan      # dias desconocidos
    truth = series.set_index(["route_id", "fecha"])["pasajeros"]
    parts = []
    for split, (o0, o1) in {"val": ("2022-12-31", "2023-05-31"), "test": ("2023-06-30", "2023-12-01")}.items():
        for o in pd.date_range(o0, o1):
            for r in ROUTES:
                d = pd.date_range(o + pd.Timedelta(days=1), periods=30)
                yt = truth.reindex(pd.MultiIndex.from_product([[r], d])).to_numpy()
                for m, sd in MODELS.items():
                    pt = np.clip(base[r] * (1 + rng.normal(0, sd, 30)), 0, None)
                    parts.append(pd.DataFrame({"origin_date": o, "date": d, "horizon": np.arange(1, 31), "route_id": r,
                                               "model": m, "y_true": yt, "point": pt,
                                               "upper_q90": pt * 1.15, "split": split}))
    sp, fp = tmp_path / "series.csv", tmp_path / "rolling.csv"
    series.to_csv(sp, index=False)
    pd.concat(parts, ignore_index=True).to_csv(fp, index=False)
    return sp, fp


def test_loaders_normalizan_esquema_real(tmp_path):
    sp, fp = make_real_shaped(tmp_path)
    s = load_series(sp)
    assert list(s.columns) == ["date", "route_id", "y"] and s["route_id"].str.match(r"^\d{5}-\d{5}$").all()
    e = load_eval_frame(fp, split="test", step_days=10)
    assert set(e["split"]) == {"test"} and e["origin_date"].dt.normalize().nunique() < 30


def test_seleccion_con_validacion_no_usa_test(tmp_path):
    sp, fp = make_real_shaped(tmp_path)
    s, v = load_series(sp), load_eval_frame(fp, split="val", step_days=10)
    best = select_best_by_validation(v, s)
    assert best["nn_model"] == "mlp" and best["baseline_model"] == "ridge"


def test_cli_full_con_datos_reales_formato(tmp_path):
    sp, fp = make_real_shaped(tmp_path)
    out = tmp_path / "out"
    r = cli.run(cli.build_parser().parse_args(
        ["--mode", "full", "--config", str(synthetic_ops_config(tmp_path)),
         "--series-path", str(sp), "--forecast-path", str(fp), "--allow-illustrative",
         "--no-figures", "--out-dir", str(out)]))
    m = r["manifest"]
    assert m["data_scope"] == "REAL" and m["nn_model"] == "mlp" and m["baseline_model"] == "ridge"
    assert r["manifest"]["ops_scenario_label"] == "ILUSTRATIVO"
    assert (out / "tables" / "m1_business.csv").exists()


def test_cli_cuantil_distinto_de_p90_falla_claro(tmp_path):
    sp, fp = make_real_shaped(tmp_path)
    with pytest.raises(SystemExit, match="Cuantil"):
        cli.run(cli.build_parser().parse_args(
            ["--mode", "full", "--config", str(synthetic_ops_config(tmp_path)),
             "--series-path", str(sp), "--forecast-path", str(fp), "--allow-illustrative",
             "--quantile", "0.85", "--no-figures", "--out-dir", str(tmp_path / "o")]))


# ------------------------------------------------------------ servicio unico forecast -> plan
def fake_forecast(route_id, origin_date, horizon=30, quantile=0.90, model=None):
    """Mismo contrato que transport_ai.forecasting.infer.forecast (columnas y tipos)."""
    d = pd.date_range(pd.Timestamp(origin_date) + pd.Timedelta(days=1), periods=30)
    pt = np.full(30, 1200.0 if route_id.startswith("50001") else 900.0)
    up = pt * (1 + (quantile - 0.5))
    return pd.DataFrame({"date": d, "route_id": route_id, "point": pt, "upper_quantile": up,
                         "origin_date": pd.Timestamp(origin_date), "model_version": "m1-v2",
                         "horizon": np.arange(1, 31), "quantile": quantile, "model": model or "mlp",
                         "observed": np.nan}).head(horizon)


ROUTES_DF = pd.DataFrame({"route_id": ROUTES})


def test_plan_route_une_ida_y_regreso_y_responde_a_controles():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        cfg = load_ops_config(synthetic_ops_config(Path(d)))
    base = plan_route("50001-11001", "2023-12-31", 0.90, cfg, forecast_fn=fake_forecast, routes=ROUTES_DF)
    assert base["circuit_routes"] == ["50001-11001", "11001-50001"]
    assert len(base["totals"]) == 30 and base["scenario"] == "ILUSTRATIVO"
    assert {"departures", "vehicles", "drivers", "capacity_offered", "scenario"} <= set(base["plan"].columns)
    assert not base["plan"]["return_assumed"].any()
    low_occ = plan_route("50001-11001", "2023-12-31", 0.90, cfg, occupancy_target=0.60,
                         forecast_fn=fake_forecast, routes=ROUTES_DF)
    assert low_occ["totals"]["vehicles"].sum() >= base["totals"]["vehicles"].sum()
    point = plan_route("50001-11001", "2023-12-31", None, cfg, forecast_fn=fake_forecast, routes=ROUTES_DF)
    assert point["plan"]["demand_basis"].iloc[0] == "point"
    q85 = plan_route("50001-11001", "2023-12-31", 0.85, cfg, forecast_fn=fake_forecast, routes=ROUTES_DF)
    assert q85["plan"]["demand_basis"].iloc[0] == "upper_q85"


def test_ruta_sin_regreso_modelado_es_circuito_propio():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        cfg = load_ops_config(synthetic_ops_config(Path(d)))
    r = plan_route("73001-11001", "2023-12-31", 0.90, cfg, forecast_fn=fake_forecast, routes=ROUTES_DF)
    assert r["circuit_routes"] == ["73001-11001"] and r["plan"]["return_assumed"].all()


def test_ruta_no_modelada_falla(tmp_path):
    cfg = load_ops_config(synthetic_ops_config(tmp_path))
    with pytest.raises(ValueError, match="no modelada"):
        plan_route("00000-00000", "2023-12-31", 0.90, cfg, forecast_fn=fake_forecast, routes=ROUTES_DF)


def test_forecast_to_ops_frame_valida_contrato():
    with pytest.raises(ValueError, match="contrato"):
        forecast_to_ops_frame(fake_forecast("50001-11001", "2023-12-31").drop(columns=["upper_quantile"]))
