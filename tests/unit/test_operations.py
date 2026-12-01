"""Tests del motor operativo, escenarios y costos (P2). Valores esperados calculados a mano."""
import copy

import numpy as np
import pandas as pd
import pytest

from transport_ai.operations import costs as C
from transport_ai.operations import scenarios as S
from transport_ai.operations.calculator import daily_totals, plan_operations, validate_forecast_df
from transport_ai.operations.config import ConfigError, load_ops_config

RAW = {
    "config_version": "test",
    "default_vehicle_class": "bus",
    "vehicle_classes": {"bus": {"seats": {"value": 40}}},
    "occupancy_target": {"value": 0.85},
    "physical_occupancy_limit": {"value": 1.0},
    "hours_operation_day": {"value": 12.0},
    "default_round_trip_cycle_hours": {"value": 4.0},
    "min_service_departures": {"value": 0},
    "hours_effective_per_driver": {"value": 8.0},
    "absenteeism_rate": {"value": 0.05},
    "absenteeism_on_simultaneous": {"value": True},
    "circuits": [{"id": "C1", "outbound": "A_OUT", "return": "A_RET", "vehicle_class": "bus",
                  "round_trip_cycle_hours": None}],
    "costs": {"cost_unserved_passenger_cop": {"value": 100.0},
              "cost_excess_vehicle_day_cop": {"value": 1000.0}},
    "fleet_options": {"arrendada": {"cost_per_vehicle_day": {"value": 500.0}, "carry_all_year": False,
                                    "max_vehicles": 5},
                      "propia": {"cost_per_vehicle_day": {"value": 100.0}, "carry_all_year": True}},
}


@pytest.fixture
def cfg():
    return load_ops_config(copy.deepcopy(RAW))


def fc(out, ret=None, q90=None, route_out="A_OUT", route_ret="A_RET", n=30, origin="2025-01-01"):
    """Pronostico constante de n dias."""
    dates = pd.date_range("2025-01-02", periods=n)
    parts = [pd.DataFrame({"route_id": route_out, "date": dates, "point": float(out),
                           "upper_q90": float(out if q90 is None else q90)})]
    if ret is not None:
        parts.append(pd.DataFrame({"route_id": route_ret, "date": dates, "point": float(ret),
                                   "upper_q90": float(ret if q90 is None else q90)}))
    df = pd.concat(parts, ignore_index=True)
    df["origin_date"] = pd.Timestamp(origin)
    return df


def first(plan):
    return plan.iloc[0]


# ----------------------------------------------------------------- formulas a mano
def test_basic_numbers_by_hand(cfg):
    # 340 pax / (40*0.85=34) = 10 salidas; vueltas=floor(12/4)=3; vehiculos=ceil(10/3)=4
    # horas=10*4=40 ; conductores_horas=ceil(40/(8*0.95=7.6))=ceil(5.26)=6 ; simultaneo=ceil(4/0.95)=5
    p = first(plan_operations(fc(340), cfg))
    assert (p.dep_out, p.departures, p.laps_per_vehicle, p.vehicles) == (10, 10, 3, 4)
    assert p.service_hours == 40
    assert p.drivers == 6


def test_zero_demand_is_zero_and_no_division_error(cfg):
    p = plan_operations(fc(0, ret=0), cfg)
    assert (p[["departures", "vehicles", "drivers", "capacity_offered"]] == 0).all().all()


def test_min_service_departures_applies():
    raw = copy.deepcopy(RAW)
    raw["min_service_departures"] = {"value": 2}
    p = first(plan_operations(fc(0, ret=0), load_ops_config(raw)))
    assert p.departures == 2 and p.vehicles == 1 and p.drivers >= 1


def test_ceil_boundary_exact_and_float_noise(cfg):
    assert first(plan_operations(fc(34.0), cfg)).dep_out == 1              # exacto en el limite
    assert first(plan_operations(fc(34.0 + 1e-11), cfg)).dep_out == 1      # ruido de punto flotante
    assert first(plan_operations(fc(34.001), cfg)).dep_out == 2            # realmente excede
    raw = copy.deepcopy(RAW)
    raw["vehicle_classes"]["bus"]["seats"] = {"value": 30}
    raw["occupancy_target"] = {"value": 0.7}                                # 30*0.7 puede ser 20.999999999999996
    assert first(plan_operations(fc(21.0), load_ops_config(raw))).dep_out == 1


def test_round_trip_uses_max_not_sum(cfg):
    p = first(plan_operations(fc(340, ret=170), cfg))
    assert (p.dep_out, p.dep_ret, p.departures) == (10, 5, 10)             # max(10, 5), no 15
    assert p.vehicles == 4
    assert not p.return_assumed


def test_return_series_missing_is_flagged(cfg):
    p = first(plan_operations(fc(340), cfg))
    assert p.return_assumed and pd.isna(p.dep_ret)


def test_unknown_route_becomes_own_circuit(cfg):
    p = first(plan_operations(fc(100, route_out="Z_OUT"), cfg))
    assert p.circuit_id == "Z_OUT" and p.return_assumed


def test_cycle_longer_than_day_gives_one_lap_and_flag():
    raw = copy.deepcopy(RAW)
    raw["default_round_trip_cycle_hours"] = {"value": 20.0}
    p = first(plan_operations(fc(340), load_ops_config(raw)))
    assert p.laps_per_vehicle == 1 and p.vehicles == 10 and p.cycle_exceeds_day


def test_demand_plus_minus_10pct_not_proportional(cfg):
    base = first(plan_operations(fc(340), cfg)).vehicles                    # 4
    low = first(plan_operations(fc(340), cfg, demand_multiplier=0.9)).vehicles   # 306/34=9 -> ceil(9/3)=3
    high = first(plan_operations(fc(340), cfg, demand_multiplier=1.1)).vehicles  # 374/34=11 -> ceil(11/3)=4
    assert (base, low, high) == (4, 3, 4)       # -25 % y 0 %, no -10 % y +10 %


def test_quantile_and_occupancy_controls_change_plan(cfg):
    df = fc(300, q90=400)
    v_point = first(plan_operations(df, cfg, quantile=None)).vehicles       # ceil(300/34)=9 -> 3
    v_q90 = first(plan_operations(df, cfg, quantile=0.90)).vehicles         # ceil(400/34)=12 -> 4
    assert (v_point, v_q90) == (3, 4)
    v_occ = first(plan_operations(df, cfg.with_params(occupancy_target=0.5), quantile=None)).vehicles
    assert v_occ > v_point                                                   # menos ocupacion objetivo => mas flota


def test_missing_quantile_column_raises(cfg):
    df = fc(300).drop(columns="upper_q90")
    with pytest.raises(KeyError):
        plan_operations(df, cfg, quantile=0.90)


def test_outputs_are_nonnegative_integers(cfg):
    p = plan_operations(pd.concat([fc(10, 5), fc(500, 500, route_out="B_OUT", route_ret="B_RET")]), cfg)
    for c in ("departures", "vehicles", "drivers", "capacity_offered", "laps_per_vehicle"):
        assert np.issubdtype(p[c].dtype, np.integer) and (p[c] >= 0).all()


def test_exactly_30_rows_per_route_required(cfg):
    with pytest.raises(ValueError, match="30 filas"):
        plan_operations(fc(300, n=29), cfg)
    plan_operations(fc(300, n=29), cfg, horizon=None)                       # se puede desactivar


def test_quantile_crossing_rejected(cfg):
    with pytest.raises(ValueError, match="Cruce"):
        validate_forecast_df(fc(300, q90=200))


def test_scenario_label_propagates(cfg):
    df = fc(300).assign(scenario="demo")
    assert first(plan_operations(df, cfg)).scenario == "demo|REAL"


# ----------------------------------------------------------------- configuracion
def test_null_critical_parameter_raises_clear_error():
    raw = copy.deepcopy(RAW)
    raw["hours_effective_per_driver"] = {"value": None, "unit": "h", "source": "por verificar"}
    with pytest.raises(ConfigError, match="hours_effective_per_driver"):
        load_ops_config(raw)


def test_illustrative_fallback_is_labelled():
    raw = copy.deepcopy(RAW)
    raw["hours_effective_per_driver"] = {"value": None, "illustrative_value": 8.0}
    with pytest.raises(ConfigError):
        load_ops_config(raw, allow_illustrative=False)
    c = load_ops_config(raw, allow_illustrative=True)
    assert c.scenario_label == "ILUSTRATIVO" and "hours_effective_per_driver" in c.illustrative_fields


def test_invalid_values_rejected():
    for key, val in [("occupancy_target", 1.5), ("absenteeism_rate", 1.0), ("hours_operation_day", 0)]:
        raw = copy.deepcopy(RAW)
        raw[key] = {"value": val}
        with pytest.raises(ConfigError):
            load_ops_config(raw)


def test_costs_required_lazily():
    raw = copy.deepcopy(RAW)
    raw["costs"]["cost_unserved_passenger_cop"] = {"value": None}
    c = load_ops_config(raw)                       # el plan no necesita costos
    plan_operations(fc(300), c)
    with pytest.raises(ConfigError, match="costos"):
        c.require_costs()


def test_synthetic_scenario_labels_do_not_depend_on_live_yaml():
    raw = copy.deepcopy(RAW)
    raw["scenario_label"] = "SUPUESTO_DOCUMENTADO"
    assert load_ops_config(raw).scenario_label == "SUPUESTO_DOCUMENTADO"
    raw["hours_effective_per_driver"] = {"value": None, "illustrative_value": 8.0}
    assert load_ops_config(raw, allow_illustrative=True).scenario_label == "ILUSTRATIVO"


# ----------------------------------------------------------------- escenarios
def test_demand_scenarios_table(cfg):
    out = S.demand_scenarios(fc(340), cfg)
    assert list(out["demand_multiplier"]) == [0.9, 1.0, 1.1]
    assert out.loc[0, "pct_change_vehicle_days"] == pytest.approx(-25.0)
    assert out.loc[2, "pct_change_vehicle_days"] == pytest.approx(0.0)


def test_influence_ranking_orders_parameters(cfg):
    r = S.influence_ranking(fc(340), cfg)
    assert set(r["param"]) >= {"occupancy_target", "demand_multiplier", "absenteeism_rate"}
    assert r["abs_max_elasticity"].is_monotonic_decreasing
    # el ausentismo no afecta vehiculos
    assert r.loc[r["param"] == "absenteeism_rate", "elasticity_vehicle_days"].iloc[0] == 0


def test_rounding_steps_are_staircase(cfg):
    c = S.rounding_step_curve(cfg, "C1", demand_grid=np.linspace(0, 400, 401))
    assert c["vehicles"].is_monotonic_increasing
    assert c["vehicles"].nunique() < len(c) / 10   # pocos escalones, no una recta


def test_select_forecast_requires_choice():
    df = pd.concat([fc(1).assign(model="a"), fc(1).assign(model="b")])
    with pytest.raises(ValueError):
        S.select_forecast(df)


def test_high_season_extra_weekday_matched(cfg):
    dates = pd.date_range("2025-11-01", "2025-12-31")
    rows = []
    for d in dates:
        peak = d >= pd.Timestamp("2025-12-15")
        rows.append({"route_id": "A_OUT", "date": d, "point": 680.0 if peak else 340.0})
        rows.append({"route_id": "A_RET", "date": d, "point": 680.0 if peak else 340.0})
    plan = plan_operations(pd.DataFrame(rows), cfg, horizon=None, validate=False)
    out = S.high_season_extra(plan, recurring=[{"start_md": "12-15", "end_md": "12-31"}])
    allr = out[out["circuit_id"] == "ALL"].iloc[0]
    # normal: 340/34=10 -> ceil(10/3)=4 ; pico: 680/34=20 -> ceil(20/3)=7 ; extra=3
    assert allr.normal_vehicles_median == 4 and allr.peak_vehicles == 7 and allr.peak_extra_vehicles == 3
    assert allr.season_days == 17


def test_fleet_options_recommendation(cfg):
    t = S.fleet_option_analysis(extra_vehicles=3, season_days=10, cfg=cfg)
    # arrendada: 3*10*500=15000 ; propia: 3*365*100=109500
    assert t.set_index("option").loc["arrendada", "total_cost_cop"] == 15000
    assert t.set_index("option").loc["propia", "total_cost_cop"] == 109500
    assert t.loc[t["recommended"], "option"].iloc[0] == "arrendada"
    t2 = S.fleet_option_analysis(extra_vehicles=6, season_days=10, cfg=cfg)   # arrendada tope 5 -> infactible
    assert t2.loc[t2["recommended"], "option"].iloc[0] == "propia"


# ----------------------------------------------------------------- costos
def eval_frame(point, true, n=30, model="m", q90=None):
    dates = pd.date_range("2025-01-02", periods=n)
    parts = []
    for rid in ("A_OUT", "A_RET"):
        parts.append(pd.DataFrame({"origin_date": pd.Timestamp("2025-01-01"), "date": dates, "horizon": range(1, n + 1),
                                   "route_id": rid, "model": model, "y_true": float(true),
                                   "point": float(point), "upper_q90": float(point if q90 is None else q90)}))
    return pd.concat(parts, ignore_index=True)


def test_under_forecast_counts_unserved_by_hand(cfg):
    # plan: 300 -> 9 salidas -> 3 vehiculos ; capacidad = 3*3*40 = 360 por sentido
    # real 400 -> 40 sin atender por sentido y dia = 80 pax/dia * 30 = 2400
    # oraculo: 400/34=12 -> 4 vehiculos -> faltante 1 vehiculo/dia (30)
    s, d = C.value_of_forecast(eval_frame(300, 400), cfg, {"red": "m"}, decisions={"point": None})
    r = s.iloc[0]
    assert r.unserved_passengers == 2400 and r.surplus_vehicle_days == 0 and r.shortage_vehicle_days == 30
    assert r.cost_unserved_cop == 2400 * 100 and r.total_cost_cop == 2400 * 100


def test_over_forecast_counts_surplus_by_hand(cfg):
    # plan 400 -> 4 vehiculos ; oraculo 300 -> 3 ; sobrante 1 vehiculo/dia * 30
    s, _ = C.value_of_forecast(eval_frame(400, 300), cfg, {"red": "m"}, decisions={"point": None})
    r = s.iloc[0]
    assert r.unserved_passengers == 0 and r.surplus_vehicle_days == 30
    assert r.cost_excess_cop == 30 * 1000


def test_q90_reduces_unserved_and_raises_surplus(cfg):
    s, _ = C.value_of_forecast(eval_frame(300, 400, q90=450), cfg, {"red": "m"})
    p, q = s[s.decision == "point"].iloc[0], s[s.decision == "q90"].iloc[0]
    assert q.unserved_passengers < p.unserved_passengers
    assert q.surplus_vehicle_days >= p.surplus_vehicle_days


def test_breakeven_formula():
    s = pd.DataFrame([
        dict(role="r", model="m", decision="point", unserved_passengers=1000.0, surplus_vehicle_days=10.0),
        dict(role="r", model="m", decision="q90", unserved_passengers=200.0, surplus_vehicle_days=50.0)])
    b = C.breakeven_ratio(s).iloc[0]
    assert b.breakeven_ratio_pax_per_vehicle_day == pytest.approx(40 / 800)
    # en r*, ambos costos coinciden
    r = b.breakeven_ratio_pax_per_vehicle_day
    assert 1000 * r + 10 == pytest.approx(200 * r + 50)


def test_newsvendor_tau():
    # Cu=100/pax ; vehiculo-dia 1000 con 120 plazas => Co=8.33/plaza => tau=100/108.33
    assert C.newsvendor_tau(100, 1000, 120) == pytest.approx(100 / (100 + 1000 / 120))
    with pytest.raises(ValueError):
        C.newsvendor_tau(0, 1, 1)


def test_costs_require_config():
    raw = copy.deepcopy(RAW)
    raw["costs"]["cost_excess_vehicle_day_cop"] = {"value": None}
    with pytest.raises(ConfigError):
        C.value_of_forecast(eval_frame(300, 300), load_ops_config(raw), {"red": "m"})
