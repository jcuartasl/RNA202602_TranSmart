"""Valor operativo del pronostico (P2): pasajeros sin atender, vehiculos-dia sobrantes y costos.

Protocolo
---------
1. Se usan origenes SIN solapamiento (cada fecha del test cuenta una vez).
2. Plan = plan_operations(pronostico, cuantil | punto)             -> flota decidida de antemano.
3. Oraculo = plan_operations(demanda observada)                     -> flota que habria bastado.
4. Pasajeros sin atender (por sentido) = max(0, demanda_real - vehiculos*vueltas*asientos*limite_fisico)
5. Vehiculos-dia sobrantes = max(0, vehiculos_plan - vehiculos_oraculo)  (faltantes: la diferencia opuesta)

Limitacion: la demanda observada ya esta limitada por la oferta (quien no encontro silla no aparece)
y el modelo es agregado diario, sin horarios. Las cifras subestiman el faltante real.
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ..forecasting.rolling_origin import non_overlapping_subset
from .calculator import plan_operations
from .config import OpsConfig, as_ops_config

DECISIONS = {"point": None, "q90": 0.90}


def decision_table(eval_df: pd.DataFrame, cfg, model: str, quantile: Optional[float],
                   horizon: int = 30) -> pd.DataFrame:
    """Detalle diario circuito x fecha de una decision (modelo, cuantil) frente a la realidad."""
    cfg = as_ops_config(cfg)
    sub = eval_df[eval_df["model"] == model].dropna(subset=["y_true"])
    if sub.empty:
        raise ValueError(f"Sin filas para el modelo '{model}'")
    sub = non_overlapping_subset(sub, horizon)
    planned = plan_operations(sub, cfg, quantile=quantile, horizon=None, validate=False)
    truth = sub.assign(point=sub["y_true"])
    oracle = plan_operations(truth, cfg, quantile=None, horizon=None, validate=False)
    keys = [c for c in ("origin_date", "model", "forecast_scenario", "date", "circuit_id")
            if c in planned.columns]
    m = planned.merge(oracle[keys + ["demand_out", "demand_ret", "vehicles", "drivers"]],
                      on=keys, suffixes=("", "_oracle"))
    cap = m["vehicles"] * m["laps_per_vehicle"] * m["seats_per_vehicle"] * cfg.physical_occupancy_limit
    m["true_demand_out"] = m["demand_out_oracle"]
    m["true_demand_ret"] = m["demand_ret_oracle"]
    m["unserved_out"] = (m["true_demand_out"] - cap).clip(lower=0).fillna(0.0)
    m["unserved_ret"] = (m["true_demand_ret"] - cap).clip(lower=0).fillna(0.0)
    m["unserved"] = m["unserved_out"] + m["unserved_ret"]
    m["true_demand"] = m["true_demand_out"].fillna(0) + m["true_demand_ret"].fillna(0)
    m["surplus_vehicles"] = (m["vehicles"] - m["vehicles_oracle"]).clip(lower=0)
    m["shortage_vehicles"] = (m["vehicles_oracle"] - m["vehicles"]).clip(lower=0)
    m["surplus_drivers"] = (m["drivers"] - m["drivers_oracle"]).clip(lower=0)
    m["decision_quantile"] = np.nan if quantile is None else quantile
    return m


def value_of_forecast(eval_df: pd.DataFrame, cfg, models: Mapping[str, str],
                      decisions: Mapping[str, Optional[float]] = DECISIONS,
                      horizon: int = 30):
    """Tabla m1_business: para cada rol->modelo (p.ej. {'red': 'gru', 'referencia': 'sarima'}) y
    cada decision (punto / P90): faltantes, sobrantes y costos.

    Devuelve (resumen, detalle_diario). Los modelos 'mejor red'/'mejor referencia' deben
    elegirse con VALIDACION, no con test.
    """
    cfg = as_ops_config(cfg)
    cfg.require_costs()
    rows, details = [], []
    for role, model in models.items():
        for dname, q in decisions.items():
            d = decision_table(eval_df, cfg, model, q, horizon)
            d["role"], d["decision"] = role, dname
            details.append(d)
            unserved = float(d["unserved"].sum())
            surplus = float(d["surplus_vehicles"].sum())
            rows.append(dict(
                role=role, model=model, decision=dname, quantile=q,
                n_origins=int(d["origin_date"].nunique()) if "origin_date" in d else np.nan,
                n_circuit_days=len(d), true_passengers=float(d["true_demand"].sum()),
                unserved_passengers=unserved,
                unserved_pct=100 * unserved / max(float(d["true_demand"].sum()), 1e-12),
                surplus_vehicle_days=surplus,
                shortage_vehicle_days=float(d["shortage_vehicles"].sum()),
                planned_vehicle_days=float(d["vehicles"].sum()),
                oracle_vehicle_days=float(d["vehicles_oracle"].sum()),
                surplus_driver_days=float(d["surplus_drivers"].sum()),
                cost_unserved_cop=unserved * cfg.cost_unserved_passenger_cop,
                cost_excess_cop=surplus * cfg.cost_excess_vehicle_day_cop,
            ))
    s = pd.DataFrame(rows)
    s["total_cost_cop"] = s["cost_unserved_cop"] + s["cost_excess_cop"]
    s["scenario"] = cfg.scenario_label
    return s, pd.concat(details, ignore_index=True)


def newsvendor_tau(cost_unserved_pax: float, cost_excess_vehicle_day: float,
                   pax_capacity_per_vehicle_day: float) -> float:
    """Cuantil optimo del vendedor de periódicos: tau* = Cu/(Cu+Co), en unidades de pasajero.

    Co por plaza = costo_vehiculo_dia / plazas_por_vehiculo_dia (el exceso se mide en plazas sin usar).
    """
    if min(cost_unserved_pax, cost_excess_vehicle_day, pax_capacity_per_vehicle_day) <= 0:
        raise ValueError("Costos y capacidad deben ser > 0")
    co = cost_excess_vehicle_day / pax_capacity_per_vehicle_day
    return cost_unserved_pax / (cost_unserved_pax + co)


def pax_capacity_per_vehicle_day(cfg, spec=None) -> float:
    cfg = as_ops_config(cfg)
    spec = spec or (cfg.circuits[0] if cfg.circuits else None)
    seats = cfg.seats(spec) if spec else cfg.vehicle_seats[cfg.default_vehicle_class]
    cyc = cfg.cycle(spec) if spec else cfg.default_cycle_hours
    return seats * max(1.0, np.floor(cfg.hours_operation_day / cyc)) * cfg.physical_occupancy_limit


def newsvendor_tau_by_circuit(cfg, route_ids=None) -> pd.DataFrame:
    """Calcula tau* por circuito; la capacidad diaria depende del ciclo y las vueltas."""
    cfg = as_ops_config(cfg)
    cfg.require_costs()
    if route_ids is None:
        circuits = cfg.circuits or ()
    else:
        circuits = tuple({cfg.resolve(str(route))[0].circuit_id: cfg.resolve(str(route))[0]
                          for route in route_ids}.values())
    rows = []
    for spec in circuits:
        capacity = pax_capacity_per_vehicle_day(cfg, spec)
        tau = newsvendor_tau(cfg.cost_unserved_passenger_cop,
                             cfg.cost_excess_vehicle_day_cop, capacity)
        rows.append({"circuit_id": spec.circuit_id, "cycle_hours": cfg.cycle(spec),
                     "cycle_source": "circuit_specific" if spec.cycle_hours is not None else "default_assumption",
                     "pax_capacity_per_vehicle_day": capacity, "tau_star": tau,
                     "nearest_supported_quantile": "P95" if tau > 0.90 else "P90",
                     "scenario": cfg.scenario_label})
    return pd.DataFrame(rows)


def breakeven_ratio(summary: pd.DataFrame, a: str = "point", b: str = "q90") -> pd.DataFrame:
    """Razon r = C_falta(por pasajero) / C_exceso(por vehiculo-dia) a partir de la cual la
    decision `b` (P90) cuesta menos que `a` (puntual), para cada (rol, modelo).

    Costo/C_exceso = U*r + S  =>  r* = (S_b - S_a)/(U_a - U_b).
    """
    rows = []
    for (role, model), g in summary.groupby(["role", "model"]):
        ga, gb = g[g["decision"] == a], g[g["decision"] == b]
        if ga.empty or gb.empty:
            continue
        Ua, Sa = float(ga["unserved_passengers"].iloc[0]), float(ga["surplus_vehicle_days"].iloc[0])
        Ub, Sb = float(gb["unserved_passengers"].iloc[0]), float(gb["surplus_vehicle_days"].iloc[0])
        dU, dS = Ua - Ub, Sb - Sa
        if dU > 0 and dS >= 0:
            r, note = dS / dU, f"{b} conviene cuando r > r*"
        elif dU > 0 and dS < 0:
            r, note = 0.0, f"{b} domina a {a} (menos faltantes y menos sobrantes)"
        elif dU <= 0 and dS < 0:
            r, note = np.inf, f"{a} conviene salvo que r sea muy bajo; {b} no reduce faltantes"
        else:
            r, note = np.inf, f"{a} domina a {b}"
        rows.append(dict(role=role, model=model, a=a, b=b, delta_unserved=dU, delta_surplus=dS,
                         breakeven_ratio_pax_per_vehicle_day=r, note=note))
    return pd.DataFrame(rows)


def ratio_sweep(summary: pd.DataFrame, ratios: Optional[Sequence[float]] = None) -> pd.DataFrame:
    """Costo normalizado (en unidades de C_exceso) = U*r + S para cada decision y razon r."""
    ratios = np.asarray(ratios if ratios is not None else np.logspace(-1, 3, 41), dtype=float)
    rows = []
    for _, row in summary.iterrows():
        for r in ratios:
            rows.append(dict(role=row["role"], model=row["model"], decision=row["decision"], ratio=r,
                             cost_in_excess_units=row["unserved_passengers"] * r + row["surplus_vehicle_days"]))
    out = pd.DataFrame(rows)
    best = out.loc[out.groupby(["role", "model", "ratio"])["cost_in_excess_units"].idxmin()]
    best = best.rename(columns={"decision": "best_decision"})[["role", "model", "ratio", "best_decision"]]
    return out.merge(best, on=["role", "model", "ratio"])
