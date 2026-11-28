"""Dimensionamiento de despachos, vehiculos y conductores a partir de un pronostico.

Formulas (aproximacion agregada por dia, SIN horarios de salida):
  despachos   = ceil(pasajeros / (asientos * ocupacion_objetivo))
  vueltas     = max(1, floor(horas_operacion / ciclo))       # ciclo = ida + regreso + alistamiento
  vehiculos   = ceil(despachos / vueltas)
  h_servicio  = despachos * (ciclo + horas_auxiliares)
  conductores = max(vehiculos * cond_por_vehiculo,
                    ceil(h_servicio / (horas_efectivas * (1 - ausentismo))))
Si se da `return_map` ({ruta_ida: ruta_regreso}), los despachos vinculantes son
max(ida, regreso): un vehiculo con ciclo ida/regreso sirve ambos sentidos con la misma flota.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PLAN_REQUIRED, OpsConfig

OUT_COLS = ["date", "route_id", "demand_used", "departures", "vehicles", "drivers",
            "capacity_offered", "service_hours", "trips_per_vehicle", "cycle_exceeds_shift",
            "scenario", "illustrative"]


def _ceil(x):
    """ceil robusto a ruido de punto flotante (6.000000000001 -> 6)."""
    return np.ceil(np.round(np.asarray(x, dtype=float), 9))


def _validate_forecast(df: pd.DataFrame, demand_col: str) -> None:
    for c in ("date", "route_id", demand_col):
        if c not in df.columns:
            raise ValueError(f"forecast_df no tiene la columna '{c}'")
    if df[demand_col].isna().any():
        raise ValueError(f"'{demand_col}' contiene NaN")
    if (df[demand_col] < 0).any():
        raise ValueError(f"'{demand_col}' contiene valores negativos")


def _route_params(cfg: OpsConfig, routes) -> pd.DataFrame:
    rows = {}
    for r in routes:
        p = {n: float(cfg.get(n, r)) for n in PLAN_REQUIRED}
        if p["seats_per_vehicle"] <= 0:
            raise ValueError(f"{r}: seats_per_vehicle debe ser > 0")
        if not (0 < p["occupancy_target"] <= 1):
            raise ValueError(f"{r}: occupancy_target debe estar en (0, 1]")
        if p["round_trip_cycle_hours"] <= 0 or p["hours_operation_day"] <= 0:
            raise ValueError(f"{r}: ciclo y horas de operacion deben ser > 0")
        if not (0 <= p["absenteeism_rate"] < 1):
            raise ValueError(f"{r}: absenteeism_rate debe estar en [0, 1)")
        if p["hours_effective_per_driver"] <= 0:
            raise ValueError(f"{r}: hours_effective_per_driver debe ser > 0")
        rows[r] = p
    return pd.DataFrame.from_dict(rows, orient="index")


def plan_operations(forecast_df: pd.DataFrame, cfg: OpsConfig, demand_col: str = "point",
                    demand_multiplier: float = 1.0, scenario: str = "base",
                    return_map: dict | None = None) -> pd.DataFrame:
    """Contrato de P2: plan_operations(forecast_df, ops_config). Devuelve enteros no negativos.

    demand_col: 'point' o 'upper_quantile' (el cuantil lo fija P1 en forecast()).
    Sin return_map conserva el indice y el orden de las filas de entrada.
    """
    cfg.require(PLAN_REQUIRED)
    _validate_forecast(forecast_df, demand_col)
    if demand_multiplier < 0:
        raise ValueError("demand_multiplier debe ser >= 0")
    df = forecast_df.copy()
    if return_map:  # el cruce ida/regreso necesita un indice unico
        df = df.reset_index(drop=True)
    pr = _route_params(cfg, df["route_id"].unique())
    p = pr.loc[df["route_id"]]
    p.index = df.index

    pax = df[demand_col].astype(float) * demand_multiplier
    per_dep = p["seats_per_vehicle"] * p["occupancy_target"]
    out = pd.DataFrame({"date": df["date"], "route_id": df["route_id"], "demand_used": pax})
    out["departures"] = pd.Series(_ceil(pax / per_dep), index=df.index).astype(int)

    if return_map:
        out = _apply_return(out, return_map)
        p = p.loc[out.index]
    dep = out["departures"]
    trips = pd.Series(np.maximum(1, np.floor(p["hours_operation_day"] / p["round_trip_cycle_hours"])),
                      index=out.index)
    out["vehicles"] = _ceil(dep / trips)
    hours = dep * (p["round_trip_cycle_hours"] + p["ancillary_hours_per_departure"])
    eff = p["hours_effective_per_driver"] * (1 - p["absenteeism_rate"])
    min_simult = out["vehicles"] * p["drivers_per_vehicle_simultaneous"]
    out["drivers"] = np.where(dep > 0, np.maximum(min_simult, _ceil(hours / eff)), 0)
    out["capacity_offered"] = dep * p["seats_per_vehicle"]
    out["service_hours"] = hours
    out["trips_per_vehicle"] = trips
    out["cycle_exceeds_shift"] = p["round_trip_cycle_hours"] > p["hours_operation_day"]
    out["scenario"] = scenario + (" [ILUSTRATIVO]" if cfg.illustrative else "")
    out["illustrative"] = bool(cfg.illustrative)
    for c in ("vehicles", "drivers", "capacity_offered", "trips_per_vehicle"):
        out[c] = out[c].astype(int)
    return out[OUT_COLS]


def _apply_return(out: pd.DataFrame, return_map: dict) -> pd.DataFrame:
    """Despachos vinculantes = max(ida, regreso) por fecha; elimina las filas de la ruta de regreso."""
    res = out.copy()
    res["_ret"] = 0
    for o, r in return_map.items():
        rr = res[res["route_id"] == r].set_index("date")["departures"]
        ro = res[res["route_id"] == o]
        res.loc[ro.index, "_ret"] = ro["date"].map(rr).fillna(0).astype(int).values
    res = res[~res["route_id"].isin(set(return_map.values()))].copy()
    res["departures"] = np.maximum(res["departures"], res["_ret"]).astype(int)
    return res.drop(columns="_ret")
