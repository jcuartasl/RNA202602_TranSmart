"""Motor operativo: pronostico de pasajeros -> despachos, vehiculos y conductores.

Firma publica (contrato con P5):
    plan_operations(forecast_df, ops_config, quantile=None, demand_multiplier=1.0) -> DataFrame

Modelo por CIRCUITO (ruta de ida + ruta de regreso) y dia  (docs/m1_math.md, seccion 4):

    dep_s        = ceil( D_s / (asientos * ocupacion_objetivo) )         s in {ida, regreso}
    viajes       = max(dep_ida, dep_regreso, servicio_minimo)            vueltas redondas/dia
    vueltas      = max(1, floor(horas_operacion / ciclo))                vueltas por vehiculo y dia
    vehiculos    = ceil( viajes / vueltas )
    horas_serv   = viajes * ciclo
    conductores  = max( ceil(vehiculos/(1-aus)) [o vehiculos],  ceil(horas_serv / (h_efectivas*(1-aus))) )

Es una aproximacion AGREGADA: no hay horarios de salida ni picos intradia; ignora el
reposicionamiento y la oferta limitando la demanda observada.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .config import ConfigError, OpsConfig, as_ops_config

_ROUND = 9  # decimales antes de ceil/floor: evita 2.0000000001 -> 3


def _ceil(x):
    return np.ceil(np.round(np.asarray(x, dtype=float), _ROUND))


def _floor(x):
    return np.floor(np.round(np.asarray(x, dtype=float), _ROUND))


def demand_column(df: pd.DataFrame, quantile: Optional[float]) -> str:
    """None / 'point' -> 'point'; 0.90 -> 'upper_q90' (debe existir en el pronostico)."""
    if quantile is None or (isinstance(quantile, str) and quantile.lower() == "point"):
        return "point"
    q = float(quantile)
    col = f"upper_q{int(round(q * 100))}"
    if col not in df.columns:
        raise KeyError(f"El pronostico no trae la columna '{col}' (cuantil {q}). "
                       "Pida a P1 ese cuantil o use quantile=None.")
    return col


def validate_forecast_df(df: pd.DataFrame, horizon: Optional[int] = 30) -> None:
    need = {"route_id", "date", "point"}
    if not need.issubset(df.columns):
        raise ValueError(f"Pronostico sin columnas {sorted(need - set(df.columns))}")
    if df["point"].isna().any() or (df["point"] < 0).any():
        raise ValueError("point debe ser no negativo y sin NaN")
    if "upper_q90" in df.columns:
        d = df.dropna(subset=["upper_q90"])
        if (d["upper_q90"] < d["point"]).any():
            raise ValueError("Cruce de cuantiles: upper_q90 < point. Corrija con "
                             "evaluation.fix_quantile_crossing y documente cuantas filas cambio.")
    grp = [c for c in ("origin_date", "model", "scenario") if c in df.columns] + ["route_id"]
    if df.duplicated(grp + ["date"]).any():
        raise ValueError("Fechas duplicadas dentro de (origen, modelo, ruta)")
    if horizon is not None:
        n = df.groupby(grp)["date"].size()
        bad = n[n != horizon]
        if len(bad):
            raise ValueError(f"Se exigen {horizon} filas por ruta; incumplen {len(bad)} grupos "
                             f"(ej. {bad.index[0]} -> {int(bad.iloc[0])})")


def plan_operations(forecast_df: pd.DataFrame, ops_config, quantile: Optional[float] = None,
                    demand_multiplier: float = 1.0, horizon: Optional[int] = 30,
                    validate: bool = True) -> pd.DataFrame:
    """Convierte pronostico en plan operativo por circuito y dia.

    quantile=None usa `point`; quantile=0.90 usa `upper_q90`. demand_multiplier escala la demanda
    (escenarios +-10 %). No reentrena nada: solo aritmetica sobre el pronostico.
    """
    cfg: OpsConfig = as_ops_config(ops_config)
    if demand_multiplier < 0:
        raise ValueError("demand_multiplier debe ser >= 0")
    if validate:
        validate_forecast_df(forecast_df, horizon)
    col = demand_column(forecast_df, quantile)

    df = forecast_df.copy()
    if "scenario" in df.columns:
        df = df.rename(columns={"scenario": "forecast_scenario"})
    df["_demand"] = df[col].astype(float).clip(lower=0.0) * float(demand_multiplier)
    if df["_demand"].isna().any():
        raise ValueError(f"Columna {col} con NaN: no se puede dimensionar")

    res = {r: cfg.resolve(r) for r in df["route_id"].unique()}
    df["circuit_id"] = df["route_id"].map(lambda r: res[r][0].circuit_id)
    df["direction"] = df["route_id"].map(lambda r: res[r][1])
    specs = {s.circuit_id: s for s, _ in res.values()}

    keys = [c for c in ("origin_date", "model", "forecast_scenario") if c in df.columns] + ["date", "circuit_id"]
    piv = (df.groupby(keys + ["direction"], sort=True)["_demand"].sum(min_count=1)
           .unstack("direction").reset_index())
    piv.columns.name = None
    for c in ("out", "ret"):
        if c not in piv.columns:
            piv[c] = np.nan

    seats = piv["circuit_id"].map(lambda c: cfg.seats(specs[c])).to_numpy(float)
    cycle = piv["circuit_id"].map(lambda c: cfg.cycle(specs[c])).to_numpy(float)
    out_d = piv["out"].to_numpy(float)
    ret_d = piv["ret"].to_numpy(float)

    cap_dep = seats * cfg.occupancy_target                       # pasajeros por salida
    dep_out = _ceil(out_d / cap_dep)                             # NaN se propaga
    dep_ret = _ceil(ret_d / cap_dep)
    trips = np.fmax(np.fmax(dep_out, dep_ret), float(cfg.min_service_departures))
    laps = np.maximum(1.0, _floor(cfg.hours_operation_day / cycle))
    vehicles = _ceil(trips / laps)
    service_hours = trips * cycle
    abs_ = cfg.absenteeism_rate
    hours_based = _ceil(service_hours / (cfg.hours_effective_per_driver * (1.0 - abs_)))
    simultaneous = _ceil(vehicles / (1.0 - abs_)) if cfg.absenteeism_on_simultaneous else vehicles
    drivers = np.fmax(hours_based, simultaneous)

    has_ret_spec = piv["circuit_id"].map(lambda c: specs[c].ret is not None).to_numpy()
    out = piv[keys].copy()
    out["route_out"] = piv["circuit_id"].map(lambda c: specs[c].outbound)
    out["route_ret"] = piv["circuit_id"].map(lambda c: specs[c].ret)
    out["demand_basis"] = col
    out["demand_multiplier"] = float(demand_multiplier)
    out["demand_out"] = out_d
    out["demand_ret"] = ret_d
    out["dep_out"] = pd.array(np.where(np.isnan(dep_out), np.nan, dep_out), dtype="Float64").astype("Int64")
    out["dep_ret"] = pd.array(np.where(np.isnan(dep_ret), np.nan, dep_ret), dtype="Float64").astype("Int64")
    out["departures"] = trips.astype("int64")                    # viajes redondos del circuito
    out["laps_per_vehicle"] = laps.astype("int64")
    out["vehicles"] = vehicles.astype("int64")
    out["service_hours"] = service_hours
    out["drivers"] = drivers.astype("int64")
    out["seats_per_vehicle"] = seats
    out["cycle_hours"] = cycle
    out["cycle_source"] = piv["circuit_id"].map(
        lambda c: "circuit_specific" if specs[c].cycle_hours is not None else "default_assumption")
    cap = np.round(trips * seats).astype("int64")
    out["capacity_offered_out"] = np.where(np.isnan(out_d), 0, cap)
    out["capacity_offered_ret"] = np.where(np.isnan(ret_d), 0, cap)
    out["capacity_offered"] = out["capacity_offered_out"] + out["capacity_offered_ret"]
    out["return_assumed"] = np.isnan(ret_d) | np.isnan(out_d) | ~has_ret_spec
    out["cycle_exceeds_day"] = cycle > cfg.hours_operation_day
    fs = out["forecast_scenario"] if "forecast_scenario" in out.columns else "sin_etiqueta"
    out["scenario"] = (fs.astype(str) if hasattr(fs, "astype") else fs) + "|" + cfg.scenario_label
    return out.sort_values(keys).reset_index(drop=True)


def daily_totals(plan: pd.DataFrame) -> pd.DataFrame:
    """Suma de circuitos por dia (y origen/modelo si existen)."""
    keys = [c for c in ("origin_date", "model", "forecast_scenario", "scenario", "date") if c in plan.columns]
    return (plan.groupby(keys, sort=True)[["departures", "vehicles", "drivers", "capacity_offered"]]
            .sum().reset_index())
