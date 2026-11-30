"""Escenarios operativos (P2): +-10 % de demanda, parametro mas influyente, escalones por
redondeo, temporada alta vs semana normal y opciones de flota.

Todas las funciones recalculan SOLO el motor operativo (sin reentrenar modelos).
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from ..forecasting.evaluation import flag_high_season
from .calculator import daily_totals, plan_operations
from .config import ConfigError, OpsConfig, as_ops_config


def select_forecast(df: pd.DataFrame, model: Optional[str] = None,
                    origin_date=None) -> pd.DataFrame:
    """Reduce a un unico (modelo, origen). Si hay ambiguedad, exige elegir (evita mezclar)."""
    out = df
    if "model" in out.columns:
        if model is None:
            if out["model"].nunique() > 1:
                raise ValueError(f"Hay varios modelos {sorted(out['model'].unique())}: indique model=")
        else:
            out = out[out["model"] == model]
    if "origin_date" in out.columns:
        if origin_date is None:
            if out["origin_date"].nunique() > 1:
                raise ValueError("Hay varios origenes: indique origin_date=")
        else:
            out = out[out["origin_date"] == pd.Timestamp(origin_date)]
    if out.empty:
        raise ValueError("Seleccion vacia")
    return out


def _totals(df, cfg, quantile=None, demand_multiplier=1.0, horizon=30):
    plan = plan_operations(df, cfg, quantile=quantile, demand_multiplier=demand_multiplier,
                           horizon=horizon)
    t = daily_totals(plan)
    return plan, t


def _summ(t: pd.DataFrame) -> dict:
    return dict(mean_vehicles_per_day=t["vehicles"].mean(), max_vehicles=int(t["vehicles"].max()),
                mean_drivers_per_day=t["drivers"].mean(), max_drivers=int(t["drivers"].max()),
                vehicle_days=int(t["vehicles"].sum()), driver_days=int(t["drivers"].sum()))


# ----------------------------------------------------------------- demanda +-10 %
def demand_scenarios(forecast_df: pd.DataFrame, cfg, multipliers: Sequence[float] = (0.9, 1.0, 1.1),
                     quantile: Optional[float] = None, model: Optional[str] = None,
                     origin_date=None, horizon: Optional[int] = 30) -> pd.DataFrame:
    """Flota y conductores si la demanda real es -10 %, base o +10 % del pronostico."""
    cfg = as_ops_config(cfg)
    df = select_forecast(forecast_df, model, origin_date)
    rows = []
    for m in multipliers:
        _, t = _totals(df, cfg, quantile, m, horizon)
        rows.append({"demand_multiplier": m, **_summ(t)})
    out = pd.DataFrame(rows)
    base = out.loc[np.isclose(out["demand_multiplier"], 1.0)]
    if len(base):
        b = base.iloc[0]
        out["pct_change_demand"] = (out["demand_multiplier"] - 1.0) * 100
        out["pct_change_vehicle_days"] = (out["vehicle_days"] / b["vehicle_days"] - 1.0) * 100
        out["pct_change_driver_days"] = (out["driver_days"] / b["driver_days"] - 1.0) * 100
    out["scenario"] = cfg.scenario_label
    return out


# ----------------------------------------------------------------- barrido de un parametro
def parameter_sweep(forecast_df: pd.DataFrame, cfg, param: str, values: Iterable[float],
                    quantile: Optional[float] = None, model: Optional[str] = None,
                    origin_date=None, horizon: Optional[int] = 30) -> pd.DataFrame:
    """Barrido de un parametro: occupancy_target, hours_effective_per_driver, absenteeism_rate,
    hours_operation_day, cycle_hours_scale, seats_scale, o 'demand_multiplier'."""
    cfg = as_ops_config(cfg)
    df = select_forecast(forecast_df, model, origin_date)
    rows = []
    for v in values:
        if param == "demand_multiplier":
            _, t = _totals(df, cfg, quantile, v, horizon)
        else:
            _, t = _totals(df, cfg.with_params(**{param: v}), quantile, 1.0, horizon)
        rows.append({"param": param, "value": v, **_summ(t)})
    return pd.DataFrame(rows)


_BASE_VALUE = {
    "demand_multiplier": lambda c: 1.0, "cycle_hours_scale": lambda c: 1.0, "seats_scale": lambda c: 1.0,
    "occupancy_target": lambda c: c.occupancy_target,
    "hours_effective_per_driver": lambda c: c.hours_effective_per_driver,
    "absenteeism_rate": lambda c: c.absenteeism_rate,
    "hours_operation_day": lambda c: c.hours_operation_day,
}


def influence_ranking(forecast_df: pd.DataFrame, cfg, rel_change: float = 0.10,
                      quantile: Optional[float] = None, model: Optional[str] = None,
                      origin_date=None, horizon: Optional[int] = 30) -> pd.DataFrame:
    """Elasticidad local de vehiculo-dias y conductor-dias frente a cada parametro (+-rel_change).

    elasticidad = (%cambio en la salida) / (%cambio en el parametro), diferencia central.
    Es local y contiene ruido de redondeo: interprete el ORDEN, no el decimal.
    """
    cfg = as_ops_config(cfg)
    df = select_forecast(forecast_df, model, origin_date)
    _, t0 = _totals(df, cfg, quantile, 1.0, horizon)
    base = _summ(t0)
    rows = []
    for p, getter in _BASE_VALUE.items():
        x0 = getter(cfg)
        lo, hi = x0 * (1 - rel_change), x0 * (1 + rel_change)
        if p in ("occupancy_target",):
            hi = min(hi, 1.0)
        if p == "absenteeism_rate":
            lo, hi = max(lo, 0.0), min(hi, 0.99)
        outs = []
        for x in (lo, hi):
            if p == "demand_multiplier":
                _, t = _totals(df, cfg, quantile, x, horizon)
            else:
                _, t = _totals(df, cfg.with_params(**{p: x}), quantile, 1.0, horizon)
            outs.append(_summ(t))
        dx = (hi - lo) / x0 if x0 else np.nan

        def el(k):
            return ((outs[1][k] - outs[0][k]) / base[k]) / dx if dx and base[k] else np.nan
        rows.append(dict(param=p, base_value=x0, low=lo, high=hi,
                         elasticity_vehicle_days=el("vehicle_days"),
                         elasticity_driver_days=el("driver_days")))
    out = pd.DataFrame(rows)
    out["abs_max_elasticity"] = out[["elasticity_vehicle_days", "elasticity_driver_days"]].abs().max(axis=1)
    return out.sort_values("abs_max_elasticity", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------- escalones por redondeo
def rounding_step_curve(cfg, circuit_id: Optional[str] = None, demand_grid=None,
                        quantile: Optional[float] = None) -> pd.DataFrame:
    """Vehiculos/conductores de UN dia en funcion de la demanda (ida=regreso=x).
    Muestra los escalones del ceil: por que -10 % de demanda no es -10 % de flota."""
    cfg = as_ops_config(cfg)
    spec = next((c for c in cfg.circuits if c.circuit_id == circuit_id), cfg.circuits[0]) \
        if cfg.circuits else None
    if spec is None:
        raise ConfigError("Se necesita al menos un circuito en la config para la curva de escalones")
    grid = np.asarray(demand_grid if demand_grid is not None
                      else np.linspace(0, 10 * cfg.seats(spec) * cfg.occupancy_target, 401), dtype=float)
    d0 = pd.Timestamp("2000-01-01")
    rows = []
    for rid in [spec.outbound] + ([spec.ret] if spec.ret else []):
        rows.append(pd.DataFrame({"route_id": rid, "date": d0, "point": grid, "upper_q90": grid,
                                  "x": grid, "_g": np.arange(len(grid))}))
    # un registro por demanda: se calcula con un origen ficticio por punto de la rejilla
    f = pd.concat(rows, ignore_index=True)
    f["origin_date"] = f["_g"]
    plan = plan_operations(f[["origin_date", "route_id", "date", "point", "upper_q90"]], cfg,
                           quantile=quantile, horizon=None, validate=False)
    plan["demand"] = grid[plan["origin_date"].to_numpy().astype(int)]
    return plan[["demand", "departures", "vehicles", "drivers"]].assign(circuit_id=spec.circuit_id)


# ----------------------------------------------------------------- temporada alta
def high_season_extra(plan: pd.DataFrame, windows=None, recurring=None,
                      holiday_dates: Optional[Iterable] = None) -> pd.DataFrame:
    """Vehiculos y conductores adicionales de la temporada alta frente a una semana normal.

    'Semana normal' (sin sesgos): dias fuera de toda ventana de temporada alta y de los festivos
    dados; la linea base es la MEDIANA por dia de semana (compara lunes con lunes).
    Extra del dia = max(0, valor - base_dow). Reporta pico, promedio y total sobre los dias de temporada.
    """
    if plan.duplicated(["circuit_id", "date"]).any():
        raise ValueError("Hay (circuito, fecha) repetidos: use origenes sin solapamiento "
                         "(rolling_origin.non_overlapping_subset) y un solo modelo")
    tot = daily_totals(plan).assign(circuit_id="ALL")
    per = plan[["circuit_id", "date", "vehicles", "drivers"]]
    allp = pd.concat([per, tot[["circuit_id", "date", "vehicles", "drivers"]]], ignore_index=True)
    allp["date"] = pd.to_datetime(allp["date"])
    allp["dow"] = allp["date"].dt.dayofweek
    hs = flag_high_season(allp["date"], windows, recurring)
    hol = pd.to_datetime(list(holiday_dates)) if holiday_dates is not None else pd.DatetimeIndex([])
    normal = ~hs & ~allp["date"].isin(hol).to_numpy()
    allp["high_season"] = hs
    if not normal.any():
        raise ValueError("No hay dias normales en el periodo para construir la linea base")
    base = (allp[normal].groupby(["circuit_id", "dow"])[["vehicles", "drivers"]].median()
            .rename(columns=lambda c: f"base_{c}").reset_index())
    s = allp[hs].merge(base, on=["circuit_id", "dow"], how="left")
    if s.empty:
        raise ValueError("El plan no contiene dias de temporada alta")
    s["extra_vehicles"] = (s["vehicles"] - s["base_vehicles"]).clip(lower=0)
    s["extra_drivers"] = (s["drivers"] - s["base_drivers"]).clip(lower=0)
    out = s.groupby("circuit_id").agg(
        season_days=("date", "nunique"),
        peak_vehicles=("vehicles", "max"), normal_vehicles_median=("base_vehicles", "median"),
        peak_extra_vehicles=("extra_vehicles", "max"), mean_extra_vehicles=("extra_vehicles", "mean"),
        extra_vehicle_days=("extra_vehicles", "sum"),
        peak_drivers=("drivers", "max"), normal_drivers_median=("base_drivers", "median"),
        peak_extra_drivers=("extra_drivers", "max"), mean_extra_drivers=("extra_drivers", "mean"),
        extra_driver_days=("extra_drivers", "sum")).reset_index()
    return out


def fleet_option_analysis(extra_vehicles: int, season_days: int, cfg, days_in_year: int = 365) -> pd.DataFrame:
    """Compara flota propia / arrendada / convenio para cubrir `extra_vehicles` en `season_days`.

    costo = extra * dias_facturados * costo_vehiculo_dia ; dias_facturados = 365 si carry_all_year
    (la flota propia se mantiene todo el anio) y season_days en otro caso. Factible si el
    tope max_vehicles (si existe) cubre el requerimiento. Ordena costos; solo recomienda una
    opción si el escenario está marcado REAL. También reporta el plazo de aprovisionamiento.
    """
    cfg = as_ops_config(cfg)
    cfg.require_fleet_costs()
    rows = []
    for name, o in cfg.fleet_options.items():
        billed = days_in_year if o["carry_all_year"] else season_days
        mx = o.get("max_vehicles")
        rows.append(dict(option=name, extra_vehicles=int(extra_vehicles),
                         billed_days=billed, cost_per_vehicle_day=o["cost_per_vehicle_day"],
                         total_cost_cop=extra_vehicles * billed * o["cost_per_vehicle_day"],
                         max_vehicles=mx, feasible=(mx is None or extra_vehicles <= mx),
                         lead_time_days=o.get("lead_time_days")))
    out = pd.DataFrame(rows)
    feas = out[out["feasible"]]
    out["cost_rank"] = out["total_cost_cop"].rank(method="min").astype(int)
    out["lowest_cost_assumption"] = False
    out["recommended"] = False
    if len(feas):
        out.loc[feas["total_cost_cop"].idxmin(), "lowest_cost_assumption"] = True
        if cfg.scenario_label == "REAL":
            out.loc[feas["total_cost_cop"].idxmin(), "recommended"] = True
    out["scenario"] = cfg.scenario_label
    return out
