"""Servicio unico M1: pronostico real (P1) -> plan operativo (P2). Lo usan la CLI y la app web.

    plan_route(route_id, origin_date, quantile=0.90, occupancy_target=None, ...)  -> dict

Firma de la guia (§2.2): `plan_operations(forecast_df, ops_config)` sigue en `calculator.py`; aqui solo se
resuelve el circuito (ida + regreso), se llama a `forecast()` de P1 por cada sentido modelado y se recalcula
el motor operativo. NUNCA entrena: solo carga artefactos y hace aritmetica.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from .calculator import daily_totals, plan_operations
from .config import OpsConfig, load_ops_config
from .real_data import forecast_to_ops_frame

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OPS_CONFIG = ROOT / "configs" / "operations.yaml"


def _default_forecast() -> Callable:
    from ..forecasting.infer import forecast          # import perezoso: carga torch solo si se usa
    return forecast


def _default_routes() -> pd.DataFrame:
    from ..forecasting.infer import rutas_disponibles
    return rutas_disponibles()


def load_config(path=None, allow_illustrative: bool = True) -> OpsConfig:
    """Config operativa. En la app se permite ILUSTRATIVO, pero la etiqueta viaja en `plan['scenario']`."""
    return load_ops_config(path or DEFAULT_OPS_CONFIG, allow_illustrative=allow_illustrative)


def circuit_routes(route_id: str, cfg: OpsConfig, modeled: set) -> list:
    """Rutas (ida y, si esta modelada, regreso) que componen el circuito de `route_id`."""
    spec, _ = cfg.resolve(route_id)
    wanted = [spec.outbound] + ([spec.ret] if spec.ret else [])
    out = [r for r in wanted if r in modeled]
    if route_id not in out:
        raise ValueError(f"Ruta {route_id} no modelada por P1")
    return out


def plan_route(route_id: str, origin_date, quantile: Optional[float] = 0.90, cfg: Optional[OpsConfig] = None,
               occupancy_target: Optional[float] = None, demand_multiplier: float = 1.0, model: Optional[str] = None,
               horizon: int = 30, forecast_fn: Optional[Callable] = None,
               routes: Optional[pd.DataFrame] = None, **cfg_overrides) -> dict:
    """Pronostico + plan de un circuito. `quantile=None` dimensiona con el pronostico puntual.

    Devuelve {'forecast': ida/regreso concatenados (salida de P1), 'plan': tabla de plan_operations,
              'totals': flota/conductores por dia, 'circuit_routes': [...], 'scenario': etiqueta}.
    `cfg_overrides` admite cualquier parametro de OpsConfig.with_params (p. ej. hours_effective_per_driver=8).
    """
    cfg = cfg or load_config()
    if occupancy_target is not None:
        cfg_overrides["occupancy_target"] = occupancy_target
    if cfg_overrides:
        cfg = cfg.with_params(**cfg_overrides)
    forecast_fn = forecast_fn or _default_forecast()
    modeled = set((routes if routes is not None else _default_routes())["route_id"])
    rts = circuit_routes(route_id, cfg, modeled)
    # el cuantil se pide siempre (el forecast lo exige en [0.75, 0.95]); con quantile=None solo se usa `point`
    q_req = 0.90 if quantile is None else float(quantile)
    fcs = [forecast_fn(r, origin_date, horizon=horizon, quantile=q_req, **({"model": model} if model else {}))
           for r in rts]
    fc = pd.concat(fcs, ignore_index=True)
    ops_df = forecast_to_ops_frame(fc)
    plan = plan_operations(ops_df, cfg, quantile=quantile, demand_multiplier=demand_multiplier, horizon=horizon)
    return {"forecast": fc, "plan": plan, "totals": daily_totals(plan), "circuit_routes": rts,
            "scenario": cfg.scenario_label, "config": cfg}
