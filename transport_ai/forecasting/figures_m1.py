"""Figuras M1 de P2. Todas se regeneran desde codigo: titulo, fuente y marca DEMO si aplica.

La numeracion final ("Figura N") la asigna P5 al compilar el blog; aqui cada archivo
se llama reports/figures/m1_<nombre>.png y su pie incluye la fuente.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .evaluation import flag_high_season  # noqa: E402
from .rolling_origin import non_overlapping_subset  # noqa: E402

COLORS = {"naive_seasonal": "#7f7f7f", "mock_good": "#1f77b4", "mock_bad": "#d62728",
          "naive": "#7f7f7f", "ridge": "#2ca02c", "mlp": "#1f77b4", "gru": "#d62728"}


def _finish(fig, path: Path, source: str, demo: bool):
    fig.text(0.01, 0.005, f"Fuente: {source}", fontsize=7, ha="left", va="bottom", color="#444")
    if demo:
        fig.text(0.5, 0.5, "DEMO - DATOS SIMULADOS", fontsize=34, color="red", alpha=0.10,
                 ha="center", va="center", rotation=25)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _shade(ax, dates, windows, recurring):
    d = pd.DatetimeIndex(sorted(set(pd.to_datetime(dates))))
    f = flag_high_season(d, windows, recurring)
    in_run, start = False, None
    for dt, flag in zip(d, f):
        if flag and not in_run:
            in_run, start = True, dt
        if not flag and in_run:
            ax.axvspan(start, dt, color="orange", alpha=0.15, lw=0)
            in_run = False
    if in_run:
        ax.axvspan(start, d[-1], color="orange", alpha=0.15, lw=0)


def fig_forecast_vs_actual(eval_df, out, model, routes: Optional[Sequence[str]] = None, windows=None,
                           recurring=None, source="", demo=False, horizon=30, max_routes=4):
    d = non_overlapping_subset(eval_df[eval_df["model"] == model], horizon).dropna(subset=["y_true"])
    routes = list(routes or sorted(d["route_id"].unique())[:max_routes])
    fig, axes = plt.subplots(len(routes), 1, figsize=(11, 2.6 * len(routes)), sharex=True, squeeze=False)
    for ax, r in zip(axes[:, 0], routes):
        g = d[d["route_id"] == r].sort_values("date")
        ax.plot(g["date"], g["y_true"], color="black", lw=0.9, label="Demanda real")
        ax.plot(g["date"], g["point"], color="#1f77b4", lw=1.0, label="Pronostico puntual")
        if g["upper_q90"].notna().any():
            ax.fill_between(g["date"], g["point"], g["upper_q90"], color="#1f77b4", alpha=0.25,
                            label="Banda hasta P90 (unilateral)")
        _shade(ax, g["date"], windows, recurring)
        ax.set_ylabel("pasajeros/dia")
        ax.set_title(f"Ruta {r}", fontsize=9, loc="left")
    axes[0, 0].legend(fontsize=7, ncol=3, loc="upper left")
    fig.suptitle(f"Pronostico a 30 dias vs demanda real ({model}); sombreado = temporada alta", fontsize=11)
    return _finish(fig, Path(out), source, demo)


def fig_error_by_horizon(curve: pd.DataFrame, out, source="", demo=False):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (col, lab) in zip(axes, [("mae", "MAE (pasajeros)"), ("mase", "MASE"),
                                     ("coverage_q90", "Cobertura P90")]):
        for m, g in curve.groupby("model"):
            ax.plot(g["horizon"], g[col], label=m, color=COLORS.get(m), lw=1.4)
        ax.set_xlabel("Horizonte (dias)")
        ax.set_ylabel(lab)
        if col == "coverage_q90":
            ax.axhline(0.9, color="k", ls="--", lw=0.8)
    axes[0].legend(fontsize=7)
    fig.suptitle("Error segun el horizonte de pronostico (dias 1 a 30), por modelo", fontsize=11)
    return _finish(fig, Path(out), source, demo)


def fig_fleet_drivers_daily(plans: dict, out, source="", demo=False):
    """plans: {etiqueta: plan_operations(...)} para UN origen. Muestra flota y conductores diarios."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharex=True)
    from ..operations.calculator import daily_totals
    for lab, p in plans.items():
        t = daily_totals(p)
        axes[0].step(t["date"], t["vehicles"], where="mid", label=lab)
        axes[1].step(t["date"], t["drivers"], where="mid", label=lab)
    axes[0].set_ylabel("Vehiculos requeridos")
    axes[1].set_ylabel("Conductores requeridos")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=8)
    fig.suptitle("Flota y conductores requeridos por dia durante los 30 dias pronosticados", fontsize=11)
    return _finish(fig, Path(out), source, demo)


def fig_sensitivity(demand_sc: pd.DataFrame, sweep: pd.DataFrame, ranking: pd.DataFrame, out,
                    steps: Optional[pd.DataFrame] = None, source="", demo=False):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    ax.plot(demand_sc["pct_change_demand"], demand_sc["pct_change_vehicle_days"], "o-", label="vehiculo-dias")
    ax.plot(demand_sc["pct_change_demand"], demand_sc["pct_change_driver_days"], "s-", label="conductor-dias")
    ax.plot(demand_sc["pct_change_demand"], demand_sc["pct_change_demand"], "k--", lw=0.8, label="proporcional")
    ax.set_xlabel("Cambio de la demanda (%)")
    ax.set_ylabel("Cambio de la flota (%)")
    ax.legend(fontsize=7)
    ax.set_title("Demanda real -10 % / +10 %", fontsize=9)
    ax = axes[1]
    ax.plot(sweep["value"], sweep["vehicle_days"], "o-", label="vehiculo-dias")
    ax.plot(sweep["value"], sweep["driver_days"], "s-", label="conductor-dias")
    ax.set_xlabel(f"{sweep['param'].iloc[0]}")
    ax.set_ylabel("Total en 30 dias")
    ax.legend(fontsize=7)
    ax.set_title("Barrido del parametro operativo", fontsize=9)
    ax = axes[2]
    r = ranking.iloc[::-1]
    ax.barh(r["param"], r["elasticity_vehicle_days"].abs(), alpha=0.8, label="|elasticidad| vehiculos")
    ax.barh(r["param"], r["elasticity_driver_days"].abs(), alpha=0.5, label="|elasticidad| conductores")
    ax.legend(fontsize=7)
    ax.set_title("Influencia local (+-10 % relativo)", fontsize=9)
    fig.suptitle("Sensibilidad de la flota requerida", fontsize=11)
    return _finish(fig, Path(out), source, demo)


def fig_rounding_steps(curve: pd.DataFrame, out, source="", demo=False):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.step(curve["demand"], curve["vehicles"], where="post", label="vehiculos")
    ax.step(curve["demand"], curve["drivers"], where="post", label="conductores")
    ax.set_xlabel("Demanda diaria por sentido (pasajeros)")
    ax.set_ylabel("Requerimiento (enteros)")
    ax.legend()
    ax.set_title(f"Escalones por redondeo (circuito {curve['circuit_id'].iloc[0]})", fontsize=10)
    return _finish(fig, Path(out), source, demo)


def fig_cost_breakeven(sweep: pd.DataFrame, out, source="", demo=False):
    roles = sweep[["role", "model"]].drop_duplicates().to_records(index=False)
    fig, axes = plt.subplots(1, len(roles), figsize=(5.5 * len(roles), 3.8), squeeze=False)
    for ax, (role, model) in zip(axes[0], roles):
        g = sweep[(sweep["role"] == role) & (sweep["model"] == model)]
        for dec, gg in g.groupby("decision"):
            ax.plot(gg["ratio"], gg["cost_in_excess_units"], label=dec)
        ax.set_xscale("log")
        ax.set_xlabel("Razon C_falta/C_exceso (pasajeros por vehiculo-dia)")
        ax.set_ylabel("Costo (en vehiculo-dias de exceso)")
        ax.set_title(f"{role}: {model}", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Costo total segun el costo relativo de quedarse corto vs sobrar", fontsize=11)
    return _finish(fig, Path(out), source, demo)
