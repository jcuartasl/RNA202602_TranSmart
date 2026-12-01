"""CLI de P2:  python -m transport_ai.operations.cli --mode demo|full [--config ruta.yaml]

Ambos modos usan por defecto los datos REALES de P1 (series.parquet y rolling_forecasts.parquet), sin reentrenar:
demo : prueba rapida (< 2 min). Acepta parametros ILUSTRATIVOS (la salida queda marcada) y escribe en reports/demo/.
full : exige parametros verificados en configs/operations.yaml (o --allow-illustrative, que marca la salida)
       y escribe en reports/. Mejor red / mejor referencia se eligen con VALIDACION si no se indican.
--mock : SOLO para pruebas sin artefactos: serie y pronosticos simulados (nunca reportar sus resultados).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..forecasting import figures_m1 as F
from ..forecasting.evaluation import evaluate, flag_high_season, quantile_calibration_table
from ..forecasting.rolling_origin import (SplitConfig, assert_high_season_in_test, load_eval_config,
                                          non_overlapping_subset)
from . import costs as C
from . import scenarios as S
from .calculator import plan_operations
from .config import ConfigError, load_ops_config
from .real_data import ROLLING_PATH, SERIES_PATH, load_eval_frame, load_series, select_best_by_validation

ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="M1 P2: evaluacion temporal, cuantiles y planeacion operativa")
    p.add_argument("--mode", choices=["demo", "full"], default="demo")
    p.add_argument("--config", default=str(ROOT / "configs" / "operations.yaml"))
    p.add_argument("--eval-config", default=str(ROOT / "configs" / "evaluation.yaml"))
    p.add_argument("--series-path", default=str(SERIES_PATH),
                   help="serie real (fecha/pasajeros o date/y) para el denominador del MASE")
    p.add_argument("--forecast-path", default=str(ROLLING_PATH),
                   help="marco de evaluacion largo de origen rodante de P1 (columna split val/test)")
    p.add_argument("--mock", action="store_true", help="SOLO pruebas: datos simulados en vez de los reales")
    p.add_argument("--out-dir", help="por defecto reports/m1_ops/demo o reports/m1_ops/full; separado de las salidas P1")
    p.add_argument("--quantile", type=float, default=0.90, help="cuantil de dimensionamiento (0 = puntual)")
    p.add_argument("--occupancy", type=float, help="sobrescribe occupancy_target")
    p.add_argument("--demand-multiplier", type=float, default=1.0)
    p.add_argument("--nn-model", help="mejor red (elegida con VALIDACION)")
    p.add_argument("--baseline-model", help="mejor referencia (elegida con VALIDACION)")
    p.add_argument("--allow-illustrative", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-figures", action="store_true")
    return p


def run(args) -> dict:
    t0 = time.time()
    demo = args.mode == "demo"
    out = Path(args.out_dir) if args.out_dir else ROOT / "reports" / "m1_ops" / ("demo" if demo else "full")
    tabs, figs = out / "tables", out / "figures"
    tabs.mkdir(parents=True, exist_ok=True)

    mock = bool(getattr(args, "mock", False))
    cfg = load_ops_config(args.config, allow_illustrative=demo or args.allow_illustrative or mock)
    if args.occupancy is not None:
        cfg = cfg.with_params(occupancy_target=args.occupancy)
    ev = load_eval_config(args.eval_config)
    split = SplitConfig.from_yaml(args.eval_config)
    tau = float(ev.get("tau", 0.90))
    hs_w, hs_r = ev.get("high_season_windows") or [], ev.get("high_season_recurring") or []
    H = split.horizon

    # ---------------------------------------------------------------- datos
    if mock:
        from ..forecasting.mock import generate_mock_series, mock_eval_frame   # solo pruebas
        series = generate_mock_series(seed=args.seed)
        eval_df = mock_eval_frame(series, split.test_origins(), H)
        nn_model, base_model = args.nn_model or "mock_good", args.baseline_model or "naive_seasonal"
        source = "Datos y pronosticos SIMULADOS (transport_ai.forecasting.mock)"
        data_scope = "MOCK"
    else:
        series = load_series(Path(args.series_path))
        step = int(ev.get("step_days", 1))
        eval_df = load_eval_frame(Path(args.forecast_path), split="test", step_days=step)
        nn_model, base_model = args.nn_model, args.baseline_model
        if not (nn_model and base_model):             # eleccion SOLO con validacion
            val_df = load_eval_frame(Path(args.forecast_path), split="val", step_days=step)
            best = select_best_by_validation(val_df, series, m=split.seasonal_period, tau=tau,
                                             mase_reference_end=split.train_end,
                                             mase_reference_start=split.train_start)
            nn_model = nn_model or best["nn_model"]
            base_model = base_model or best["baseline_model"]
        source = "Superintendencia de Transporte (datos.gov.co); pronosticos de P1"
        data_scope = ev.get("data_scope", "REAL")
    assert_high_season_in_test(pd.DatetimeIndex(sorted(pd.to_datetime(eval_df["origin_date"].unique()))),
                               H, lambda d: flag_high_season(d, hs_w, hs_r))

    # ---------------------------------------------------------------- 1-2. evaluacion y metricas
    res = evaluate(eval_df, series, m=split.seasonal_period, tau=tau,
                   high_season_windows=hs_w, high_season_recurring=hs_r,
                   mase_reference_end=split.train_end,
                   mase_reference_start=split.train_start)
    res["metrics"].to_csv(tabs / "m1_metrics.csv", index=False)
    res["horizon_curve"].to_csv(tabs / "m1_horizon_curve.csv", index=False)
    res["coverage"].to_csv(tabs / "m1_coverage.csv", index=False)
    quantile_calibration_table(eval_df).to_csv(tabs / "m1_quantile_calibration.csv", index=False)
    clean = eval_df.copy()
    clean = clean[clean["model"].isin(res["frame"]["model"].unique())]

    # ---------------------------------------------------------------- 4-6. operacion y negocio
    decisions = {"point": None, "q90": 0.90}
    if "upper_q95" in clean.columns and clean["upper_q95"].notna().any():
        decisions["q95"] = 0.95
    summary, _ = C.value_of_forecast(clean, cfg, {"red": nn_model, "referencia": base_model},
                                     decisions=decisions, horizon=H)
    summary.to_csv(tabs / "m1_business.csv", index=False)
    be_parts = []
    for decision in ("q90", "q95"):
        if decision in decisions:
            part = C.breakeven_ratio(summary, b=decision)
            if not part.empty:
                part["comparison"] = decision
                be_parts.append(part)
    be = pd.concat(be_parts, ignore_index=True) if be_parts else pd.DataFrame()
    be.to_csv(tabs / "m1_breakeven.csv", index=False)
    sweep_cost = C.ratio_sweep(summary)
    sweep_cost.to_csv(tabs / "m1_ratio_sweep.csv", index=False)
    tau_by_circuit = C.newsvendor_tau_by_circuit(cfg, route_ids=eval_df["route_id"].unique())
    tau_by_circuit.to_csv(tabs / "m1_newsvendor_tau_by_circuit.csv", index=False)
    tau_star = {r.circuit_id: float(r.tau_star) for r in tau_by_circuit.itertuples()}

    last_origin = pd.to_datetime(clean["origin_date"]).max()
    one = S.select_forecast(clean, model=nn_model, origin_date=last_origin)
    q = None if args.quantile in (0, None) else args.quantile
    if q is not None and f"upper_q{int(round(100 * q))}" not in clean.columns:
        raise SystemExit(f"[Cuantil] el marco de evaluacion solo trae P90 (upper_q90); para q={q} use "
                         "transport_ai.operations.service.plan_route (llama a forecast() de P1 con ese cuantil).")
    plan = plan_operations(one, cfg, quantile=q, demand_multiplier=args.demand_multiplier, horizon=H)
    plan.to_csv(tabs / "m1_plan.csv", index=False)
    plan_point = plan_operations(one, cfg, quantile=None, demand_multiplier=args.demand_multiplier, horizon=H)

    dsc = S.demand_scenarios(one, cfg, quantile=q, horizon=H)
    dsc.to_csv(tabs / "m1_demand_scenarios.csv", index=False)
    rank = S.influence_ranking(one, cfg, quantile=q, horizon=H)
    rank.to_csv(tabs / "m1_influence.csv", index=False)
    top = rank.loc[rank["param"] != "demand_multiplier", "param"].iloc[0]
    grids = {"occupancy_target": [0.65, 0.75, 0.85, 0.95], "hours_effective_per_driver": [6, 7, 8, 9, 10],
             "absenteeism_rate": [0, 0.05, 0.10, 0.15], "cycle_hours_scale": [0.8, 0.9, 1.0, 1.1, 1.2],
             "seats_scale": [0.8, 0.9, 1.0, 1.1, 1.2], "hours_operation_day": [8, 10, 12, 14, 16]}
    psw = S.parameter_sweep(one, cfg, top, grids[top], quantile=q, horizon=H)
    psw.to_csv(tabs / "m1_param_sweep.csv", index=False)
    control_quantiles = (None, 0.90, 0.95) if "upper_q95" in clean.columns and clean["upper_q95"].notna().any() else (None, 0.90)
    ctrl = pd.DataFrame([{"quantile": qq, "occupancy_target": oo,
                          **S._summ(S._totals(one, cfg.with_params(occupancy_target=oo), qq, 1.0, H)[1])}
                         for qq in control_quantiles for oo in (0.75, 0.85, 0.95)])
    ctrl.to_csv(tabs / "m1_plan_controls.csv", index=False)   # lo que recalcula la app sin reentrenar

    stitched = non_overlapping_subset(clean[clean["model"] == nn_model], H).dropna(subset=["y_true"])
    plan_test = plan_operations(stitched, cfg, quantile=q, horizon=None, validate=False)
    hse = S.high_season_extra(plan_test, hs_w, hs_r)
    hse.to_csv(tabs / "m1_high_season.csv", index=False)
    allrow = hse[hse["circuit_id"] == "ALL"].iloc[0]
    fleet = S.fleet_option_analysis(int(allrow["peak_extra_vehicles"]), int(allrow["season_days"]), cfg)
    fleet.to_csv(tabs / "m1_fleet_options.csv", index=False)

    # ---------------------------------------------------------------- 7. figuras
    if not args.no_figures:
        src = source
        F.fig_forecast_vs_actual(clean, figs / "m1_forecast_vs_actual.png", nn_model, windows=hs_w,
                                 recurring=hs_r, source=src, demo=mock, horizon=H)
        F.fig_error_by_horizon(res["horizon_curve"], figs / "m1_error_by_horizon.png", src, mock)
        F.fig_fleet_drivers_daily({"puntual": plan_point, f"P{int(100 * q)}" if q else "puntual (dim.)": plan},
                                  figs / "m1_fleet_drivers_daily.png", src, mock)
        F.fig_sensitivity(dsc, psw, rank, figs / "m1_sensitivity.png", source=src, demo=mock)
        F.fig_rounding_steps(S.rounding_step_curve(cfg), figs / "m1_rounding_steps.png", src, mock)
        F.fig_cost_breakeven(sweep_cost, figs / "m1_cost_breakeven.png", src, mock)

    cov_dates = stitched["date"].nunique()
    all_dates = pd.to_datetime(clean["date"]).nunique()
    manifest = {
        "mode": args.mode, "data_scope": data_scope,
        "ops_config_version": cfg.config_version, "ops_scenario_label": cfg.scenario_label,
        "illustrative_fields": list(cfg.illustrative_fields), "seed": args.seed,
        "nn_model": nn_model, "baseline_model": base_model, "tau": tau, "horizon": H,
        "available_quantiles": [q for q in (0.90, 0.95)
                                 if f"upper_q{int(round(100*q))}" in eval_df.columns
                                 and eval_df[f"upper_q{int(round(100*q))}"].notna().any()],
        "mase_definition": {"reference_start": split.train_start, "reference_end": split.train_end,
                            "primary_aggregation": "ALL_MACRO_equal_weight_per_route"},
        "n_origins": int(eval_df["origin_date"].nunique()), "n_examples_per_model": res["n_examples_per_model"],
        "rows_dropped_no_truth": res["rows_dropped_no_truth"], "n_quantile_crossings_fixed": res["n_crossings_fixed"],
        "newsvendor_tau_star": tau_star, "most_influential_param_excl_demand": top,
        "business_eval_dates_covered": int(cov_dates),
        "business_eval_unique_dates_in_frame": int(all_dates),
        "elapsed_seconds": round(time.time() - t0, 1)}
    (tabs / "m1_run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return {"manifest": manifest, "metrics": res["metrics"], "business": summary, "breakeven": be,
            "high_season": hse, "fleet": fleet, "influence": rank, "out": out}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        r = run(args)
    except ConfigError as e:
        raise SystemExit(f"[ConfigError] {e}")
    m = r["manifest"]
    print(f"[M1-P2] modo={m['mode']}  datos={m['data_scope']}  config={m['ops_scenario_label']}  "
          f"tiempo={m['elapsed_seconds']} s  salida={r['out']}")
    macro = r["metrics"].query("route_id=='ALL_MACRO' and scope=='all' and horizon_bucket=='all'")
    print(macro[["model", "mae", "rmse", "mase", "pinball_q90", "coverage_q90"]].round(3).to_string(index=False))
    print(r["business"][["role", "model", "decision", "unserved_passengers", "surplus_vehicle_days",
                         "total_cost_cop"]].round(0).to_string(index=False))
    if m["ops_scenario_label"] != "REAL":
        print(f"AVISO: escenario operativo {m['ops_scenario_label']}; costos/capacidades no verificados.")


if __name__ == "__main__":
    main()
