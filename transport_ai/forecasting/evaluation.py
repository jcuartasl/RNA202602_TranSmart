"""Metricas de evaluacion M1 (P2): MAE, RMSE, MASE, pinball, cobertura y desgloses.

Esquema del marco de evaluacion (formato largo):
    origin_date, date, horizon, route_id, model, y_true, point, upper_q90

Definiciones (ver docs/m1_math.md)
----------------------------------
MASE (fila)   = |y - yhat| / s,  s = media de |y_t - y_{t-m}| sobre la historia <= origin_date
MASE (grupo)  = media de los MASE de fila del grupo (filas con s indefinida se excluyen y se cuentan)
RMSE (grupo)  = sqrt(media de errores^2) sobre las filas del grupo ("pooled")
Cobertura     = media de 1{y <= upper_q90}
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .losses import pinball_loss, dispersion_index  # noqa: F401  (re-export)
from .rolling_origin import non_overlapping_subset  # noqa: F401  (re-export)

HORIZON_BUCKETS = ((1, 7, "1-7"), (8, 14, "8-14"), (15, 30, "15-30"))
KEY_COLS = ("origin_date", "date", "route_id")


# ----------------------------------------------------------------- utilidades
def horizon_bucket(h) -> np.ndarray:
    h = np.asarray(h)
    out = np.full(h.shape, "otro", dtype=object)
    for lo, hi, lab in HORIZON_BUCKETS:
        out[(h >= lo) & (h <= hi)] = lab
    return out


def flag_high_season(dates, windows: Optional[Sequence[dict]] = None,
                     recurring: Optional[Sequence[dict]] = None) -> np.ndarray:
    """Marca fechas en temporada alta.

    windows:   [{"start": "2025-04-13", "end": "2025-04-21"}, ...]  (inclusive)
    recurring: [{"start_md": "12-15", "end_md": "01-10"}, ...]     (admite cruce de anio)
    """
    d = pd.DatetimeIndex(pd.to_datetime(np.asarray(list(dates))))
    flag = np.zeros(len(d), dtype=bool)
    for w in windows or []:
        flag |= (d >= pd.Timestamp(w["start"])) & (d <= pd.Timestamp(w["end"]))
    md = (d.month * 100 + d.day).to_numpy()
    for r in recurring or []:
        s = int(r["start_md"].replace("-", ""))
        e = int(r["end_md"].replace("-", ""))
        flag |= ((md >= s) | (md <= e)) if s > e else ((md >= s) & (md <= e))
    return flag


# ----------------------------------------------------------------- MASE
def compute_mase_scales(series: pd.DataFrame, origins, m: int = 7,
                        date_col: str = "date", route_col: str = "route_id",
                        y_col: str = "y", min_obs: Optional[int] = None,
                        reference_end=None, reference_start=None) -> pd.DataFrame:
    """Denominador del MASE por (origin_date, route_id).

    Por defecto usa la historia disponible hasta cada origen. Si `reference_end` se define,
    todos los origenes usan la misma historia de referencia (p. ej. el train fijo de P1).
    Dias sin registro (NaN) se omiten.
    s == 0 o menos de `min_obs` diferencias validas  ->  NaN (MASE no definido).
    """
    min_obs = m if min_obs is None else min_obs
    s = series[[date_col, route_col, y_col]].copy()
    s[date_col] = pd.to_datetime(s[date_col])
    if s.duplicated([date_col, route_col]).any():
        raise ValueError("Serie con (fecha, ruta) duplicados: agregue antes de evaluar")
    wide = s.set_index([date_col, route_col])[y_col].unstack(route_col)
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))
    d = (wide - wide.shift(m)).abs()
    if reference_start is not None:
        d = d.loc[pd.Timestamp(reference_start) < d.index]
    csum = d.fillna(0.0).cumsum()
    cnt = d.notna().cumsum()
    scale = (csum / cnt.where(cnt > 0)).where(cnt >= min_obs)
    scale = scale.where(scale > 0)                        # 0 -> NaN (no definido)
    origins = pd.DatetimeIndex(origins)
    missing = origins.difference(scale.index)
    if len(missing):
        raise ValueError(f"Origenes fuera del rango de la serie: {list(missing[:3])}")
    if reference_end is not None:
        cutoff = pd.Timestamp(reference_end)
        if cutoff not in scale.index:
            raise ValueError(f"reference_end fuera del rango de la serie: {cutoff}")
        fixed = scale.loc[cutoff]
        scale = pd.DataFrame([fixed] * len(origins), index=origins)
    out = scale.loc[origins].stack(future_stack=True).rename("mase_scale").reset_index()
    out.columns = ["origin_date", "route_id", "mase_scale"]
    return out


def prepare_eval_frame(eval_df: pd.DataFrame, scales: pd.DataFrame, tau: float = 0.90,
                       high_season_windows=None, high_season_recurring=None) -> pd.DataFrame:
    """Anade columnas de error por fila. Descarta filas sin y_true (dias sin registro)."""
    need = {"origin_date", "date", "horizon", "route_id", "model", "y_true", "point"}
    if not need.issubset(eval_df.columns):
        raise ValueError(f"Faltan columnas: {sorted(need - set(eval_df.columns))}")
    df = eval_df.copy()
    df["origin_date"] = pd.to_datetime(df["origin_date"])
    df["date"] = pd.to_datetime(df["date"])
    n0 = len(df)
    df = df.dropna(subset=["y_true"])
    n_dropped = n0 - len(df)
    df = df.merge(scales, on=["origin_date", "route_id"], how="left")
    err = df["point"] - df["y_true"]
    df["err"] = err
    df["ae"] = err.abs()
    df["se"] = err ** 2
    df["ase"] = df["ae"] / df["mase_scale"]
    if "upper_q90" in df.columns and df["upper_q90"].notna().any():
        df["pin"] = pinball_loss(df["y_true"], df["upper_q90"], tau)
        df["cov"] = (df["y_true"] <= df["upper_q90"]).astype(float).where(df["upper_q90"].notna())
    else:
        df["pin"] = np.nan
        df["cov"] = np.nan
    df["high_season"] = flag_high_season(df["date"], high_season_windows, high_season_recurring)
    df["bucket"] = horizon_bucket(df["horizon"])
    df.attrs["rows_dropped_no_truth"] = n_dropped
    return df


def assert_same_examples(df: pd.DataFrame, keys: Sequence[str] = KEY_COLS) -> int:
    """Todos los modelos deben evaluarse sobre EXACTAMENTE los mismos ejemplos (QA de P2)."""
    sets = {m: set(map(tuple, g[list(keys)].to_numpy().tolist())) for m, g in df.groupby("model")}
    ref_model, ref = next(iter(sets.items()))
    for m, s in sets.items():
        if s != ref:
            raise AssertionError(f"'{m}' y '{ref_model}' no comparten los mismos ejemplos "
                                 f"({len(s ^ ref)} filas difieren)")
    return len(ref)


# ----------------------------------------------------------------- agregacion
def _agg(df: pd.DataFrame, keys: list) -> pd.DataFrame:
    g = df.groupby(keys, sort=True)
    out = g.agg(n=("ae", "size"), mae=("ae", "mean"), mse=("se", "mean"),
                mase=("ase", "mean"), n_mase_undefined=("ase", lambda s: int(s.isna().sum())),
                bias=("err", "mean"), pinball_q90=("pin", "mean"),
                coverage_q90=("cov", "mean")).reset_index()
    out["rmse"] = np.sqrt(out.pop("mse"))
    return out


def _summaries(df: pd.DataFrame) -> pd.DataFrame:
    per_route = _agg(df, ["model", "route_id"])
    per_route["mase_weighting"] = "filas_iguales"
    pooled = _agg(df, ["model"])
    pooled["route_id"] = "ALL_POOLED"
    pooled["mase_weighting"] = "filas_agrupadas"
    macro = (per_route.groupby("model")[["mae", "rmse", "mase", "bias", "pinball_q90", "coverage_q90"]]
             .mean().reset_index())
    macro["route_id"] = "ALL_MACRO"
    macro["n"] = per_route.groupby("model")["n"].sum().values
    macro["n_mase_undefined"] = per_route.groupby("model")["n_mase_undefined"].sum().values
    macro["mase_weighting"] = "rutas_iguales"
    return pd.concat([per_route, pooled, macro], ignore_index=True)


def compute_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla m1_metrics: modelo x ruta (+ALL_POOLED/ALL_MACRO) x alcance x tramo de horizonte."""
    parts = []
    for scope, sub_s in (("all", df), ("high_season", df[df["high_season"]])):
        if sub_s.empty:
            continue
        for bucket in ["all"] + [b[2] for b in HORIZON_BUCKETS]:
            sub = sub_s if bucket == "all" else sub_s[sub_s["bucket"] == bucket]
            if sub.empty:
                continue
            t = _summaries(sub)
            t.insert(2, "scope", scope)
            t.insert(3, "horizon_bucket", bucket)
            parts.append(t)
    cols = ["model", "route_id", "scope", "horizon_bucket", "n", "mae", "rmse", "mase",
            "mase_weighting", "n_mase_undefined", "bias", "pinball_q90", "coverage_q90"]
    return pd.concat(parts, ignore_index=True)[cols]


def horizon_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Error por horizonte 1..30, por modelo (agregado de rutas)."""
    g = df.groupby(["model", "horizon"])
    out = g.agg(n=("ae", "size"), mae=("ae", "mean"), mse=("se", "mean"), mase=("ase", "mean"),
                pinball_q90=("pin", "mean"), coverage_q90=("cov", "mean")).reset_index()
    out["rmse"] = np.sqrt(out.pop("mse"))
    return out


# ----------------------------------------------------------------- cuantiles
def quantile_crossing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Cuenta filas con upper_q90 < point por modelo."""
    d = df.dropna(subset=["upper_q90"])
    return (d.assign(cross=d["upper_q90"] < d["point"]).groupby("model")["cross"]
            .agg(n_crossings="sum", n="size").reset_index())


def fix_quantile_crossing(df: pd.DataFrame):
    """Impone upper_q90 >= point (rearreglo minimo). Devuelve (df, n_filas_corregidas).
    Documente siempre la cantidad corregida en el reporte."""
    out = df.copy()
    mask = out["upper_q90"].notna() & (out["upper_q90"] < out["point"])
    out.loc[mask, "upper_q90"] = out.loc[mask, "point"]
    return out, int(mask.sum())


def coverage_by_group(df: pd.DataFrame, by: Sequence[str] = ("model", "bucket")) -> pd.DataFrame:
    """Cobertura empirica del P90 por grupo (calibracion). 0.90 es referencia, no garantia."""
    return (df.groupby(list(by))["cov"].agg(coverage_q90="mean", n="size").reset_index())


def quantile_calibration_table(eval_df: pd.DataFrame, quantiles=(0.90, 0.95)) -> pd.DataFrame:
    """Pinball y cobertura por cuantil disponible (`upper_q90`, `upper_q95`, etc.)."""
    rows = []
    for tau in quantiles:
        col = f"upper_q{int(round(100 * tau))}"
        if col not in eval_df:
            continue
        d = eval_df.dropna(subset=["y_true", col])
        if d.empty:
            continue
        d = d.assign(pin=pinball_loss(d["y_true"], d[col], tau),
                     covered=(d["y_true"] <= d[col]).astype(float))
        for model, g in d.groupby("model"):
            rows.append({"model": model, "quantile": tau, "n": len(g),
                         "pinball": float(g["pin"].mean()),
                         "coverage": float(g["covered"].mean())})
    return pd.DataFrame(rows, columns=["model", "quantile", "n", "pinball", "coverage"])


# ----------------------------------------------------------------- pipeline
def evaluate(eval_df: pd.DataFrame, series: pd.DataFrame, m: int = 7, tau: float = 0.90,
             high_season_windows=None, high_season_recurring=None, enforce_crossing_fix=True,
             mase_reference_end=None, mase_reference_start=None):
    """Pipeline completo. Devuelve dict con frame preparado, metricas, curva y diagnosticos."""
    eval_df = eval_df.copy()
    crossing = quantile_crossing_report(eval_df)
    n_fixed = 0
    if enforce_crossing_fix and eval_df["upper_q90"].notna().any():
        eval_df, n_fixed = fix_quantile_crossing(eval_df)
    scales = compute_mase_scales(series, eval_df["origin_date"].unique(), m=m,
                                 reference_end=mase_reference_end,
                                 reference_start=mase_reference_start)
    df = prepare_eval_frame(eval_df, scales, tau, high_season_windows, high_season_recurring)
    n_ex = assert_same_examples(df)
    return {
        "frame": df,
        "metrics": compute_metrics_table(df),
        "horizon_curve": horizon_curve(df),
        "coverage": coverage_by_group(df),
        "crossing_report": crossing,
        "n_crossings_fixed": n_fixed,
        "n_examples_per_model": n_ex,
        "rows_dropped_no_truth": df.attrs.get("rows_dropped_no_truth", 0),
    }
