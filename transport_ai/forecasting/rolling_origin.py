"""Evaluacion con origen rodante (P2, coordinado con P1).

Convenciones
------------
* `origin_date` = ULTIMO dia con informacion observada. Se pronostican origin+1 ... origin+H.
* Particiones: train <= train_end < val <= val_end < test <= test_end.
* El modelo SOLO recibe la historia con fecha <= origin (el arnes la recorta y lo verifica).
* Mismos origenes, mismas fechas y mismo calendario para todos los modelos.

Contrato de `model_fn` (lo implementa P1 o un adaptador):
    model_fn(history: DataFrame[date, route_id, y], ctx: OriginContext)
        -> DataFrame[route_id, date, point, (upper_q90)]   # H filas por ruta
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd
import yaml

EVAL_COLUMNS = ["origin_date", "date", "horizon", "route_id", "model",
                "y_true", "point", "upper_q90"]


@dataclass(frozen=True)
class OriginContext:
    origin_date: pd.Timestamp
    horizon: int
    refit: bool      # True si toca reentrenar/recalibrar en este origen (cada refit_every origenes)
    index: int


@dataclass(frozen=True)
class SplitConfig:
    train_end: str
    val_end: str
    test_end: str
    step_days: int = 7
    horizon: int = 30
    refit_every_origins: int = 4
    seasonal_period: int = 7
    train_start: Optional[str] = None

    def __post_init__(self):
        te, ve, se = (pd.Timestamp(self.train_end), pd.Timestamp(self.val_end),
                      pd.Timestamp(self.test_end))
        if not te < ve < se:
            raise ValueError("Se exige train_end < val_end < test_end")
        if self.step_days < 1 or self.horizon < 1:
            raise ValueError("step_days y horizon deben ser >= 1")

    def val_origins(self) -> pd.DatetimeIndex:
        return make_origins(self.train_end, self.val_end, self.step_days, self.horizon)

    def test_origins(self) -> pd.DatetimeIndex:
        return make_origins(self.val_end, self.test_end, self.step_days, self.horizon)

    @classmethod
    def from_yaml(cls, path) -> "SplitConfig":
        raw = load_eval_config(path)
        s = raw["splits"]
        return cls(train_end=s["train_end"], val_end=s["val_end"], test_end=s["test_end"],
                   step_days=raw.get("step_days", 7), horizon=raw.get("horizon", 30),
                   refit_every_origins=raw.get("refit_every_origins", 4),
                   seasonal_period=raw.get("seasonal_period", 7),
                   train_start=s.get("train_start"))


def load_eval_config(path) -> dict:
    with open(Path(path), "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def make_origins(first_origin, last_target_date, step_days: int = 7,
                 horizon: int = 30) -> pd.DatetimeIndex:
    """Origenes first, first+step, ... con origin + horizon <= last_target_date."""
    o = pd.Timestamp(first_origin)
    last = pd.Timestamp(last_target_date)
    out = []
    while o + pd.Timedelta(days=horizon) <= last:
        out.append(o)
        o = o + pd.Timedelta(days=step_days)
    return pd.DatetimeIndex(out)


def non_overlapping_origins(origins: Iterable, horizon: int = 30) -> pd.DatetimeIndex:
    """Subconjunto voraz de origenes cuyas ventanas de pronostico no se solapan.

    Se usa en la evaluacion de negocio para que cada fecha del test se cuente UNA vez.
    """
    chosen = []
    for o in sorted(pd.DatetimeIndex(origins).unique()):
        if not chosen or (o - chosen[-1]).days >= horizon:
            chosen.append(o)
    return pd.DatetimeIndex(chosen)


def non_overlapping_subset(eval_df: pd.DataFrame, horizon: int = 30) -> pd.DataFrame:
    """Elige ventanas sin solapamiento y agrega una cola parcial si quedan fechas observadas.

    La cola usa otro origen, pero solo conserva fechas objetivo posteriores a la última ya
    cubierta. Así la evaluación de negocio incluye el cierre del período sin contar fechas dos veces.
    """
    origins = pd.DatetimeIndex(sorted(pd.to_datetime(eval_df["origin_date"].unique())))
    keep = non_overlapping_origins(origins, horizon)
    base = eval_df[eval_df["origin_date"].isin(keep)].copy()
    if not {"date", "y_true"}.issubset(eval_df.columns) or eval_df["y_true"].notna().sum() == 0:
        return base
    actual = pd.DatetimeIndex(pd.to_datetime(eval_df.loc[eval_df["y_true"].notna(), "date"]).unique())
    covered = pd.DatetimeIndex(pd.to_datetime(base.loc[base["y_true"].notna(), "date"]).unique())
    missing = actual.difference(covered)
    if len(missing) == 0:
        return base
    last_covered = covered.max() if len(covered) else pd.Timestamp.min
    tail_dates = missing[missing > last_covered]
    if len(tail_dates) == 0:
        return base
    candidates = []
    for origin in origins:
        if origin in keep:
            continue
        g = eval_df[eval_df["origin_date"] == origin]
        valid_dates = pd.DatetimeIndex(pd.to_datetime(g.loc[g["y_true"].notna(), "date"]).unique())
        if len(valid_dates) and valid_dates.min() <= tail_dates.min() and valid_dates.max() >= tail_dates.max():
            candidates.append(origin)
    if not candidates:
        return base
    tail = eval_df[eval_df["origin_date"] == candidates[0]]
    tail = tail[tail["date"].isin(tail_dates)]
    return pd.concat([base, tail], ignore_index=True).sort_values(
        [c for c in ("origin_date", "date", "route_id", "model") if c in base.columns]
    ).reset_index(drop=True)


def _validate_output(out: pd.DataFrame, origin: pd.Timestamp, horizon: int,
                     routes_expected: set) -> pd.DataFrame:
    need = {"route_id", "date", "point"}
    if not need.issubset(out.columns):
        raise ValueError(f"model_fn debe devolver columnas {sorted(need)}; recibio {list(out.columns)}")
    out = out.copy()
    out["date"] = pd.to_datetime(out["date"])
    lo, hi = origin + pd.Timedelta(days=1), origin + pd.Timedelta(days=horizon)
    if out["date"].min() < lo or out["date"].max() > hi:
        raise ValueError(f"Fechas fuera de [{lo.date()}, {hi.date()}]: posible fuga o desfase de origen")
    counts = out.groupby("route_id")["date"].agg(["count", "nunique"])
    if (counts["count"] != horizon).any() or (counts["nunique"] != horizon).any():
        raise ValueError(f"Se exigen exactamente {horizon} fechas unicas por ruta")
    missing = routes_expected - set(out["route_id"])
    if missing:
        raise ValueError(f"model_fn no pronostico las rutas {sorted(missing)}")
    if (out["point"] < 0).any() or out["point"].isna().any():
        raise ValueError("point debe ser no negativo y sin NaN")
    return out


def rolling_origin_forecast(series: pd.DataFrame, model_fn: Callable, origins,
                            horizon: int = 30, model_name: str = "model",
                            refit_every: int = 1, date_col: str = "date",
                            route_col: str = "route_id", y_col: str = "y") -> pd.DataFrame:
    """Ejecuta `model_fn` en cada origen con historia recortada y devuelve el marco de evaluacion.

    `series`: DataFrame largo con date, route_id, y (y = NaN en dias sin registro).
    """
    s = series[[date_col, route_col, y_col]].rename(
        columns={date_col: "date", route_col: "route_id", y_col: "y"}).copy()
    s["date"] = pd.to_datetime(s["date"])
    s = s.sort_values(["route_id", "date"]).reset_index(drop=True)
    truth = s.rename(columns={"y": "y_true"})
    frames = []
    for i, origin in enumerate(pd.DatetimeIndex(origins)):
        hist = s[s["date"] <= origin]
        if hist.empty:
            raise ValueError(f"Sin historia en el origen {origin.date()}")
        assert hist["date"].max() <= origin, "fuga: historia posterior al origen"
        ctx = OriginContext(origin, horizon, refit=(i % max(1, refit_every) == 0), index=i)
        out = _validate_output(model_fn(hist, ctx), origin, horizon, set(hist["route_id"]))
        out["origin_date"] = origin
        out["horizon"] = (out["date"] - origin).dt.days
        if "upper_q90" not in out.columns:
            out["upper_q90"] = np.nan
        frames.append(out[["origin_date", "date", "horizon", "route_id", "point", "upper_q90"]])
    if not frames:
        raise ValueError("No hay origenes validos (revise splits y horizonte)")
    res = pd.concat(frames, ignore_index=True)
    res["model"] = model_name
    res = res.merge(truth, on=["date", "route_id"], how="left")
    return res[EVAL_COLUMNS]


def adapter_from_p1_forecast(forecast: Callable, quantile: float = 0.90) -> Callable:
    """Adapta la firma publica de P1 forecast(route_id, origin_date, horizon, quantile)
    al contrato `model_fn`. IMPORTANTE: P1 debe truncar sus datos en origin_date; el arnes
    no puede impedir que su `forecast` lea el archivo completo (se audita en test_forecast_no_future).
    """
    def model_fn(history: pd.DataFrame, ctx: OriginContext) -> pd.DataFrame:
        parts = []
        for r in sorted(history["route_id"].unique()):
            df = forecast(route_id=r, origin_date=ctx.origin_date, horizon=ctx.horizon,
                          quantile=quantile)
            df = df.rename(columns={"upper_quantile": "upper_q90"})
            parts.append(df[["route_id", "date", "point", "upper_q90"]])
        return pd.concat(parts, ignore_index=True)
    return model_fn


def assert_high_season_in_test(test_origins: pd.DatetimeIndex, horizon: int,
                               is_high_season: Callable[[pd.DatetimeIndex], np.ndarray]) -> int:
    """Exige >=1 dia de temporada alta dentro de las fechas pronosticadas del test."""
    dates = pd.DatetimeIndex(sorted({o + pd.Timedelta(days=h)
                                     for o in test_origins for h in range(1, horizon + 1)}))
    n = int(np.sum(is_high_season(dates)))
    if n == 0:
        raise ValueError("El test no contiene ninguna temporada alta: ajuste los cortes (exigido por el enunciado)")
    return n
