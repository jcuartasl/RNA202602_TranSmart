"""Adaptadores entre los artefactos REALES de P1 y el motor operativo de P2.

Unifica nombres de columnas (la serie real usa `fecha`/`pasajeros`; el motor usa `date`/`y`) y
convierte la salida publica `forecast()` de P1 (`upper_quantile`) al contrato del motor
(`upper_q{pct}`). Nada de aqui simula datos: si falta un archivo falla con un mensaje claro.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SERIES_PATH = ROOT / "data" / "processed" / "forecasting" / "series.parquet"
ROLLING_PATH = ROOT / "experiments" / "m1" / "rolling_forecasts.parquet"

NN_MODELS = ("mlp", "gru")          # redes de P1
BASELINE_MODELS = ("naive", "ridge")  # referencias de P1
_SERIES_RENAME = {"fecha": "date", "pasajeros": "y"}


def _read(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Genere los datos de M1 (ver transport_ai/forecasting/README.md).")
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_series(path: Optional[Path] = None) -> pd.DataFrame:
    """Serie real -> columnas `date, route_id, y` (NaN = dia desconocido, no se rellena)."""
    s = _read(path or SERIES_PATH).rename(columns=_SERIES_RENAME)
    missing = {"date", "route_id", "y"} - set(s.columns)
    if missing:
        raise ValueError(f"La serie no tiene las columnas {sorted(missing)} (ni sus equivalentes fecha/pasajeros)")
    s = s[["date", "route_id", "y"]].copy()
    s["date"] = pd.to_datetime(s["date"])
    s["route_id"] = s["route_id"].astype(str)
    return s


def load_eval_frame(path: Optional[Path] = None, split: Optional[str] = None,
                    step_days: Optional[int] = None) -> pd.DataFrame:
    """Marco largo de origen rodante de P1 (`origin_date, date, horizon, route_id, model, y_true, point, upper_q90`).

    split: 'val' | 'test' | None (todo). step_days: conserva un origen cada N dias (None = todos).
    """
    df = _read(path or ROLLING_PATH)
    for c in ("origin_date", "date"):
        df[c] = pd.to_datetime(df[c])
    df["route_id"] = df["route_id"].astype(str)
    if split is not None:
        if "split" not in df.columns:
            raise ValueError("El marco no trae la columna 'split'; no se puede separar validacion de prueba")
        df = df[df["split"] == split]
    if step_days and step_days > 1:
        o0 = df["origin_date"].min()
        df = df[((df["origin_date"] - o0).dt.days % int(step_days)) == 0]
    if df.empty:
        raise ValueError(f"Marco de evaluacion vacio (split={split}, step_days={step_days})")
    return df.reset_index(drop=True)


def select_best_by_validation(val_df: pd.DataFrame, series: pd.DataFrame, m: int = 7, tau: float = 0.90,
                              candidates: Optional[Iterable[str]] = None,
                              mase_reference_end=None, mase_reference_start=None) -> dict:
    """Mejor red y mejor referencia por MASE agregado en VALIDACION (nunca en test)."""
    from ..forecasting.evaluation import evaluate
    res = evaluate(val_df, series, m=m, tau=tau, mase_reference_end=mase_reference_end,
                   mase_reference_start=mase_reference_start)
    t = res["metrics"].query("route_id=='ALL_MACRO' and scope=='all' and horizon_bucket=='all'").set_index("model")["mase"]
    avail = set(t.index) if candidates is None else set(candidates) & set(t.index)

    def best(fam):
        ok = [x for x in fam if x in avail]
        if not ok:
            raise ValueError(f"Ningun modelo de {fam} presente en el marco de validacion ({sorted(avail)})")
        return min(ok, key=lambda x: t[x])
    return {"nn_model": best(NN_MODELS), "baseline_model": best(BASELINE_MODELS),
            "val_mase": {k: float(v) for k, v in t.items()}}


def forecast_to_ops_frame(fc: pd.DataFrame) -> pd.DataFrame:
    """Salida de `forecast()` (P1) -> marco que consume `plan_operations`.

    Agrega `upper_q{pct}` con el cuantil realmente pedido (p.ej. 0.85 -> `upper_q85`), `scenario='REAL'`
    y mantiene `origin_date`/`model`. No altera `point` ni el cuantil.
    """
    need = {"route_id", "date", "point", "upper_quantile", "quantile"}
    if not need.issubset(fc.columns):
        raise ValueError(f"forecast() sin columnas {sorted(need - set(fc.columns))}: contrato de P1 cambiado")
    q = float(fc["quantile"].iloc[0])
    out = fc.copy()
    out[f"upper_q{int(round(q * 100))}"] = out["upper_quantile"].astype(float)
    out["scenario"] = "REAL"
    return out
