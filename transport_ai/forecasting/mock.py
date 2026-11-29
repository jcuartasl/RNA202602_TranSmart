"""Series y pronosticos SIMULADOS para desarrollar/probar P2 sin esperar a P1.

TODO lo que sale de aqui lleva scenario="demo". Nunca mezclar con resultados reales ni
reportarlo como evaluacion: los modelos son juguetes y los datos son sinteticos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import flag_high_season
from .rolling_origin import OriginContext, rolling_origin_forecast

MOCK_BASE_DEMAND = {"R01_OUT": 300, "R01_RET": 270, "R02_OUT": 120, "R02_RET": 110, "R03_OUT": 60}
MOCK_RECURRING = [{"start_md": "12-15", "end_md": "01-10"}, {"start_md": "06-20", "end_md": "07-15"}]
def _is_peak(d: pd.Timestamp) -> bool:
    md = d.month * 100 + d.day
    return md >= 1215 or md <= 110 or 620 <= md <= 715


_DOW = np.array([0.90, 0.80, 0.85, 0.95, 1.25, 1.00, 1.20])   # lun..dom
_PEAK = 1.6


def generate_mock_series(start="2022-01-01", end="2025-12-31", seed=42,
                         routes=None, dispersion_r=30.0) -> pd.DataFrame:
    """Demanda diaria sintetica: dia de semana, tendencia suave, temporadas altas, ruido NB."""
    rng = np.random.default_rng(seed)
    routes = routes or MOCK_BASE_DEMAND
    dates = pd.date_range(start, end, freq="D")
    peak = np.where(flag_high_season(dates, recurring=MOCK_RECURRING), _PEAK, 1.0)
    trend = 1.0 + 0.04 * (np.arange(len(dates)) / 365.0)
    rows = []
    for r, base in routes.items():
        mu = base * _DOW[dates.dayofweek] * peak * trend
        p = dispersion_r / (dispersion_r + mu)
        y = rng.negative_binomial(dispersion_r, p).astype(float)
        rows.append(pd.DataFrame({"date": dates, "route_id": r, "y": y}))
    return pd.concat(rows, ignore_index=True)


def _route_series(history: pd.DataFrame, origin: pd.Timestamp) -> dict:
    out = {}
    for r, g in history.groupby("route_id"):
        s = g.set_index("date")["y"]
        out[r] = s.reindex(pd.date_range(s.index.min(), origin, freq="D"))
    return out


def _resid_q90(s: pd.Series, lag=7, window=120) -> float:
    res = (s - s.shift(lag)).iloc[-window:].to_numpy(dtype=float)
    return float(max(0.0, np.nanquantile(res, 0.90))) if np.isfinite(res).any() else 0.0


def _make_model(kind: str):
    def model_fn(history: pd.DataFrame, ctx: OriginContext) -> pd.DataFrame:
        o = ctx.origin_date
        rows = []
        for r, s in _route_series(history, o).items():
            q = _resid_q90(s)
            fallback = float(np.nanmean(s.iloc[-28:]))
            for h in range(1, ctx.horizon + 1):
                d = o + pd.Timedelta(days=h)
                k = int(np.ceil(h / 7))
                srcs = [d - pd.Timedelta(days=7 * (k + j)) for j in range(4)]
                vals = np.array([s.get(x, np.nan) for x in srcs], dtype=float)
                if kind == "naive_seasonal":
                    v = vals[0] if np.isfinite(vals[0]) else fallback
                    pt, up = v, v + q
                elif kind == "mock_good":
                    base = np.nanmean(vals) if np.isfinite(vals).any() else fallback
                    f_d = _PEAK if _is_peak(d) else 1.0
                    f_s = np.mean([_PEAK if _is_peak(x) else 1.0 for x in srcs])
                    pt = base * f_d / f_s
                    up = pt + 0.9 * q
                elif kind == "mock_bad":
                    v = vals[0] if np.isfinite(vals[0]) else fallback
                    pt, up = 0.8 * v, 0.8 * v + q
                else:
                    raise ValueError(kind)
                rows.append((r, d, max(pt, 0.0), max(up, pt, 0.0)))
        return pd.DataFrame(rows, columns=["route_id", "date", "point", "upper_q90"])
    return model_fn


MOCK_MODELS = ("naive_seasonal", "mock_good", "mock_bad")


def mock_eval_frame(series: pd.DataFrame, origins, horizon: int = 30,
                    models=MOCK_MODELS, refit_every: int = 4) -> pd.DataFrame:
    """Marco de evaluacion con tres modelos simulados (misma firma que producira P1)."""
    parts = [rolling_origin_forecast(series, _make_model(m), origins, horizon, m, refit_every)
             for m in models]
    out = pd.concat(parts, ignore_index=True)
    out["scenario"] = "demo"
    out["model_version"] = "mock-0"
    return out
