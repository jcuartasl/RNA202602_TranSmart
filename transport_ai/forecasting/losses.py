"""Perdidas para demanda de conteo y pronostico cuantilico (NumPy puro).

Derivaciones en docs/m1_math.md.
"""
from __future__ import annotations

from math import lgamma

import numpy as np
import pandas as pd

_lgamma = np.vectorize(lgamma, otypes=[float])


def pinball_loss(y, q, tau: float) -> np.ndarray:
    """rho_tau(y - q) = tau*max(y-q,0) + (1-tau)*max(q-y,0), elemento a elemento."""
    if not 0.0 < tau < 1.0:
        raise ValueError("tau debe estar en (0, 1)")
    y = np.asarray(y, dtype=float)
    q = np.asarray(q, dtype=float)
    return tau * np.maximum(y - q, 0.0) + (1.0 - tau) * np.maximum(q - y, 0.0)


def poisson_nll(y, lam, include_const: bool = True) -> np.ndarray:
    """-log Poisson(y | lam) = lam - y*log(lam) + log(y!)."""
    y = np.asarray(y, dtype=float)
    lam = np.asarray(lam, dtype=float)
    if np.any(lam <= 0):
        raise ValueError("lam debe ser > 0")
    out = lam - y * np.log(lam)
    if include_const:
        out = out + _lgamma(y + 1.0)
    return out


def negbin_nll(y, mu, alpha: float) -> np.ndarray:
    """-log NB2(y | mu, alpha), Var = mu + alpha*mu^2 (alpha>0 = sobredispersion).

    Con r = 1/alpha:  log p = lgamma(y+r) - lgamma(r) - lgamma(y+1)
                              + r*log(r/(r+mu)) + y*log(mu/(r+mu))
    """
    if alpha <= 0:
        raise ValueError("alpha debe ser > 0 (alpha -> 0 recupera Poisson)")
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if np.any(mu <= 0):
        raise ValueError("mu debe ser > 0")
    r = 1.0 / alpha
    logp = (_lgamma(y + r) - lgamma(r) - _lgamma(y + 1.0)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
    return -logp


def dispersion_index(series: pd.DataFrame, date_col: str = "date", route_col: str = "route_id",
                     y_col: str = "y", min_obs: int = 4) -> pd.DataFrame:
    """Indice de dispersion Var/Media por ruta y dia de semana, dentro de cada (anio, mes).

    Agrupar por mes limita la contaminacion por tendencia/estacionalidad anual. Poisson
    implica indice ~ 1; valores >> 1 justifican binomial negativa.
    """
    d = series[[date_col, route_col, y_col]].dropna().copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d["dow"] = d[date_col].dt.dayofweek
    d["ym"] = d[date_col].dt.to_period("M")
    g = d.groupby([route_col, "dow", "ym"])[y_col].agg(["mean", "var", "count"]).reset_index()
    g = g[(g["count"] >= min_obs) & (g["mean"] > 0)]
    g["index"] = g["var"] / g["mean"]
    return (g.groupby([route_col, "dow"])["index"].median().rename("dispersion_index")
            .reset_index())
