"""EDA M1: hipótesis de calendario formuladas ANTES de medir y contrastadas solo con datos previos a validación.

Por ruta se ajusta log(pasajeros) ~ día de semana + festivo + víspera + Semana Santa + fin de año +
vacaciones de mitad de año + tendencia (MCO, días observados). Efecto % = exp(β) - 1.
Una hipótesis se considera confirmada si el efecto mediano va en la dirección esperada y lo hace en ≥ 2/3 de las rutas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from transport_ai.common.paths import ROOT, TABLES
from transport_ai.forecasting.features import calendario

FIN_EDA = "2022-12-31"  # nada de validación/test en el EDA
HIPOTESIS = [  # (id, enunciado, contraste, dirección esperada)
    ("H1", "Viernes y domingo superan a martes/miércoles (viajes de fin de semana)", "fin_semana", +1),
    ("H2", "Un festivo (casi siempre lunes de retorno) aumenta la demanda frente al mismo día normal", "festivo", +1),
    ("H3", "La víspera de festivo/puente aumenta la demanda (salida del puente)", "vispera", +1),
    ("H4", "La Semana Santa aumenta la demanda", "semana_santa", +1),
    ("H5", "La temporada de fin de año (15 dic-12 ene) aumenta la demanda", "fin_ano", +1),
    ("H6", "Las vacaciones de mitad de año (15 jun-15 jul) aumentan la demanda", "vacaciones_mitad", +1),
    ("H7", "Recuperación pospandemia: 2022 supera a 2021-S1 (confinamientos y paro nacional)", "recuperacion", +1),
    ("H8", "Tendencia: el segundo semestre de 2022 supera al de 2021", "tendencia", +1),
]


def efectos_ruta(g: pd.DataFrame, cal: pd.DataFrame) -> dict:
    g = g.dropna(subset=["pasajeros"])
    g = g[(g["pasajeros"] > 0) & (g["fecha"] >= "2021-07-01")]  # régimen pospandemia para efectos de calendario
    c = cal.loc[g["fecha"]]
    X = np.column_stack([np.ones(len(g))] + [c[f"dow_{i}"] for i in range(1, 7)] +
                        [c[k] for k in ("festivo", "vispera", "semana_santa", "fin_ano", "vacaciones_mitad")] +
                        [(g["fecha"] - g["fecha"].min()).dt.days / 365])
    b, *_ = np.linalg.lstsq(X, np.log(g["pasajeros"].to_numpy()), rcond=None)
    dow = np.r_[0, b[1:7]]  # lunes = referencia
    out = {"fin_semana": np.exp((dow[4] + dow[6]) / 2 - (dow[1] + dow[2]) / 2) - 1}
    out |= {k: np.exp(b[7 + i]) - 1 for i, k in enumerate(("festivo", "vispera", "semana_santa", "fin_ano", "vacaciones_mitad"))}
    resid = g["pasajeros"].to_numpy() - np.exp(X @ b)
    out["dispersion"] = resid.var() / g["pasajeros"].mean()  # var/media >> 1: sobredispersión frente a Poisson
    out |= {f"dow_{i}": np.exp(dow[i]) - 1 for i in range(7)}
    return out


def correr(cfg: dict) -> pd.DataFrame:
    s = pd.read_parquet(ROOT / cfg["data"]["processed_dir"] / "series.parquet")
    s = s[s["fecha"] <= FIN_EDA]
    cal = calendario(pd.date_range(s["fecha"].min(), s["fecha"].max()))
    ef = pd.DataFrame({r: efectos_ruta(g, cal) for r, g in s.groupby("route_id")}).T
    media = lambda a, b: s[s["fecha"].between(a, b)].groupby("route_id")["pasajeros"].mean()
    ef["recuperacion"] = media("2022-01-01", "2022-12-31") / media("2021-01-01", "2021-06-30") - 1
    ef["tendencia"] = media("2022-07-01", "2022-12-31") / media("2021-07-01", "2021-12-31") - 1
    filas = []
    for hid, texto, k, sgn in HIPOTESIS:
        med, frac = ef[k].median(), (np.sign(ef[k]) == sgn).mean()
        filas.append({"id": hid, "hipotesis": texto, "efecto_mediano_pct": round(100 * med, 1),
                      "rutas_en_direccion": f"{int(round(frac * len(ef)))}/{len(ef)}",
                      "resultado": "confirmada" if np.sign(med) == sgn and frac >= 2 / 3 else "no confirmada"})
    filas.append({"id": "H9", "hipotesis": "Sobredispersión: var(residuo)/media >> 1, Poisson es inadecuada",
                  "efecto_mediano_pct": round(ef["dispersion"].median(), 1),
                  "rutas_en_direccion": f"{int((ef['dispersion'] > 1).sum())}/{len(ef)}",
                  "resultado": "confirmada" if (ef["dispersion"] > 1).mean() >= 2 / 3 else "no confirmada"})
    TABLES.mkdir(parents=True, exist_ok=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(TABLES / "m1_hipotesis.csv", index=False)
    ef.round(4).to_csv(TABLES / "m1_efectos_por_ruta.csv", index_label="route_id")
    return tabla
