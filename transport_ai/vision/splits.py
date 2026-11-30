"""Partición estratificada por grupos y reporte de fuga (M2, P3)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from transport_ai.vision.audit import a_enteros, hamming


def particionar(df, fracciones, semilla):
    """train/val/test sin que ningún grupo cruce particiones, estratificando por clase. Ilegibles: 'excluida'."""
    d = df[df["legible"]]
    y, g, idx = d["clase"].to_numpy(), d["grupo"].to_numpy(), d.index.to_numpy()
    k_test = round(1 / fracciones["test"])
    resto, test = next(StratifiedGroupKFold(n_splits=k_test, shuffle=True, random_state=semilla)
                       .split(np.zeros(len(d)), y, g))
    k_val = round((1 - len(test) / len(d)) / fracciones["val"])
    tr, va = next(StratifiedGroupKFold(n_splits=k_val, shuffle=True, random_state=semilla)
                  .split(np.zeros(len(resto)), y[resto], g[resto]))
    split = pd.Series("excluida", index=df.index)
    split.loc[idx[resto[tr]]], split.loc[idx[resto[va]]], split.loc[idx[test]] = "train", "val", "test"
    return split


def reporte_fuga(df, umbral):
    """Evidencia de ausencia de fuga: grupos que cruzan particiones y casi-duplicados de val/test en train."""
    d = df[df["legible"]]
    H_train = a_enteros(d.loc[d["split"] == "train", "dhash"])
    rep = {"imagenes": int(len(df)), "legibles": int(len(d)),
           "excluidas_ilegibles": df.loc[~df["legible"], "ruta"].tolist(),
           "duplicados_exactos_sha256": int(df.duplicated("sha256", keep=False).sum()),
           "grupos": int(d["grupo"].nunique()),
           "grupos_que_cruzan_particiones": int((d.groupby("grupo")["split"].nunique() > 1).sum())}
    for s in ("val", "test"):
        dmin = np.array([hamming(h, H_train).min() for h in a_enteros(d.loc[d["split"] == s, "dhash"])])
        rep[f"{s}_con_casi_duplicado_en_train"] = {f"<={k}_bits": float(np.mean(dmin <= k)) for k in (2, 4, umbral)}
        rep[f"{s}_distancia_mediana_a_train"] = float(np.median(dmin))
    rep["clases_por_particion"] = d.groupby(["split", "clase"]).size().unstack(fill_value=0).to_dict(orient="index")
    rep["origenes_por_particion"] = d.groupby(["split", "origen"]).size().unstack(fill_value=0).to_dict(orient="index")
    return rep
