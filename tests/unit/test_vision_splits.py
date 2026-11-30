"""Pruebas de la auditoría y la partición del módulo de visión (M2, P3)."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from PIL import Image

from transport_ai.vision.audit import a_enteros, dhash, formar_grupos, hamming, origen_y_fecha
from transport_ai.vision.splits import particionar


def test_origen_y_fecha():
    assert origen_y_fecha("2019-04-2416-05-13") == ("png_2019", datetime(2019, 4, 24, 16, 5, 13))
    assert origen_y_fecha("IMG_20240930_132316665_HDR_AE") == ("celular_2024", datetime(2024, 9, 30, 13, 23, 16))
    assert origen_y_fecha("img_13318") == ("img_N", None)
    assert origen_y_fecha("IMG_3726") == ("otro", None)


def test_dhash_identica_cercana_y_distinta():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    ruido = np.clip(base.astype(int) + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8)
    otra = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    h = a_enteros([dhash(Image.fromarray(x)) for x in (base, base, ruido, otra)])
    d = hamming(h[0], h)
    assert d[1] == 0 and d[2] <= 5 and d[3] > 15


def _df(dhashes, origenes, fechas, clases):
    return pd.DataFrame({"dhash": dhashes, "origen": origenes, "fecha": fechas, "clase": clases, "legible": True})


def test_grupos_unen_casi_duplicados_sesiones_y_camara_otro():
    t0 = datetime(2024, 9, 30, 13, 0, 0)
    df = _df(["0000000000000000", "0000000000000003", "ffffffffffffffff",      # 0 y 1 a 2 bits; 2 lejos
              "0f0f0f0f0f0f0f0f", "f0f0f0f0f0f0f0f0",                         # sesión: 30 s de diferencia
              "00ff00ff00ff00ff", "ff00ff00ff00ff00"],                        # cámara 'otro'
             ["img_N", "img_N", "img_N", "celular_2024", "celular_2024", "otro", "otro"],
             [None, None, None, t0, t0 + timedelta(seconds=30), None, None],
             ["safe_driving", "turning", "safe_driving", "turning", "turning", "other_activities", "other_activities"])
    g = formar_grupos(df, umbral=5, hueco_s=120)
    assert g[0] == g[1] != g[2]          # casi-duplicados juntos aunque cambie la clase
    assert g[3] == g[4]                  # misma sesión de tiempo
    assert g[5] == g[6]                  # misma cámara
    assert g.nunique() == 4


def test_particion_no_cruza_grupos_y_excluye_ilegibles():
    rng = np.random.default_rng(1)
    n = 700
    df = pd.DataFrame({"clase": rng.choice(list("abcde"), n), "grupo": [f"g{i % 100}" for i in range(n)],
                       "legible": True})
    df.loc[[3, 10], "legible"] = False
    split = particionar(df, {"train": 0.7, "val": 0.15, "test": 0.15}, semilla=42)
    df["split"] = split
    assert set(split[df["legible"]]) == {"train", "val", "test"}
    assert (split[~df["legible"]] == "excluida").all()
    assert (df[df["legible"]].groupby("grupo")["split"].nunique() == 1).all()
