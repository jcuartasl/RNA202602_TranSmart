"""Auditoría del dataset de visión (M2, P3): procedencia, archivos ilegibles, duplicados y grupos.

Orígenes, detectados por el patrón del nombre de archivo:
  img_N         img_12345.jpg, 640x480, sin fecha (91 % del conjunto)
  celular_2024  IMG_20240930_132316665_HDR_AE.jpg, alta resolución, con fecha
  png_2019      2019-04-2416-05-13.png, 683x384 RGBA, con fecha
  otro          IMG_3726.JPG, otra cámara, solo en other_activities
"""
import hashlib
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

EXTENSIONES = {".jpg", ".jpeg", ".png"}
_P_FECHA = re.compile(r"^(\d{4}-\d{2}-\d{2})(\d{2})-(\d{2})-(\d{2})$")
_P_CEL = re.compile(r"^IMG_(\d{8})_(\d{6})")
_P_IMG = re.compile(r"^img_\d+$")
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def origen_y_fecha(stem):
    """Origen de la imagen y fecha de captura (None si el nombre no la trae)."""
    if m := _P_FECHA.match(stem):
        return "png_2019", datetime.strptime(f"{m[1]} {m[2]}:{m[3]}:{m[4]}", "%Y-%m-%d %H:%M:%S")
    if m := _P_CEL.match(stem):
        return "celular_2024", datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S")
    return ("img_N" if _P_IMG.match(stem) else "otro"), None


def dhash(imagen):
    """Hash perceptual por diferencias (64 bits) de una imagen PIL, como texto hexadecimal."""
    g = np.asarray(imagen.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    return f"{int(np.packbits((g[:, 1:] > g[:, :-1]).flatten()).view('>u8')[0]):016x}"


def hamming(h, H):
    """Distancia de Hamming entre un hash y un arreglo de hashes (enteros sin signo de 64 bits)."""
    H = np.asarray(H, dtype=np.uint64)
    return _POP[(H ^ np.uint64(h)).view(np.uint8).reshape(-1, 8)].sum(axis=1)


def a_enteros(hashes_hex):
    return np.array([int(h, 16) for h in hashes_hex], dtype=np.uint64)


def auditar_archivos(raiz, clases):
    """Una fila por archivo: clase, origen, fecha, tamaño, SHA-256, legibilidad, resolución, modo y dHash."""
    filas = []
    for clase in clases:
        for f in sorted((Path(raiz) / clase).iterdir()):
            if f.suffix.lower() not in EXTENSIONES:
                continue
            datos = f.read_bytes()
            origen, fecha = origen_y_fecha(f.stem)
            fila = {"ruta": f"{clase}/{f.name}", "clase": clase, "origen": origen, "fecha": fecha,
                    "bytes": len(datos), "sha256": hashlib.sha256(datos).hexdigest(), "legible": True,
                    "ancho": None, "alto": None, "modo": None, "dhash": None}
            try:
                with Image.open(f) as im:
                    fila.update(ancho=im.width, alto=im.height, modo=im.mode, exif_orientacion=im.getexif().get(0x0112))
                    im.draft("L", (128, 128))  # decodificación reducida: acelera las fotos de 12 MP
                    fila["dhash"] = dhash(ImageOps.exif_transpose(im))  # aplica la rotación EXIF
            except Exception:
                fila["legible"] = False
            filas.append(fila)
    return pd.DataFrame(filas)


def formar_grupos(df, umbral=5, hueco_s=120):
    """Grupos = componentes conexas de tres relaciones entre imágenes legibles:
    casi-duplicado (dHash a <= umbral bits), misma sesión de tiempo (hueco <= hueco_s) y misma cámara ('otro').
    Una imagen y todas las que se le parecen quedan en el mismo grupo, aunque tengan clases distintas."""
    d = df[df["legible"]].reset_index()
    n = len(d)
    H = a_enteros(d["dhash"])
    fil, col = [np.empty(0, dtype=int)], [np.empty(0, dtype=int)]
    for i in range(n - 1):
        j = np.flatnonzero(hamming(H[i], H[i + 1:]) <= umbral)
        fil.append(np.full(len(j), i)); col.append(i + 1 + j)
    con_fecha = d[d["fecha"].notna()].sort_values(["origen", "fecha"])
    for _, g in con_fecha.groupby("origen"):
        pos, t = g.index.to_numpy(), pd.to_datetime(g["fecha"]).to_numpy()
        cerca = np.diff(t) <= np.timedelta64(hueco_s, "s")
        fil.append(pos[:-1][cerca]); col.append(pos[1:][cerca])
    otro = d.index[d["origen"] == "otro"].to_numpy()
    fil.append(otro[:-1]); col.append(otro[1:])
    fil, col = np.concatenate(fil), np.concatenate(col)
    _, etiqueta = connected_components(coo_matrix((np.ones(len(fil)), (fil, col)), shape=(n, n)), directed=False)
    grupos = pd.Series(pd.NA, index=df.index, dtype="object")
    grupos.loc[d["index"].to_numpy()] = [f"g{e:04d}" for e in etiqueta]
    return grupos
