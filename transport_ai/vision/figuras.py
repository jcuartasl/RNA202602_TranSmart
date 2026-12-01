"""Figuras exploratorias del módulo de visión (M2, P3)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from transport_ai.vision.audit import a_enteros, hamming


def _miniatura(raiz, ruta, lado=224):
    with Image.open(Path(raiz) / ruta) as im:
        im.draft("RGB", (lado * 2, lado * 2))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((lado, lado))
        return np.asarray(im)


def _celda(ax, raiz, fila, titulo):
    ax.imshow(_miniatura(raiz, fila["ruta"]))
    ax.set_title(titulo, fontsize=7)
    ax.axis("off")


def ejemplos_por_clase(df, raiz, ruta, n=6, semilla=0):
    d = df[df["legible"]]
    clases = sorted(d["clase"].unique())
    fig, axes = plt.subplots(len(clases), n, figsize=(2 * n, 2 * len(clases)))
    for i, c in enumerate(clases):
        muestra = d[d["clase"] == c].sample(n, random_state=semilla)
        for j, (_, fila) in enumerate(muestra.iterrows()):
            _celda(axes[i, j], raiz, fila, f"{c}\n{fila['origen']}")
    fig.suptitle("Ejemplos por clase (muestra aleatoria)", fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=120); plt.close(fig)


def ejemplos_por_origen(df, raiz, ruta, semilla=0):
    d = df[df["legible"]]
    origenes, clases = sorted(d["origen"].unique()), sorted(d["clase"].unique())
    fig, axes = plt.subplots(len(origenes), len(clases), figsize=(2.2 * len(clases), 2.2 * len(origenes)))
    for i, o in enumerate(origenes):
        for j, c in enumerate(clases):
            sub = d[(d["origen"] == o) & (d["clase"] == c)]
            if len(sub):
                _celda(axes[i, j], raiz, sub.sample(1, random_state=semilla).iloc[0], f"{o}\n{c} (n={len(sub)})")
            else:
                axes[i, j].set_title(f"{o}\n{c} (n=0)", fontsize=7); axes[i, j].axis("off")
    fig.suptitle("Una imagen por origen y clase", fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=120); plt.close(fig)


def casi_duplicados_entre_clases(df, raiz, ruta, umbral=2, n_pares=8, semilla=0):
    d = df[df["legible"]].reset_index(drop=True)
    H = a_enteros(d["dhash"])
    pares = []
    for i in range(len(d) - 1):
        j = i + 1 + np.flatnonzero(hamming(H[i], H[i + 1:]) <= umbral)
        pares += [(i, int(k)) for k in j if d.loc[k, "clase"] != d.loc[i, "clase"]]
    rng = np.random.default_rng(semilla)
    elegidos = [pares[k] for k in rng.choice(len(pares), min(n_pares, len(pares)), replace=False)]
    fig, axes = plt.subplots(len(elegidos), 2, figsize=(5, 2.3 * len(elegidos)))
    for r, (a, b) in enumerate(elegidos):
        dist = int(hamming(H[a], H[[b]])[0])
        for c, k in enumerate((a, b)):
            _celda(axes[r, c], raiz, d.loc[k], f"{d.loc[k, 'clase']} | {d.loc[k, 'ruta'].split('/')[1]} | d={dist}")
    fig.suptitle(f"Pares casi idénticos (<= {umbral} bits) con clases distintas: {len(pares)} en total", fontsize=10)
    fig.tight_layout(); fig.savefig(ruta, dpi=120); plt.close(fig)
    return len(pares)
