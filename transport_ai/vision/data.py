"""Datos del módulo de visión (M2, P3): preprocesamiento a tamaño fijo y Dataset de PyTorch."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

CLASES = ["safe_driving", "turning", "texting_phone", "talking_phone", "other_activities"]


def preparar_imagen(im, lado=224):
    """Rotación EXIF, RGB (descarta el canal alfa) y redimensionado directo a lado x lado.
    Sin relleno: unas bandas negras solo en las fotos verticales serían un atajo para reconocer el origen."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    return im.resize((lado, lado), Image.Resampling.BILINEAR, reducing_gap=3.0)


def preprocesar(manifiesto, raiz_cruda, destino, lado=224, calidad=90):
    """Guarda cada imagen legible en destino/<ruta>.jpg. Devuelve el número de imágenes escritas."""
    df = pd.read_csv(manifiesto)
    escritas = 0
    for ruta in df.loc[df["legible"], "ruta"]:
        salida = (Path(destino) / ruta).with_suffix(".jpg")
        salida.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(Path(raiz_cruda) / ruta) as im:
            im.draft("RGB", (lado * 2, lado * 2))  # decodificación reducida de los JPEG grandes
            preparar_imagen(im, lado).save(salida, "JPEG", quality=calidad)
        escritas += 1
    return escritas


class ImagenesConductor(Dataset):
    """Imágenes preprocesadas de una partición. Devuelve (tensor, índice de clase)."""

    def __init__(self, manifiesto, carpeta, split, transform=None):
        df = pd.read_csv(manifiesto)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.carpeta, self.transform = Path(carpeta), transform
        self.y = torch.tensor([CLASES.index(c) for c in self.df["clase"]])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        with Image.open((self.carpeta / self.df.loc[i, "ruta"]).with_suffix(".jpg")) as im:
            im = im.convert("RGB")
            x = self.transform(im) if self.transform else im
        return x, self.y[i]
