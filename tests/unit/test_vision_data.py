"""Pruebas del preprocesamiento y el Dataset de visión (M2, P3)."""
import numpy as np
import pandas as pd
from PIL import Image

from transport_ai.vision.data import CLASES, ImagenesConductor, preparar_imagen, preprocesar


def test_preparar_imagen_rgba_y_vertical():
    rgba = Image.fromarray(np.zeros((384, 683, 4), dtype=np.uint8), "RGBA")
    vertical = Image.fromarray(np.zeros((4096, 3072, 3), dtype=np.uint8))
    for im in (rgba, vertical):
        out = preparar_imagen(im, 224)
        assert out.size == (224, 224) and out.mode == "RGB"


def test_rotacion_exif():
    im = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))   # horizontal
    exif = im.getexif(); exif[0x0112] = 6                              # "rotar 90°"
    im.info["exif"] = exif.tobytes()
    im2 = Image.open(_guardar_y_leer(im, exif))
    assert im2.size == (200, 100) and preparar_imagen(im2, 50).size == (50, 50)
    from PIL import ImageOps
    assert ImageOps.exif_transpose(im2).size == (100, 200)            # al aplicar EXIF queda vertical


def _guardar_y_leer(im, exif):
    import io
    b = io.BytesIO(); im.save(b, "JPEG", exif=exif); b.seek(0)
    return b


def test_preprocesar_y_dataset(tmp_path):
    cruda = tmp_path / "cruda"
    (cruda / "turning").mkdir(parents=True)
    Image.fromarray(np.full((480, 640, 3), 120, dtype=np.uint8)).save(cruda / "turning" / "a.png")
    Image.fromarray(np.full((480, 640, 3), 60, dtype=np.uint8)).save(cruda / "turning" / "b.jpg")
    manifiesto = tmp_path / "m.csv"
    pd.DataFrame({"ruta": ["turning/a.png", "turning/b.jpg", "turning/c.jpg"], "clase": "turning",
                  "legible": [True, True, False], "split": ["train", "test", "excluida"]}).to_csv(manifiesto, index=False)
    assert preprocesar(manifiesto, cruda, tmp_path / "p", lado=32) == 2
    ds = ImagenesConductor(manifiesto, tmp_path / "p", "train")
    x, y = ds[0]
    assert len(ds) == 1 and x.size == (32, 32) and int(y) == CLASES.index("turning")
