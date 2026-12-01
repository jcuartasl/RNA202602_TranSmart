"""Pruebas de la inferencia de visión con el modelo guardado (M2, P3)."""
import io

import numpy as np
import pytest
from PIL import Image

from transport_ai.vision.data import CLASES
from transport_ai.vision.infer import classify_driver


def _bytes(fmt):
    b = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (300, 400, 3), dtype=np.uint8)).save(b, fmt)
    return b.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_contrato_classify_driver(fmt):
    r = classify_driver(_bytes(fmt), alert_threshold=0.5)
    assert r["class_name"] in CLASES and set(r["class_probabilities"]) == set(CLASES)
    assert abs(sum(r["class_probabilities"].values()) - 1) < 1e-4
    assert 0 <= r["alert_probability"] <= 1 and r["alert_bool"] == (r["alert_probability"] >= 0.5)
    assert r["gradcam_image"].size == (224, 224)


def test_umbral_cero_siempre_alerta_y_umbral_invalido():
    assert classify_driver(_bytes("JPEG"), alert_threshold=0.0)["alert_bool"]
    with pytest.raises(ValueError):
        classify_driver(_bytes("JPEG"), alert_threshold=1.5)


def test_bytes_invalidos():
    with pytest.raises(ValueError):
        classify_driver(b"no es una imagen")
