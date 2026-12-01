"""Inferencia del módulo de visión para la app (M2, P3).

Contrato: classify_driver(image_bytes, alert_threshold) -> dict con class_name, class_probabilities,
alert_probability, alert_bool y gradcam_image (PIL). No reentrena: carga el modelo guardado en artifacts/vision.
"""
import functools
import io
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from transport_ai.vision.data import CLASES, preparar_imagen
from transport_ai.vision.train import a_entrada, construir

RAIZ = Path(__file__).resolve().parents[2]


def cargar_modelo(ruta, dev="cpu"):
    ck = torch.load(ruta, map_location=dev, weights_only=False)
    modelo = construir(ck["familia"], ck["config"], pesos=False)
    modelo.load_state_dict(ck["state_dict"])
    return modelo.to(dev).eval(), ck


@functools.lru_cache(maxsize=4)
def _modelo_en_cache(ruta):
    return cargar_modelo(ruta)


def capa_gradcam(modelo, familia):
    """Última capa convolucional: el bloque final de MobileNetV3 o la última ReLU de la CNN propia."""
    return modelo.features[-1] if familia == "ajuste" else modelo[-6]


def imagen_a_tensor(img):
    return torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1).unsqueeze(0).contiguous()


def gradcam(modelo, familia, x, clase=None):
    """Grad-CAM (Selvaraju et al., 2017): pesos = promedio espacial del gradiente de la clase sobre cada mapa."""
    capa, guarda = capa_gradcam(modelo, familia), {}

    def hook(_, __, salida):
        guarda["A"] = salida
        salida.register_hook(lambda g: guarda.__setitem__("G", g))

    h = capa.register_forward_hook(hook)
    try:
        modelo.eval()
        modelo.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = modelo(x)
            c = int(logits.argmax(1)) if clase is None else int(clase)
            logits[0, c].backward()
    finally:
        h.remove()
    A, G = guarda["A"].detach(), guarda["G"].detach()
    cam = F.relu((G.mean(dim=(2, 3), keepdim=True) * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
    return cam, torch.softmax(logits.detach(), 1)[0].cpu().numpy()


def superponer(img, cam, alfa=0.45):
    """Mapa de calor sobre la imagen (img PIL RGB)."""
    base = np.asarray(img.convert("RGB").resize((cam.shape[1], cam.shape[0]))).astype(float) / 255
    calor = matplotlib.colormaps["jet"](cam)[..., :3]
    return Image.fromarray((np.clip((1 - alfa) * base + alfa * calor, 0, 1) * 255).astype(np.uint8))


def classify_driver(image_bytes, alert_threshold=None, config="configs/vision.yaml"):
    with open(RAIZ / config, encoding="utf-8") as f:
        pol = yaml.safe_load(f)["alertas"]
    umbral = pol["umbral"] if alert_threshold is None else float(alert_threshold)
    if not 0.0 <= umbral <= 1.0:
        raise ValueError("alert_threshold debe estar entre 0 y 1")
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            im.draft("RGB", (448, 448))
            img = preparar_imagen(im, 224)
    except Exception as e:
        raise ValueError("no se pudo leer la imagen (se esperan bytes JPG o PNG)") from e
    modelo, ck = _modelo_en_cache(str(RAIZ / pol["modelo"]))
    x = a_entrada(imagen_a_tensor(img), ck["resolucion"], torch.device("cpu"))
    cam, prob = gradcam(modelo, ck["familia"], x)
    probs = {c: float(p) for c, p in zip(CLASES, prob)}
    p_alerta = float(sum(probs[c] for c in pol["clases_alerta"]))
    return {"class_name": CLASES[int(prob.argmax())], "class_probabilities": probs,
            "alert_probability": p_alerta, "alert_bool": p_alerta >= umbral, "alert_threshold": umbral,
            "alert_classes": list(pol["clases_alerta"]), "gradcam_image": superponer(img, cam),
            "model_version": f"{ck['familia']}-seed{ck['semilla']}"}
