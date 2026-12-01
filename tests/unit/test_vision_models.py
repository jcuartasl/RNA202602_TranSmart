"""Pruebas de arquitecturas y entrenamiento del módulo de visión (M2, P3). Sin descargas: pesos=False."""
import numpy as np
import torch

from transport_ai.vision.models import (ExtractorCongelado, cnn_propia, mobilenet_ajuste, parametros_entrenables,
                                        preparar_ajuste)
from transport_ai.vision.train import a_entrada, entrenar_red, metricas, muestrear_configs


def test_cnn_salida():
    assert cnn_propia((8, 16), 0.1)(torch.zeros(2, 3, 64, 64)).shape == (2, 5)


def test_mobilenet_congelamiento_por_etapas():
    m = mobilenet_ajuste(pesos=False)
    preparar_ajuste(m, 0)
    assert not any(p.requires_grad for p in m.features.parameters())
    assert all(p.requires_grad for p in m.classifier.parameters())
    solo_cabeza = parametros_entrenables(m)
    preparar_ajuste(m, 3)
    assert parametros_entrenables(m) > solo_cabeza
    assert m(torch.zeros(1, 3, 64, 64)).shape == (1, 5)


def test_extractor_congelado_no_entrena():
    e = ExtractorCongelado(pesos=False)
    e.train()
    assert not e.training and not any(p.requires_grad for p in e.parameters())
    assert e(torch.zeros(2, 3, 64, 64)).shape == (2, 960)


def test_a_entrada_tamano_y_aumento():
    x = torch.randint(0, 256, (4, 3, 224, 224), dtype=torch.uint8)
    cpu = torch.device("cpu")
    assert a_entrada(x, 128, cpu).shape == (4, 3, 128, 128)
    aum = a_entrada(x, 128, cpu, True, torch.Generator().manual_seed(0))
    assert aum.shape == (4, 3, 128, 128) and torch.isfinite(aum).all()


def test_metricas():
    m = metricas(np.array([0, 1, 2, 3, 4, 0]), np.eye(5)[[0, 1, 2, 3, 4, 1]])
    assert m["exactitud"] == 5 / 6 and len(m["matriz_confusion"]) == 5 and m["recall_turning"] == 1.0


def test_muestrear_configs_reproducible():
    esp = {"a": [1, 2, 3], "b": [[1, 2], [3]]}
    assert muestrear_configs(esp, 4, 0) == muestrear_configs(esp, 4, 0) and len(muestrear_configs(esp, 10, 0)) == 6


def test_entrenar_red_aprende_en_cpu():
    y = torch.arange(60) % 5
    X = (y * 50).view(-1, 1, 1, 1).expand(60, 3, 32, 32).to(torch.uint8).contiguous()   # un color por clase
    datos = {"train": {"X": X, "y": y}, "val": {"X": X, "y": y}}
    cfg = {"canales": [8, 16], "dropout": 0.0, "lr": 0.01, "weight_decay": 0.0, "lote": 16, "aumento": False,
           "resolucion": 32}
    r = entrenar_red("cnn", cfg, 0, datos, torch.device("cpu"), max_epocas=15, paciencia=15, log=lambda m: None)
    assert r["f1_val"] > 0.9
