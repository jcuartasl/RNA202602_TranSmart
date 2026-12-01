"""Arquitecturas del módulo de visión (M2, P3)."""
import torch
import torch.nn as nn
from torchvision import models

N_CLASES = 5
PESOS_MOBILENET = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2


def cnn_propia(canales=(32, 64, 128, 128), dropout=0.3, n_clases=N_CLASES):
    """CNN desde cero: por bloque [conv3x3-BN-ReLU] x 2 + max-pooling 2x2; luego pooling global y capa lineal."""
    capas, entrada = [], 3
    for c in canales:
        capas += [nn.Conv2d(entrada, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                  nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                  nn.MaxPool2d(2)]
        entrada = c
    return nn.Sequential(*capas, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                         nn.Linear(entrada, n_clases))


def mobilenet_ajuste(dropout=0.2, n_clases=N_CLASES, pesos=True):
    """MobileNetV3-Large preentrenada en ImageNet con una cabeza nueva de n_clases salidas."""
    m = models.mobilenet_v3_large(weights=PESOS_MOBILENET if pesos else None)
    m.classifier[2] = nn.Dropout(dropout)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_clases)
    return m


def preparar_ajuste(m, descongelar_ultimos):
    """Congela la base salvo sus últimos bloques; la cabeza (classifier) siempre se entrena."""
    for p in m.features.parameters():
        p.requires_grad = False
    if descongelar_ultimos > 0:
        for bloque in m.features[-descongelar_ultimos:]:
            for p in bloque.parameters():
                p.requires_grad = True
    for p in m.classifier.parameters():
        p.requires_grad = True


def fijar_bn_congeladas(m):
    """Las BatchNorm de capas congeladas conservan sus estadísticas de ImageNet (modo evaluación)."""
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d) and not any(p.requires_grad for p in mod.parameters()):
            mod.eval()


class ExtractorCongelado(nn.Module):
    """MobileNetV3-Large sin cabeza, con todos los pesos congelados: imagen -> vector de 960 características."""

    def __init__(self, pesos=True):
        super().__init__()
        m = models.mobilenet_v3_large(weights=PESOS_MOBILENET if pesos else None)
        self.features, self.pool = m.features, m.avgpool
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def train(self, mode=True):  # nunca entra en modo entrenamiento
        return super().train(False)

    def forward(self, x):
        return torch.flatten(self.pool(self.features(x)), 1)


def parametros_entrenables(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
