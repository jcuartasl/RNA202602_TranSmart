"""M1 - Pronóstico de demanda (P1). Interfaz pública para P2/P5: forecast() y rutas_disponibles().

Los nombres se resuelven de forma perezosa (PEP 562): importar utilidades del paquete (métricas, figuras,
evaluación de P2) no carga torch; solo `forecast`/`rutas_disponibles` lo cargan al usarse.
"""

__all__ = ["forecast", "rutas_disponibles"]


def __getattr__(name):
    if name in __all__:
        from transport_ai.forecasting import infer
        return getattr(infer, name)
    raise AttributeError(f"module 'transport_ai.forecasting' has no attribute {name!r}")
