"""CLI del módulo de visión (M2, P3).

Uso (desde la raíz del repositorio):
    python -m transport_ai.vision.cli particion              # auditoría y particiones sin fuga
    python -m transport_ai.vision.cli preprocesar            # imágenes a 224x224 en data/processed/vision
    python -m transport_ai.vision.cli referencia             # extractor congelado + regresión logística
    python -m transport_ai.vision.cli buscar --familia cnn   # búsqueda de hiperparámetros (cnn | ajuste)
    python -m transport_ai.vision.cli semillas --familia cnn # 30 semillas de la configuración elegida
    python -m transport_ai.vision.cli demo                   # corrida breve real (< 2 minutos)
    python -m transport_ai.vision.cli reporte                # tablas y figuras desde resultados guardados
    python -m transport_ai.vision.cli alertas                # umbral de alerta elegido en validación
    python -m transport_ai.vision.cli fuga                   # partición aleatoria vs por grupos
Todos aceptan --config ruta.yaml para cambiar parámetros sin tocar el código.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from transport_ai.vision.audit import auditar_archivos, formar_grupos
from transport_ai.vision.data import preprocesar
from transport_ai.vision.splits import particionar, reporte_fuga

RAIZ_REPO = Path(__file__).resolve().parents[2]


def cargar_config(ruta):
    ruta = Path(ruta)
    with open(ruta if ruta.is_absolute() else RAIZ_REPO / ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def particion(cfg):
    a, p = cfg["auditoria"], cfg["particion"]
    df = auditar_archivos(RAIZ_REPO / cfg["datos"]["raiz_cruda"], cfg["datos"]["clases"])
    df["grupo"] = formar_grupos(df, a["umbral_hamming"], a["hueco_sesion_s"])
    df["split"] = particionar(df, p["fracciones"], p["semilla"])
    rep = reporte_fuga(df, a["umbral_hamming"])
    rep.update(config=cfg)
    df.to_csv(RAIZ_REPO / cfg["salidas"]["manifiesto"], index=False)
    with open(RAIZ_REPO / cfg["salidas"]["reporte"], "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    return {k: v for k, v in rep.items() if k != "config"}


def main():
    parser = argparse.ArgumentParser(description="Módulo de visión (M2)")
    parser.add_argument("comando", choices=["particion", "preprocesar", "referencia", "buscar", "semillas", "demo", "reporte", "alertas", "fuga"])
    parser.add_argument("--familia", choices=["cnn", "ajuste"])
    parser.add_argument("--config", default="configs/vision.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inicio = time.perf_counter()
    if args.comando == "particion":
        salida = particion(cfg)
    elif args.comando == "preprocesar":
        salida = {"imagenes": preprocesar(RAIZ_REPO / cfg["salidas"]["manifiesto"], RAIZ_REPO / cfg["datos"]["raiz_cruda"],
                                          RAIZ_REPO / cfg["procesadas"]["carpeta"], cfg["procesadas"]["lado"])}
    else:
        from transport_ai.vision import train
        if args.comando in ("buscar", "semillas") and not args.familia:
            parser.error("--familia es obligatoria para buscar y semillas")
        if args.comando == "referencia":
            salida = train.ejecutar_referencia(cfg, dev)
        elif args.comando == "buscar":
            salida = train.ejecutar_busqueda(args.familia, cfg, dev).drop(columns="config").to_dict(orient="records")
        elif args.comando == "semillas":
            t = train.ejecutar_semillas(args.familia, cfg, dev)
            salida = t[[c for c in t.columns if c.startswith("test_") and ("f1_macro" in c or "exactitud" in c)]]
            salida = salida.describe().loc[["mean", "std", "min", "max"]].to_dict()
        elif args.comando == "fuga":
            salida = train.experimento_fuga(cfg, dev).to_dict(orient="records")
        elif args.comando == "alertas":
            from transport_ai.vision.reporte import politica_alertas
            salida = politica_alertas(cfg)
        elif args.comando == "reporte":
            from transport_ai.vision.reporte import generar
            comp, _, origen = generar(cfg)
            salida = {"comparacion": comp.round(4).to_dict(orient="records"),
                      "por_origen": origen.round(4).to_dict(orient="records")}
        else:
            salida = train.ejecutar_demo(cfg, dev)
    print(json.dumps(salida, ensure_ascii=False, indent=2, default=str))
    print(f"[vision.cli] {args.comando} listo en {time.perf_counter() - inicio:.0f} s ({dev})")


if __name__ == "__main__":
    main()
