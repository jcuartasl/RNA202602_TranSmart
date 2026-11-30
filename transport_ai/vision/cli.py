"""CLI del módulo de visión (M2, P3).

Uso:
    python -m transport_ai.vision.cli particion --config configs/vision.yaml
"""
import argparse
import json
import time
from pathlib import Path

import yaml

from transport_ai.vision.audit import auditar_archivos, formar_grupos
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
    return rep


def main():
    parser = argparse.ArgumentParser(description="Módulo de visión (M2)")
    parser.add_argument("comando", choices=["particion"])
    parser.add_argument("--config", default="configs/vision.yaml")
    args = parser.parse_args()
    inicio = time.perf_counter()
    rep = particion(cargar_config(args.config))
    print(json.dumps({k: v for k, v in rep.items() if k != "config"}, ensure_ascii=False, indent=2, default=str))
    print(f"[vision.cli] particion lista en {time.perf_counter() - inicio:.0f} s")


if __name__ == "__main__":
    main()
