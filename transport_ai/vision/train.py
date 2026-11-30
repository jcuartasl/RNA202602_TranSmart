"""Entrenamiento y evaluación del módulo de visión (M2, P3): referencia logística, CNN propia y ajuste fino."""
import itertools
import json
import math
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from transport_ai.common.seeds import get_seeds, set_seed
from transport_ai.vision.data import CLASES
from transport_ai.vision.models import (ExtractorCongelado, cnn_propia, fijar_bn_congeladas, mobilenet_ajuste,
                                        parametros_entrenables, preparar_ajuste)

RAIZ = Path(__file__).resolve().parents[2]
MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DESV = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def cargar_split(manifiesto, carpeta, split, fraccion=1.0, semilla=0):
    """Imágenes preprocesadas de una partición en memoria: X uint8 (N, 3, 224, 224), y índices de clase."""
    df = pd.read_csv(manifiesto)
    df = df[df["split"] == split]
    if fraccion < 1:
        df = df.groupby("clase", group_keys=False).sample(frac=fraccion, random_state=semilla)
    df = df.reset_index(drop=True)
    imgs = []
    for ruta in df["ruta"]:
        with Image.open((Path(carpeta) / ruta).with_suffix(".jpg")) as im:
            imgs.append(np.asarray(im.convert("RGB")))
    X = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()
    return {"X": X, "y": torch.tensor([CLASES.index(c) for c in df["clase"]]), "df": df}


def a_entrada(xb, res, dev, aumentar=False, gen=None):
    """uint8 -> tensor normalizado (ImageNet) a res x res. Con aumentar: escala, giro de +-10 grados,
    traslación, brillo y contraste aleatorios por imagen, aplicados en el dispositivo (GPU)."""
    x = xb.to(dev).float().div_(255)
    if x.shape[-1] != res:
        x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False, antialias=True)
    if aumentar:
        n = x.shape[0]
        u = lambda a, b: torch.empty(n, device=dev).uniform_(a, b, generator=gen)
        esc, ang = u(0.85, 1.0), u(-10, 10) * math.pi / 180
        tx, ty = u(-1, 1) * (1 - esc), u(-1, 1) * (1 - esc)
        cos, sin = torch.cos(ang) * esc, torch.sin(ang) * esc
        theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False),
                          mode="bilinear", padding_mode="reflection", align_corners=False)
        media = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - media) * u(0.8, 1.2).view(-1, 1, 1, 1) + media) * u(0.8, 1.2).view(-1, 1, 1, 1)
        x = x.clamp_(0, 1)
    return (x - MEDIA.to(dev)) / DESV.to(dev)


@torch.no_grad()
def predecir(modelo, X, res, dev, lote=128):
    modelo.eval()
    salidas = [torch.softmax(modelo(a_entrada(X[i:i + lote], res, dev)), 1).cpu() for i in range(0, len(X), lote)]
    return torch.cat(salidas).numpy()


def metricas(y, prob):
    """Exactitud, F1 macro, precisión/recall/F1 por clase y matriz de confusión."""
    y, pred = np.asarray(y), np.asarray(prob).argmax(1)
    etiquetas = list(range(len(CLASES)))
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=etiquetas, zero_division=0)
    m = {"exactitud": float(accuracy_score(y, pred)),
         "f1_macro": float(f1_score(y, pred, labels=etiquetas, average="macro", zero_division=0))}
    for i, c in enumerate(CLASES):
        m.update({f"precision_{c}": float(p[i]), f"recall_{c}": float(r[i]), f"f1_{c}": float(f[i])})
    m["matriz_confusion"] = confusion_matrix(y, pred, labels=etiquetas).tolist()
    return m


def construir(familia, cfg, pesos=True):
    if familia == "cnn":
        return cnn_propia(tuple(cfg["canales"]), cfg["dropout"])
    if familia == "ajuste":
        return mobilenet_ajuste(cfg["dropout"], pesos=pesos)
    raise ValueError(f"familia desconocida: {familia}")


def entrenar_red(familia, cfg, semilla, datos, dev, max_epocas, paciencia, evaluar_test=False, pesos=True, log=print):
    """Entrena con parada temprana por F1 macro de validación y devuelve el modelo de la mejor época."""
    set_seed(semilla)
    if dev.type == "cuda":
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    gen = torch.Generator(device=dev)
    gen.manual_seed(semilla)
    modelo, res = construir(familia, cfg, pesos).to(dev), cfg["resolucion"]
    if familia == "ajuste":
        etapas = [(cfg["epocas_cabeza"], cfg["lr_cabeza"], 0, "cabeza"),
                  (max_epocas, cfg["lr"], cfg["descongelar_ultimos"], "ajuste")]
    else:
        etapas = [(max_epocas, cfg["lr"], None, "completa")]
    Xtr, ytr, yva = datos["train"]["X"], datos["train"]["y"], datos["val"]["y"].numpy()
    perdida = nn.CrossEntropyLoss()
    mejor, historia, epoca, t0 = {"f1": -1.0}, [], 0, time.perf_counter()
    for n_epocas, lr, descongelar, nombre in etapas:
        if descongelar is not None:
            preparar_ajuste(modelo, descongelar)
        opt = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=lr,
                                weight_decay=cfg["weight_decay"])
        sin_mejora = 0
        for _ in range(n_epocas):
            epoca += 1
            modelo.train()
            fijar_bn_congeladas(modelo)
            orden = torch.randperm(len(ytr), generator=torch.Generator().manual_seed(semilla * 1000 + epoca))
            suma = 0.0
            for i in range(0, len(orden), cfg["lote"]):
                b = orden[i:i + cfg["lote"]]
                x = a_entrada(Xtr[b], res, dev, cfg.get("aumento", True), gen)
                opt.zero_grad(set_to_none=True)
                l = perdida(modelo(x), ytr[b].to(dev))
                l.backward()
                opt.step()
                suma += float(l) * len(b)
            prob_va = predecir(modelo, datos["val"]["X"], res, dev)
            f1 = f1_score(yva, prob_va.argmax(1), average="macro")
            perd_va = float(-np.mean(np.log(prob_va[np.arange(len(yva)), yva] + 1e-12)))
            historia.append({"epoca": epoca, "etapa": nombre, "perdida_train": suma / len(ytr),
                             "perdida_val": perd_va, "f1_val": f1})
            log(f"  [{familia} s={semilla}] época {epoca} ({nombre}) pérdida train {suma / len(ytr):.4f} "
                f"| pérdida val {perd_va:.4f} | F1 val {f1:.4f}")
            if f1 > mejor["f1"]:
                mejor = {"f1": f1, "epoca": epoca,
                         "estado": {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}}
                sin_mejora = 0
            else:
                sin_mejora += 1
                if sin_mejora >= paciencia:
                    break
    modelo.load_state_dict(mejor["estado"])
    prob_va = predecir(modelo, datos["val"]["X"], res, dev)
    r = {"modelo": modelo, "f1_val": float(mejor["f1"]), "exactitud_val": float(accuracy_score(yva, prob_va.argmax(1))),
         "epoca_mejor": mejor["epoca"], "epocas": epoca, "segundos": time.perf_counter() - t0,
         "parametros_entrenables": parametros_entrenables(modelo),
         "parametros_totales": sum(p.numel() for p in modelo.parameters()), "historia": historia, "prob_val": prob_va}
    if evaluar_test:
        r["prob_test"] = predecir(modelo, datos["test"]["X"], res, dev)
    return r


def muestrear_configs(espacio, n, semilla):
    """Búsqueda aleatoria reproducible sobre la rejilla completa del espacio."""
    todas = [dict(zip(espacio, combo)) for combo in itertools.product(*espacio.values())]
    random.Random(semilla).shuffle(todas)
    return todas[:n]


def _registro(ruta):
    def log(msg):
        print(msg, flush=True)
        with open(ruta, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    return log


def _datos(cfg, splits, fraccion=1.0):
    return {s: cargar_split(RAIZ / cfg["salidas"]["manifiesto"], RAIZ / cfg["procesadas"]["carpeta"], s, fraccion)
            for s in splits}


def ejecutar_referencia(cfg, dev):
    """Extractor congelado + regresión logística: C elegido por F1 macro de validación."""
    exp, art = RAIZ / cfg["experimentos"], RAIZ / cfg["artefactos"]
    (exp / "probs").mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    log = _registro(exp / "referencia.log")
    t0 = time.perf_counter()
    datos = _datos(cfg, ("train", "val", "test"))
    ext = ExtractorCongelado().to(dev)
    huella = sum(float(p.double().sum()) for p in ext.parameters())
    res = cfg["referencia"]["resolucion"]
    with torch.no_grad():
        feats = {s: torch.cat([ext(a_entrada(d["X"][i:i + 128], res, dev)).cpu()
                               for i in range(0, len(d["X"]), 128)]).numpy() for s, d in datos.items()}
    assert huella == sum(float(p.double().sum()) for p in ext.parameters()), "el extractor cambió"
    esc = StandardScaler().fit(feats["train"])
    Z = {s: esc.transform(f) for s, f in feats.items()}
    y = {s: d["y"].numpy() for s, d in datos.items()}
    filas, mejor = [], None
    for C in cfg["referencia"]["C"]:
        t = time.perf_counter()
        clf = LogisticRegression(C=C, max_iter=5000).fit(Z["train"], y["train"])
        prob = clf.predict_proba(Z["val"])
        f1 = float(f1_score(y["val"], prob.argmax(1), average="macro"))
        filas.append({"C": C, "f1_val": f1, "exactitud_val": float(accuracy_score(y["val"], prob.argmax(1))),
                      "segundos": time.perf_counter() - t})
        log(f"  [referencia] C={C}: F1 val {f1:.4f}")
        if mejor is None or f1 > mejor[0]:
            mejor = (f1, C, clf)
    pd.DataFrame(filas).to_csv(exp / "busqueda_referencia.csv", index=False)
    clf = mejor[2]
    prob = {s: clf.predict_proba(Z[s]) for s in ("val", "test")}
    resumen = {"C": mejor[1], "configs": len(filas), "segundos_total": time.perf_counter() - t0,
               "parametros_entrenables": int(clf.coef_.size + clf.intercept_.size),
               "extractor": "mobilenet_v3_large IMAGENET1K_V2 (congelado)",
               "val": metricas(y["val"], prob["val"]), "test": metricas(y["test"], prob["test"])}
    with open(exp / "referencia_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    np.savez_compressed(exp / "probs" / "referencia.npz", val=prob["val"].astype(np.float32),
                        test=prob["test"].astype(np.float32))
    joblib.dump({"escalador": esc, "clf": clf, "C": mejor[1], "clases": CLASES, "resolucion": res,
                 "extractor": resumen["extractor"]}, art / "referencia_logistica.joblib")
    return resumen


def ejecutar_busqueda(familia, cfg, dev):
    """Búsqueda aleatoria con una semilla; el test no se usa. Reanudable: salta las configs ya registradas."""
    f, exp = cfg[familia], RAIZ / cfg["experimentos"]
    exp.mkdir(parents=True, exist_ok=True)
    log = _registro(exp / f"busqueda_{familia}.log")
    ruta = exp / f"busqueda_{familia}.csv"
    hechas = pd.read_csv(ruta) if ruta.exists() else pd.DataFrame(columns=["config"])
    datos = _datos(cfg, ("train", "val"))
    semilla = cfg["semillas"]["inicio"]
    for k, conf in enumerate(muestrear_configs(f["espacio"], f["n_configs"], semilla)):
        conf = {**f["fijos"], **conf}
        clave = json.dumps(conf, sort_keys=True)
        if clave in set(hechas["config"]):
            continue
        log(f"[busqueda {familia}] config {k + 1}/{f['n_configs']}: {clave}")
        r = entrenar_red(familia, conf, semilla, datos, dev, f["max_epocas"], f["paciencia"], log=log)
        fila = {"config": clave, "f1_val": r["f1_val"], "exactitud_val": r["exactitud_val"],
                "epoca_mejor": r["epoca_mejor"], "epocas": r["epocas"], "segundos": round(r["segundos"], 1),
                "parametros_entrenables": r["parametros_entrenables"], "parametros_totales": r["parametros_totales"]}
        hechas = pd.concat([hechas, pd.DataFrame([fila])], ignore_index=True)
        hechas.to_csv(ruta, index=False)
        log(f"[busqueda {familia}] -> F1 val {r['f1_val']:.4f} en {r['segundos']:.0f} s")
    mejor = hechas.sort_values("f1_val", ascending=False).iloc[0]
    with open(exp / f"mejor_{familia}.json", "w", encoding="utf-8") as fh:
        json.dump(json.loads(mejor["config"]), fh, indent=2)
    return hechas


def ejecutar_semillas(familia, cfg, dev):
    """30 semillas de la configuración elegida en validación; aquí sí se evalúa el test. Reanudable."""
    f, exp, art = cfg[familia], RAIZ / cfg["experimentos"], RAIZ / cfg["artefactos"]
    (exp / "probs").mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    log = _registro(exp / f"semillas_{familia}.log")
    with open(exp / f"mejor_{familia}.json", encoding="utf-8") as fh:
        conf = json.load(fh)
    ruta = exp / f"semillas_{familia}.csv"
    hechas = pd.read_csv(ruta) if ruta.exists() else pd.DataFrame(columns=["semilla"])
    datos = _datos(cfg, ("train", "val", "test"))
    lista = get_seeds(cfg["semillas"]["n"], cfg["semillas"]["inicio"])
    for s in lista:
        if s in set(hechas["semilla"]):
            continue
        log(f"[semillas {familia}] semilla {s} ({lista.index(s) + 1}/{len(lista)})")
        r = entrenar_red(familia, conf, s, datos, dev, f["max_epocas"], f["paciencia"], evaluar_test=True, log=log)
        mv, mt = metricas(datos["val"]["y"], r["prob_val"]), metricas(datos["test"]["y"], r["prob_test"])
        fila = {"semilla": s, **{f"val_{k}": v for k, v in mv.items() if k != "matriz_confusion"},
                **{f"test_{k}": v for k, v in mt.items() if k != "matriz_confusion"},
                "epoca_mejor": r["epoca_mejor"], "epocas": r["epocas"], "segundos": round(r["segundos"], 1),
                "parametros_entrenables": r["parametros_entrenables"], "parametros_totales": r["parametros_totales"]}
        np.savez_compressed(exp / "probs" / f"{familia}_seed{s}.npz", val=r["prob_val"].astype(np.float32),
                            test=r["prob_test"].astype(np.float32), confusion_test=np.array(mt["matriz_confusion"]))
        if s == lista[0]:  # modelo desplegado: semilla fijada de antemano, no la mejor en test
            pd.DataFrame(r["historia"]).to_csv(exp / f"curva_{familia}_seed{s}.csv", index=False)
            torch.save({"state_dict": r["modelo"].state_dict(), "familia": familia, "config": conf, "clases": CLASES,
                        "resolucion": conf["resolucion"], "normalizacion": {"media": MEDIA.flatten().tolist(),
                                                                            "desv": DESV.flatten().tolist()},
                        "semilla": s, "torch": torch.__version__}, art / f"{familia}.pt")
        hechas = pd.concat([hechas, pd.DataFrame([fila])], ignore_index=True)
        hechas.to_csv(ruta, index=False)
        log(f"[semillas {familia}] semilla {s}: F1 val {mv['f1_macro']:.4f} | F1 test {mt['f1_macro']:.4f} "
            f"| {r['segundos']:.0f} s")
    return hechas


def ejecutar_demo(cfg, dev):
    """Corrida breve real (< 2 min): CNN propia, 1 época, 10 % de train; métricas en validación."""
    d, f = cfg["demo"], cfg["cnn"]
    datos = _datos(cfg, ("train", "val"), d["fraccion"])
    conf = {**f["fijos"], **{k: v[0] for k, v in f["espacio"].items()}, "resolucion": d["resolucion"]}
    r = entrenar_red("cnn", conf, cfg["semillas"]["inicio"], datos, dev, d["max_epocas"], 1)
    return {"imagenes_train": len(datos["train"]["y"]), "imagenes_val": len(datos["val"]["y"]),
            "f1_val": r["f1_val"], "exactitud_val": r["exactitud_val"], "segundos_entrenamiento": round(r["segundos"], 1)}


def experimento_fuga(cfg, dev):
    """Misma referencia y mismo ajuste fino, pero con partición ALEATORIA por imagen (ignorando grupos):
    cuantifica cuánto se infla el F1 cuando casi-duplicados quedan en train y test."""
    from sklearn.model_selection import train_test_split

    from transport_ai.vision.audit import a_enteros, hamming
    exp = RAIZ / cfg["experimentos"]
    log = _registro(exp / "fuga.log")
    partes = _datos(cfg, ("train", "val", "test"))
    X = torch.cat([partes[s]["X"] for s in partes])
    y = torch.cat([partes[s]["y"] for s in partes])
    df = pd.concat([partes[s]["df"] for s in partes], ignore_index=True)
    semilla = cfg["semillas"]["inicio"]
    idx = np.arange(len(y))
    tr, resto = train_test_split(idx, test_size=0.30, stratify=y.numpy(), random_state=semilla)
    va, te = train_test_split(resto, test_size=0.50, stratify=y.numpy()[resto], random_state=semilla)
    H = a_enteros(df["dhash"])
    dmin = np.array([hamming(h, H[tr]).min() for h in H[te]])
    fuga = float(np.mean(dmin <= cfg["auditoria"]["umbral_hamming"]))
    log(f"[fuga] partición aleatoria: {fuga:.1%} del test tiene un casi-duplicado en train")
    with open(exp / "referencia_resumen.json", encoding="utf-8") as fh:
        ref = json.load(fh)
    ext = ExtractorCongelado().to(dev)
    with torch.no_grad():
        feats = torch.cat([ext(a_entrada(X[i:i + 128], 224, dev)).cpu() for i in range(0, len(X), 128)]).numpy()
    esc = StandardScaler().fit(feats[tr])
    clf = LogisticRegression(C=ref["C"], max_iter=5000).fit(esc.transform(feats[tr]), y.numpy()[tr])
    f1_ref = float(f1_score(y.numpy()[te], clf.predict(esc.transform(feats[te])), average="macro"))
    log(f"[fuga] referencia con partición aleatoria: F1 test {f1_ref:.4f}")
    datos = {n: {"X": X[i], "y": y[i]} for n, i in (("train", tr), ("val", va), ("test", te))}
    with open(exp / "mejor_ajuste.json", encoding="utf-8") as fh:
        conf = json.load(fh)
    r = entrenar_red("ajuste", conf, semilla, datos, dev, cfg["ajuste"]["max_epocas"], cfg["ajuste"]["paciencia"],
                     evaluar_test=True, log=log)
    f1_aj = float(f1_score(y.numpy()[te], r["prob_test"].argmax(1), average="macro"))
    sem = pd.read_csv(exp / "semillas_ajuste.csv")
    tabla = pd.DataFrame([
        {"particion": "por grupos (la del trabajo)", "test_con_casi_duplicado_en_train": 0.0,
         "f1_test_referencia": ref["test"]["f1_macro"],
         "f1_test_ajuste_semilla_42": float(sem.loc[sem["semilla"] == semilla, "test_f1_macro"].iloc[0])},
        {"particion": "aleatoria por imagen", "test_con_casi_duplicado_en_train": fuga,
         "f1_test_referencia": f1_ref, "f1_test_ajuste_semilla_42": f1_aj}])
    tabla.to_csv(RAIZ / "reports" / "tables" / "m2_fuga_aleatoria_vs_grupos.csv", index=False)
    return tabla
