"""Tablas y figuras de resultados del módulo de visión (M2, P3), desde archivos guardados (sin reentrenar)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from transport_ai.vision.data import CLASES
from transport_ai.vision.train import metricas

RAIZ = Path(__file__).resolve().parents[2]
NOMBRES = {"referencia": "Referencia (logística)", "cnn": "CNN propia", "ajuste": "Ajuste fino MobileNetV3"}


def _cargar(cfg):
    exp = RAIZ / cfg["experimentos"]
    man = pd.read_csv(RAIZ / cfg["salidas"]["manifiesto"])
    test = man[man["split"] == "test"].reset_index(drop=True)
    y = test["clase"].map(CLASES.index).to_numpy()
    probs = {"referencia": [np.load(exp / "probs" / "referencia.npz")["test"]]}
    sem = {f: pd.read_csv(exp / f"semillas_{f}.csv") for f in ("cnn", "ajuste")}
    for f, s in sem.items():
        probs[f] = [np.load(exp / "probs" / f"{f}_seed{k}.npz")["test"] for k in s["semilla"]]
    return exp, test, y, probs, sem


def tabla_comparacion(cfg, exp, sem):
    ref = json.load(open(exp / "referencia_resumen.json", encoding="utf-8"))
    filas = [{"modelo": NOMBRES["referencia"], "configs_busqueda": ref["configs"],
              "minutos_busqueda": ref["segundos_total"] / 60, "corridas_finales": 1, "horas_finales": 0.0,
              "parametros_entrenables": ref["parametros_entrenables"], "parametros_totales": ref["parametros_entrenables"],
              "val_f1_media": ref["val"]["f1_macro"], "val_f1_sd": np.nan,
              "test_f1_media": ref["test"]["f1_macro"], "test_f1_sd": np.nan, "test_f1_peor": ref["test"]["f1_macro"],
              "test_f1_mejor": ref["test"]["f1_macro"], "test_exactitud_media": ref["test"]["exactitud"],
              "test_f1_desplegado": ref["test"]["f1_macro"]}]
    for f in ("cnn", "ajuste"):
        b, s = pd.read_csv(exp / f"busqueda_{f}.csv"), sem[f]
        filas.append({"modelo": NOMBRES[f], "configs_busqueda": len(b), "minutos_busqueda": b["segundos"].sum() / 60,
                      "corridas_finales": len(s), "horas_finales": s["segundos"].sum() / 3600,
                      "parametros_entrenables": int(s["parametros_entrenables"].iloc[0]),
                      "parametros_totales": int(s["parametros_totales"].iloc[0]),
                      "val_f1_media": s["val_f1_macro"].mean(), "val_f1_sd": s["val_f1_macro"].std(),
                      "test_f1_media": s["test_f1_macro"].mean(), "test_f1_sd": s["test_f1_macro"].std(),
                      "test_f1_peor": s["test_f1_macro"].min(), "test_f1_mejor": s["test_f1_macro"].max(),
                      "test_exactitud_media": s["test_exactitud"].mean(),
                      "test_f1_desplegado": s.loc[s["semilla"] == cfg["semillas"]["inicio"], "test_f1_macro"].iloc[0]})
    return pd.DataFrame(filas)


def tabla_por_clase(y, probs):
    filas = []
    for f, lista in probs.items():
        ms = [metricas(y, p) for p in lista]
        for c in CLASES:
            fila = {"modelo": NOMBRES[f], "clase": c}
            for m in ("precision", "recall", "f1"):
                v = np.array([x[f"{m}_{c}"] for x in ms])
                fila[f"{m}_media"], fila[f"{m}_sd"] = v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan)
            filas.append(fila)
    return pd.DataFrame(filas)


def tabla_por_origen(test, y, probs):
    filas = []
    for f, lista in probs.items():
        for o in sorted(test["origen"].unique()):
            m = (test["origen"] == o).to_numpy()
            v = np.array([f1_score(y[m], p[m].argmax(1), labels=range(5), average="macro", zero_division=0) for p in lista])
            filas.append({"modelo": NOMBRES[f], "origen": o, "imagenes_test": int(m.sum()), "f1_macro_media": v.mean(),
                          "f1_macro_sd": v.std(ddof=1) if len(v) > 1 else np.nan, "f1_peor": v.min(), "f1_mejor": v.max()})
    return pd.DataFrame(filas)


def figura_busqueda(exp, ruta):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, f in zip(axes, ("cnn", "ajuste")):
        b = pd.read_csv(exp / f"busqueda_{f}.csv").reset_index()
        ax.bar(b["index"] + 1, b["f1_val"], color=["tab:orange" if v == b["f1_val"].max() else "tab:blue" for v in b["f1_val"]])
        ax.set(title=f"Búsqueda: {NOMBRES[f]} ({len(b)} configs, semilla 42)", xlabel="configuración (orden de ejecución)",
               ylabel="F1 macro en validación", ylim=(0, 1))
    fig.tight_layout(); fig.savefig(ruta, dpi=130); plt.close(fig)


def figura_curvas(exp, ruta, semilla):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for f, color in (("cnn", "tab:blue"), ("ajuste", "tab:green")):
        c = pd.read_csv(exp / f"curva_{f}_seed{semilla}.csv")
        axes[0].plot(c["epoca"], c["perdida_train"], "-", color=color, label=f"{NOMBRES[f]}: train")
        axes[0].plot(c["epoca"], c["perdida_val"], "--", color=color, label=f"{NOMBRES[f]}: validación")
        axes[1].plot(c["epoca"], c["f1_val"], "-o", color=color, ms=3, label=NOMBRES[f])
    axes[0].set(xlabel="época", ylabel="entropía cruzada", title="Pérdida (semilla 42)")
    axes[1].set(xlabel="época", ylabel="F1 macro en validación", title="F1 en validación (semilla 42)", ylim=(0, 1))
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ruta, dpi=130); plt.close(fig)


def figura_semillas(sem, ref_f1, ruta):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    datos = [sem["cnn"]["test_f1_macro"], sem["ajuste"]["test_f1_macro"]]
    ax.boxplot(datos, widths=0.5)
    for i, d in enumerate(datos, start=1):
        ax.scatter(np.random.default_rng(0).normal(i, 0.04, len(d)), d, s=12, alpha=0.6)
    ax.axhline(ref_f1, color="tab:red", ls="--", label=f"{NOMBRES['referencia']}: {ref_f1:.3f}")
    ax.set_xticks([1, 2], [NOMBRES["cnn"], NOMBRES["ajuste"]])
    ax.set(ylabel="F1 macro en test", title="Variabilidad entre 30 semillas", ylim=(0, 1))
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(ruta, dpi=130); plt.close(fig)


def figura_confusion(y, probs, ruta):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    cortas = ["seguro", "giro", "escribir", "hablar", "otras"]
    for ax, f in zip(axes, ("referencia", "cnn", "ajuste")):
        cm = np.array(metricas(y, probs[f][0])["matriz_confusion"], dtype=float)
        cm = cm / cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks(range(5), cortas, rotation=30); ax.set_yticks(range(5), cortas)
        ax.set(title=f"{NOMBRES[f]}" + ("" if f == "referencia" else " (semilla 42)"), xlabel="predicha", ylabel="real")
    fig.suptitle("Matrices de confusión en test (normalizadas por fila: recall por clase)")
    fig.tight_layout(); fig.savefig(ruta, dpi=130); plt.close(fig)


def generar(cfg):
    exp, test, y, probs, sem = _cargar(cfg)
    tab, fig = RAIZ / "reports" / "tables", RAIZ / "reports" / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    comp = tabla_comparacion(cfg, exp, sem)
    comp.to_csv(tab / "m2_comparacion.csv", index=False)
    clase, origen = tabla_por_clase(y, probs), tabla_por_origen(test, y, probs)
    clase.to_csv(tab / "m2_metricas_por_clase.csv", index=False)
    origen.to_csv(tab / "m2_por_origen.csv", index=False)
    figura_busqueda(exp, fig / "m2_04_busqueda.png")
    figura_curvas(exp, fig / "m2_05_curvas_aprendizaje.png", cfg["semillas"]["inicio"])
    figura_semillas(sem, comp.loc[0, "test_f1_media"], fig / "m2_06_semillas.png")
    figura_confusion(y, probs, fig / "m2_07_confusion.png")
    return comp, clase, origen


def figura_gradcam(cfg, familia, ruta_fig, ruta_tabla, n=10, semilla=0):
    """10 aciertos (2 por clase) y 10 errores (estratificados por clase real), elegidos al azar con semilla fija."""
    from transport_ai.vision.infer import cargar_modelo, gradcam, imagen_a_tensor, superponer
    from transport_ai.vision.train import a_entrada
    import torch
    from PIL import Image
    exp, test, y, probs, sem = _cargar(cfg)
    s0 = cfg["semillas"]["inicio"]
    prob = np.load(exp / "probs" / f"{familia}_seed{s0}.npz")["test"]
    t = test.assign(real=y, pred=prob.argmax(1), p_pred=prob.max(1))
    rng = np.random.default_rng(semilla)
    barajar = lambda d: d.sample(frac=1, random_state=semilla)
    aciertos = barajar(t[t["real"] == t["pred"]]).groupby("real").head(n // 5)
    err = t[t["real"] != t["pred"]]
    errores = barajar(err).groupby("real").head(n // 5)
    if len(errores) < n:
        errores = pd.concat([errores, err.drop(errores.index).sample(n - len(errores), random_state=semilla)])
    ejemplos = pd.concat([aciertos.assign(tipo="acierto"), errores.assign(tipo="error")])
    modelo, ck = cargar_modelo(RAIZ / cfg["artefactos"] / f"{familia}.pt")
    carpeta = RAIZ / cfg["procesadas"]["carpeta"]
    fig, axes = plt.subplots(10, 4, figsize=(9, 23))
    for k, (_, r) in enumerate(ejemplos.iterrows()):
        img = Image.open((carpeta / r["ruta"]).with_suffix(".jpg")).convert("RGB")
        cam, _ = gradcam(modelo, familia, a_entrada(imagen_a_tensor(img), ck["resolucion"], torch.device("cpu")))
        fila, col = k % 10, 2 * (k // 10)
        axes[fila, col].imshow(img); axes[fila, col + 1].imshow(superponer(img, cam))
        axes[fila, col].set_title(f"{r['tipo']} | {r['origen']}\nreal: {CLASES[r['real']]}", fontsize=7)
        axes[fila, col + 1].set_title(f"pred: {CLASES[r['pred']]} ({r['p_pred']:.2f})", fontsize=7)
        axes[fila, col].axis("off"); axes[fila, col + 1].axis("off")
    fig.suptitle(f"Grad-CAM, {NOMBRES[familia]} (semilla {s0}): aciertos (izq.) y errores (der.)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.985]); fig.savefig(ruta_fig, dpi=110); plt.close(fig)
    ejemplos.assign(real=ejemplos["real"].map(lambda i: CLASES[i]), pred=ejemplos["pred"].map(lambda i: CLASES[i]))[
        ["tipo", "ruta", "origen", "real", "pred", "p_pred"]].to_csv(ruta_tabla, index=False)
    return ejemplos


def politica_alertas(cfg, familia="ajuste"):
    """Alerta si p_alerta = suma de probabilidades de las clases de alerta >= umbral.
    El umbral se elige en VALIDACIÓN minimizando costo = c_fa * falsas alarmas + c_om * omisiones."""
    exp, pol = RAIZ / cfg["experimentos"], cfg["alertas"]
    man = pd.read_csv(RAIZ / cfg["salidas"]["manifiesto"])
    s0 = cfg["semillas"]["inicio"]
    umbrales = np.round(np.arange(0.05, 0.951, 0.05), 2)
    c_fa, c_om = pol["costos"]["falsa_alarma"], pol["costos"]["omision"]

    def evaluar(split, prob, idx):
        d = man[man["split"] == split].reset_index(drop=True)
        real = np.isin(d["clase"].map(CLASES.index).to_numpy(), idx)
        p = prob[:, idx].sum(1)
        filas = []
        for u in umbrales:
            a, n = p >= u, len(p)
            fp, fn, tp = int((a & ~real).sum()), int((~a & real).sum()), int((a & real).sum())
            filas.append({"umbral": u, "falsas_alarmas": fp, "omisiones": fn,
                          "falsas_alarmas_por_1000": 1000 * fp / n, "omisiones_por_1000": 1000 * fn / n,
                          "recall_distraccion": tp / max(real.sum(), 1), "precision_alerta": tp / max(a.sum(), 1),
                          "costo": c_fa * fp + c_om * fn})
        return pd.DataFrame(filas), d, real, p

    probs = np.load(exp / "probs" / f"{familia}_seed{s0}.npz")
    idx = [CLASES.index(c) for c in pol["clases_alerta"]]
    val, _, _, _ = evaluar("val", probs["val"], idx)
    u = float(val.loc[val["costo"].idxmin(), "umbral"])
    test, dtest, real, p = evaluar("test", probs["test"], idx)
    sens = [{"costo_omision_sobre_falsa_alarma": r,
             "umbral_elegido_en_val": float(val.loc[(val["falsas_alarmas"] + r * val["omisiones"]).idxmin(), "umbral"])}
            for r in (1, 2, 5, 10)]
    por_origen = []
    for o in sorted(dtest["origen"].unique()):
        m = (dtest["origen"] == o).to_numpy()
        a, rr, n = p[m] >= u, real[m], int(m.sum())
        por_origen.append({"origen": o, "imagenes": n, "falsas_alarmas_por_1000": 1000 * (a & ~rr).sum() / n,
                           "omisiones_por_1000": 1000 * (~a & rr).sum() / n,
                           "recall_distraccion": (a & rr).sum() / max(rr.sum(), 1)})
    sem = pd.read_csv(exp / f"semillas_{familia}.csv")
    var = []
    for s in sem["semilla"]:
        a = np.load(exp / "probs" / f"{familia}_seed{s}.npz")["test"][:, idx].sum(1) >= u
        var.append({"falsas_alarmas_por_1000": 1000 * (a & ~real).sum() / len(a),
                    "omisiones_por_1000": 1000 * (~a & real).sum() / len(a)})
    var = pd.DataFrame(var)
    idx_g = idx + [CLASES.index("turning")]
    val_g, _, _, _ = evaluar("val", probs["val"], idx_g)
    u_g = float(val_g.loc[val_g["costo"].idxmin(), "umbral"])
    test_g, _, _, _ = evaluar("test", probs["test"], idx_g)
    fila = lambda t, uu: {k: float(v) for k, v in t.loc[t["umbral"] == uu].iloc[0].items()}
    resumen = {"modelo": f"{familia}-seed{s0}", "clases_alerta": pol["clases_alerta"], "costos": pol["costos"],
               "umbral_elegido_en_val": u, "test_en_umbral": fila(test, u), "sensibilidad_costos": sens,
               "test_por_origen": por_origen,
               "variabilidad_30_semillas": {k: {"media": float(var[k].mean()), "sd": float(var[k].std())} for k in var},
               "alternativa_giro_alerta": {"umbral_elegido_en_val": u_g, "test_en_umbral": fila(test_g, u_g)},
               "nota": "Por cada 1000 imágenes, no 1000 situaciones independientes: hay fotogramas cercanos."}
    tab = RAIZ / "reports" / "tables"
    test.to_csv(tab / "m2_alertas_por_umbral_test.csv", index=False)
    with open(tab / "m2_alertas_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2, default=float)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.plot(val["umbral"], val["costo"], "-o", ms=3)
    a1.axvline(u, color="tab:red", ls="--", label=f"umbral elegido: {u}")
    a1.set(xlabel="umbral sobre p_alerta", ylabel=f"costo = {c_fa}·FA + {c_om}·omisiones",
           title="Validación: costo por umbral"); a1.legend(fontsize=8)
    a2.plot(test["umbral"], test["falsas_alarmas_por_1000"], "-o", ms=3, label="falsas alarmas")
    a2.plot(test["umbral"], test["omisiones_por_1000"], "-o", ms=3, label="distracciones no detectadas")
    a2.axvline(u, color="tab:red", ls="--")
    a2.set(xlabel="umbral sobre p_alerta", ylabel="por cada 1000 imágenes", title="Test: falsas alarmas y omisiones")
    a2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RAIZ / "reports" / "figures" / "m2_10_alertas.png", dpi=130); plt.close(fig)
    return resumen
