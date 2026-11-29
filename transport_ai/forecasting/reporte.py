"""Tablas, figuras (reports/figures/m1_*.png), metadata de despliegue y modo demo de M1.

Todo se regenera desde experiments/m1 y artifacts/forecasting sin reentrenar (salvo el mini-ensayo del demo).
"""

from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from transport_ai.common.paths import FIGURES, FORECASTING_ARTIFACTS, ROOT, TABLES
from transport_ai.forecasting import metricas as E
from transport_ai.forecasting import train as T

COLOR = {"naive": "#257de0", "ridge": "#f47230", "mlp": "#00b894", "gru": "#f2a600"}  # orden fijo, validado (CVD)
NOMBRE = {"naive": "Ingenuo estacional", "ridge": "Ridge (rezagos+calendario)", "mlp": "MLP", "gru": "GRU"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titlecolor": TXT,
                     "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight"})


def predicciones(split: str) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(T.EXP / f"pred_{split}_{m}.parquet") for m in ("baselines", "mlp", "gru")])
    return df.assign(model=pd.Categorical(df["model"], list(COLOR)))


def guardar(fig, nombre):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{nombre}.png")
    plt.close(fig)


# ---------------------------------------------------------------- tablas

def tablas(cfg: dict, ctx: dict) -> dict:
    TABLES.mkdir(parents=True, exist_ok=True)
    d = ctx["denom"]
    val, test = predicciones("val"), predicciones("test")
    cal = pd.DataFrame(ctx["cal"], index=ctx["fechas"], columns=T.CAL_COLS)
    alta = cal[["fin_ano", "semana_santa", "vacaciones_mitad", "festivo", "vispera"]].max(axis=1).astype(bool)
    test["temporada"] = np.where(alta.reindex(test["date"]).to_numpy(), "alta", "normal")
    test = E.con_segmento(test)
    seeds = pd.concat([pd.read_csv(T.EXP / f"seeds_{a}.csv") for a in ("mlp", "gru")])
    out = {
        "m1_metrics": pd.concat({"val": E.resumen(val, d), "test": E.resumen(test, d)}, names=["split"]),
        "m1_metrics_ruta": E.resumen(test, d, ["route_id", "model"]),
        "m1_metrics_segmento": E.resumen(test, d, ["segmento", "model"]),
        "m1_metrics_horizonte": E.resumen(test, d, ["horizon", "model"]),
        "m1_metrics_temporada": E.resumen(test, d, ["temporada", "model"]),
        "m1_seeds": seeds,
        "m1_seeds_resumen": T.resumen_semillas(seeds),
    }
    s = pd.read_csv(T.EXP / "search.csv")
    # tiempo de pared > 1 h en una sola configuración = equipo suspendido (2026-11-27/28), no cómputo: se excluye
    s["tiempo_invalido"] = s["seconds"] > 3600
    s.loc[s["tiempo_invalido"], "seconds"] = np.nan
    out["m1_presupuesto"] = s.groupby("model").agg(configuraciones=("hp", "size"), segundos=("seconds", "sum"),
                                                   tiempos_invalidos=("tiempo_invalido", "sum"),
                                                   params_min=("params", "min"), params_max=("params", "max"),
                                                   mejor_val_mase=("val_mase", "min"))
    for k, v in out.items():
        v.round(4).to_csv(TABLES / f"{k}.csv")
    return out


def escribir_metadata(cfg: dict, ctx: dict, seeds: pd.DataFrame, metricas: pd.DataFrame):
    medias = seeds.groupby("model")["val_mase"].mean()
    default = cfg["inference"]["default_model"]
    default = medias.idxmin() if default == "auto" else default  # elegido con VALIDACIÓN, nunca con test
    windows = [torch.load(FORECASTING_ARTIFACTS / f"{a}.pt", weights_only=True)["hp"]["window"] for a in ("mlp", "gru")]
    import joblib
    windows.append(joblib.load(FORECASTING_ARTIFACTS / "baselines.joblib")["ridge"]["hp"]["window"])
    origin_min = ctx["fechas"][max(max(windows), 28) - 1]
    rutas = pd.read_parquet(ROOT / cfg["data"]["processed_dir"] / "rutas.parquet").set_index("route_id").loc[ctx["rutas"]]
    meta = {
        "model_version": cfg["inference"]["model_version"], "default_model": default,
        "criterio_default": "menor MASE medio de validación en 30 semillas",
        "val_mase_medio_30_semillas": medias.round(4).to_dict(),
        "rutas": ctx["rutas"], "scale": [float(x) for x in ctx["scale"]], "levels": ctx["levels"],
        "horizon": ctx["H"], "origin_min": str(origin_min.date()), "origin_max": str(ctx["fechas"][-1].date()),
        "unidades": "pasajeros/día despachados desde el origen (TIPO_DESPACHO = ORIGEN)",
        "splits": cfg["splits"], "deploy_seed": cfg["seeds"]["deploy"],
        "test_metrics_deploy": metricas.loc["test"].round(4).to_dict(orient="index"),
        "catalogo": [{"route_id": r, "origen": r[:5], "destino": r[6:], "origen_nombre": rutas.loc[r, "origen_nombre"],
                      "destino_nombre": rutas.loc[r, "destino_nombre"], "pasajeros_media": round(float(rutas.loc[r, "pasajeros_media"]), 1),
                      "origin_min": str(origin_min.date()), "origin_max": str(ctx["fechas"][-1].date())} for r in ctx["rutas"]],
        "generado": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    (FORECASTING_ARTIFACTS / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


# ---------------------------------------------------------------- figuras

def sombrear_splits(ax, cfg):
    for s, a in (("val", 0.07), ("test", 0.14)):
        ax.axvspan(*pd.to_datetime(cfg["splits"][s]), color=TXT2, alpha=a, lw=0)


def fig_series(cfg, ctx):
    fig, axs = plt.subplots(5, 4, figsize=(13, 11), sharex=True)
    nombres = {c["route_id"]: f"{c['origen_nombre'].title()} → {c['destino_nombre'].title()}" for c in
               json.loads((FORECASTING_ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))["catalogo"]}
    for ax, r, y in zip(axs.flat, ctx["rutas"], ctx["Y"]):
        s = pd.Series(y, ctx["fechas"])
        ax.plot(s.index, s, color="#b6d5f8", lw=0.6)
        ax.plot(s.index, s.rolling(7, min_periods=4).mean(), color=COLOR["naive"], lw=1.4)
        sombrear_splits(ax, cfg)
        ax.set_title(f"{nombres[r]}\n{r}", fontsize=8)
    fig.suptitle("Figura M1-1. Pasajeros/día por ruta (diario y media móvil 7 d); sombreado: validación y test", color=TXT)
    guardar(fig, "m1_01_series_rutas")


def fig_estacionalidad(ctx, ruta="50001-11001"):
    r = ctx["rutas"].index(ruta)
    s = pd.Series(ctx["Y"][r], ctx["fechas"])
    tend = s.rolling(28, center=True, min_periods=14).mean()
    semanal = (s / s.rolling(7, center=True, min_periods=5).mean()).groupby(s.index.dayofweek).mean()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    a1.plot(s.index, s, color="#b6d5f8", lw=0.6, label="diario")
    a1.plot(tend.index, tend, color=COLOR["naive"], label="tendencia (media móvil 28 d)")
    a1.set_ylabel("pasajeros/día")
    a1.legend(frameon=False, loc="upper left")
    a1.set_title("Tendencia y estacionalidad anual")
    a2.bar(["lun", "mar", "mié", "jue", "vie", "sáb", "dom"], semanal - 1, color=COLOR["naive"], width=0.6)
    a2.axhline(0, color=TXT2, lw=0.8)
    a2.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
    a2.set_title("Perfil semanal (vs media móvil 7 d)")
    fig.suptitle(f"Figura M1-2. Descomposición de Villavicencio → Bogotá ({ruta})", color=TXT)
    guardar(fig, "m1_02_estacionalidad")


def fig_arquitecturas(cfg):
    hp = {a: torch.load(FORECASTING_ARTIFACTS / f"{a}.pt", weights_only=True)["hp"] for a in ("mlp", "gru")}
    F = len(T.CAL_COLS)
    cajas = {
        "mlp": [f"Ventana {hp['mlp']['window']}×{F + 2}\n(y escalada, máscara, calendario)",
                f"Calendario futuro 30×{F}", "One-hot ruta (20)", "Concatenar + aplanar",
                *[f"Densa {h} + ReLU + Dropout {hp['mlp']['dropout']}" for h in hp["mlp"]["hidden"]],
                "Densa 30×6", "softplus → punto ≥ 0\npunto + Σ softplus → P75..P95"],
        "gru": [f"Ventana {hp['gru']['window']}×{F + 2}", f"GRU {hp['gru']['layers']} capa(s), {hp['gru']['hidden']} unidades",
                f"último estado h_t ‖ calendario futuro 30×{F} ‖ ruta",
                f"Densa {2 * hp['gru']['hidden']} + ReLU + Dropout {hp['gru']['dropout']}", "Densa 30×6",
                "softplus → punto ≥ 0\npunto + Σ softplus → P75..P95"],
    }
    fig, axs = plt.subplots(1, 2, figsize=(11, 6))
    for ax, (a, cs) in zip(axs, cajas.items()):
        n = sum(v.numel() for v in torch.load(FORECASTING_ARTIFACTS / f"{a}.pt", weights_only=True)["state"].values())
        ax.axis("off")
        ax.set_title(f"{NOMBRE[a]}: multi-salida directa (30 días)\n{n:,} parámetros entrenables", color=TXT)
        ys = np.linspace(0.93, 0.07, len(cs))
        for i, (y, c) in enumerate(zip(ys, cs)):
            ax.text(0.5, y, c, ha="center", va="center", fontsize=8.5, color=TXT,
                    bbox=dict(boxstyle="round,pad=0.4", fc="#ffffff", ec=COLOR[a], lw=1.5))
            if i:
                ax.annotate("", (0.5, y + 0.045), (0.5, ys[i - 1] - 0.045), arrowprops=dict(arrowstyle="->", color=TXT2))
    fig.suptitle("Figura M1-3. Arquitecturas finales (configuración elegida en validación)", color=TXT)
    guardar(fig, "m1_03_arquitecturas")


def fig_curvas():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, a in zip(axs, ("mlp", "gru")):
        h = pd.DataFrame(torch.load(FORECASTING_ARTIFACTS / f"{a}.pt", weights_only=True)["history"])
        ax.plot(h.index + 1, h["train_loss"], color=COLOR[a], label="entrenamiento")
        ax.plot(h.index + 1, h["val_loss"], color=COLOR[a], ls="--", label="validación")
        ax.axvline(h["val_loss"].idxmin() + 1, color=TXT2, lw=0.8, ls=":")
        ax.set(title=f"{NOMBRE[a]} (semilla de despliegue)", xlabel="época", ylabel="pérdida (punto + pinball)")
        ax.legend(frameon=False)
    fig.suptitle("Figura M1-4. Curvas de aprendizaje; línea punteada = época restaurada por parada temprana", color=TXT)
    guardar(fig, "m1_04_curvas_aprendizaje")


def fig_busqueda(metricas):
    s = pd.read_csv(T.EXP / "search.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, a in enumerate(("ridge", "mlp", "gru")):
        v = s[s["model"] == a]["val_mase"].to_numpy()
        x = i + np.linspace(-0.15, 0.15, len(v))
        ax.scatter(x, v, s=36, color=COLOR[a], edgecolor="white", lw=1, zorder=3)
        ax.scatter(x[v.argmin()], v.min(), s=90, facecolor="none", edgecolor=TXT, lw=1.2, zorder=4)
    nv = metricas.loc[("val", "naive"), "mase"]
    ax.axhline(nv, color=COLOR["naive"], lw=1, ls="--")
    ax.text(2.45, nv, " ingenuo", va="center", color=TXT2)
    ax.set_xticks(range(3), [NOMBRE[a] for a in ("ridge", "mlp", "gru")])
    ax.set_ylabel("MASE validación")
    ax.set_title("Figura M1-5. Búsqueda aleatoria: cada punto es una configuración (círculo = elegida)")
    guardar(fig, "m1_05_busqueda")


def fig_semillas(seeds, metricas):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, a in enumerate(("mlp", "gru")):
        v = seeds[seeds["model"] == a]["test_mase"].to_numpy()
        ax.boxplot(v, positions=[i], widths=0.35, showfliers=False, medianprops=dict(color=TXT),
                   boxprops=dict(color=TXT2), whiskerprops=dict(color=TXT2), capprops=dict(color=TXT2))
        ax.scatter(i + np.random.default_rng(0).uniform(-0.12, 0.12, len(v)), v, s=14, color=COLOR[a], zorder=3)
    for b in ("naive", "ridge"):
        m = metricas.loc[("test", b), "mase"]
        ax.axhline(m, color=COLOR[b], lw=1, ls="--")
        ax.text(1.45, m, f" {NOMBRE[b]}", va="bottom", color=TXT2, fontsize=8)
    ax.set_xticks([0, 1], ["MLP (30 semillas)", "GRU (30 semillas)"])
    ax.set_xlim(-0.5, 2.3)
    ax.set_ylabel("MASE test")
    ax.set_title("Figura M1-6. Variabilidad entre 30 semillas vs referencias (test)")
    guardar(fig, "m1_06_semillas")


def fig_pronostico(test, ruta="50001-11001", origen="2023-11-30"):
    d = test[(test["route_id"] == ruta) & (test["origin_date"] == origen)]
    fig, ax = plt.subplots(figsize=(10, 4))
    obs = d[d["model"] == "naive"]
    ax.plot(obs["date"], obs["y"], color=TXT, lw=2, marker="o", ms=4, label="observado")
    for m in ("ridge", "mlp", "gru"):
        g = d[d["model"] == m]
        ax.plot(g["date"], g["point"], color=COLOR[m], label=f"{NOMBRE[m]} punto")
        ax.fill_between(g["date"], g["point"], g["p90"], color=COLOR[m], alpha=0.12, lw=0)
        ax.plot(g["date"], g["p90"], color=COLOR[m], lw=1, ls=":")
    ax.set_ylabel("pasajeros/día")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    ax.set_title(f"Figura M1-7. Pronóstico a 30 días desde {origen}, {ruta}: punto (línea) y P90 (punteada/banda)")
    guardar(fig, "m1_07_pronostico_p90")


def fig_pronostico_rutas(test, modelo="mlp"):
    """Pronóstico vs real por ruta en todo el test: orígenes cada 30 días (sin solapes) del modelo desplegado."""
    d = test[test["model"] == modelo]
    o0 = d["origin_date"].min()
    d = d[(d["origin_date"] - o0).dt.days % 30 == 0]
    fig, axs = plt.subplots(5, 4, figsize=(14, 12), sharex=True)
    for ax, (r, g) in zip(axs.flat, d.groupby("route_id")):
        g = g.sort_values("date")
        ax.fill_between(g["date"], g["point"], g["p90"], color=COLOR[modelo], alpha=0.2, lw=0)
        ax.plot(g["date"], g["point"], color=COLOR[modelo], lw=1.2)
        ax.plot(g["date"], g["y"], color=TXT, lw=0.8)
        ax.set_title(r, fontsize=8)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    fig.suptitle(f"Figura M1-10. Test 2023-S2 por ruta: observado (negro), {NOMBRE[modelo]} punto y banda hasta P90; "
                 "un origen cada 30 días", color=TXT)
    guardar(fig, "m1_10_pronostico_por_ruta")


def exportar_p2():
    """Tabla larga en el contrato de P2 (rolling_origin.EVAL_COLUMNS) para val y test, 4 modelos, orígenes diarios."""
    df = pd.concat([predicciones(s).assign(split=s) for s in ("val", "test")])
    df = df.rename(columns={"y": "y_true", "p90": "upper_q90"}).astype(
        {"model": str, "y_true": "float32", "point": "float32", "upper_q90": "float32"})  # float32: sobra para pax/día
    cols = ["origin_date", "date", "horizon", "route_id", "model", "y_true", "point", "upper_q90", "split"]
    df[cols].to_parquet(T.EXP / "rolling_forecasts.parquet", index=False, compression="zstd")


def fig_horizonte(hz):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for m in COLOR:
        g = hz.xs(m, level="model")["mase"]
        ax.plot(g.index, g.to_numpy(), color=COLOR[m], label=NOMBRE[m])
    ax.set(xlabel="horizonte (días)", ylabel="MASE test", xlim=(1, 30))
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))  # fuera del área: no tapa curvas
    ax.set_title("Figura M1-8. Error por día de horizonte (semilla de despliegue en las redes)", pad=28)
    guardar(fig, "m1_08_error_horizonte")


def fig_festivos():
    ef = pd.read_csv(TABLES / "m1_efectos_por_ruta.csv").sort_values("festivo")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(ef["route_id"], ef["festivo"], color=np.where(ef["festivo"] > 0, "#257de0", "#f47230"), height=0.6)
    ax.axvline(0, color=TXT2, lw=0.8)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
    ax.set_title("Figura M1-9. Efecto de un festivo por ruta (2021-S2 a 2022, MCO en log)\n"
                 "azul: sube (retorno hacia Bogotá) · naranja: baja (rutas pendulares regionales)")
    guardar(fig, "m1_09_efecto_festivo")


def correr(cfg: dict) -> pd.DataFrame:
    ctx = T.contexto(cfg)
    t = tablas(cfg, ctx)
    escribir_metadata(cfg, ctx, t["m1_seeds"], t["m1_metrics"])
    from transport_ai.forecasting.infer import forecast, metadata
    metadata.cache_clear()
    ej = forecast("50001-11001", "2023-12-31")
    ej.to_csv(FORECASTING_ARTIFACTS / "ejemplo_forecast.csv", index=False)
    (FORECASTING_ARTIFACTS / "ejemplo_entrada.json").write_text(json.dumps(
        {"route_id": "50001-11001", "origin_date": "2023-12-31", "horizon": 30, "quantile": 0.90}, indent=2), encoding="utf-8")
    fig_series(cfg, ctx)
    fig_estacionalidad(ctx)
    fig_arquitecturas(cfg)
    fig_curvas()
    fig_busqueda(t["m1_metrics"])
    fig_semillas(t["m1_seeds"], t["m1_metrics"])
    fig_pronostico(predicciones("test"))
    fig_pronostico_rutas(predicciones("test"))
    exportar_p2()
    fig_horizonte(t["m1_metrics_horizonte"])
    fig_festivos()
    return t["m1_metrics"]


def demo(cfg: dict, quantile: float = 0.90):
    """< 2 min, sin reentrenamiento completo: (1) inferencia con artefactos congelados, (2) re-evaluación del
    artefacto en test, (3) mini-entrenamiento REAL de 5 épocas (resultado de demostración, no final)."""
    from transport_ai.forecasting.infer import _red, forecast, metadata
    t0 = time.time()
    meta = metadata()
    print(f"Modelo por defecto: {meta['default_model']} ({meta['criterio_default']}); versión {meta['model_version']}")
    f = forecast("50001-11001", "2023-11-30", quantile=quantile)
    print(f[["date", "point", "upper_quantile", "observed"]].round(0).to_string(index=False))
    print(f"MAE de este origen: {(f['observed'] - f['point']).abs().mean():.1f} pax/día; "
          f"cobertura P{round(quantile * 100)}: {(f['observed'] <= f['upper_quantile']).mean():.0%}")
    ctx = T.contexto(cfg)
    m, ck = _red(meta["default_model"])
    D = T.datos(ctx, cfg, ck["hp"]["window"])
    met = E.metricas(T.largo(ctx, D["test"], *T.predecir(m, D["test"]), "x"), ctx["denom"])
    print(f"Artefacto congelado en test (todas las rutas y orígenes): MASE={met['mase']:.4f} cobertura90={met['cobertura90']:.3f}")
    hp = {"window": cfg["features"]["window"], "hidden": [128, 64], "dropout": 0.1, "lr": cfg["train"]["lr"], "loss": cfg["train"]["loss"]}
    cfg = {**cfg, "train": {**cfg["train"], "max_epochs": 5}}
    D = T.datos(ctx, cfg, hp["window"])
    model, hist = T.ajustar("mlp", hp, D, ctx, cfg, cfg["seeds"]["deploy"])
    mv = E.metricas(T.largo(ctx, D["val"], *T.predecir(model, D["val"]), "mlp"), ctx["denom"])
    print(f"[DEMO, no es resultado final] MLP 5 épocas, window={hp['window']} lr={hp['lr']}: MASE val={mv['mase']:.4f}")
    print(f"demo: {time.time() - t0:.1f} s")
