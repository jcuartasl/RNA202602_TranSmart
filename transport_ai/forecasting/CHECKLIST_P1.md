# Checklist de aceptación P1 (M1 — pronóstico de demanda)

Fuentes de requisitos: enunciado oficial *Trabajo 03* (Módulo 1 y requisitos comunes) y guía del equipo (§4, §10, §14).
Estado al 2026-11-28, tras la corrección del dataset. Estados: **completado** (ejecutado y verificado) · **parcial** · **pendiente** · **en curso**.
Las preguntas de negocio (flota, conductores, costos, temporada alta) son de P2 y no se evalúan aquí.

## Bloqueo de datos: resuelto (2026-11-28)
El CSV local estaba truncado (en 2023 faltaba el 13,4 % uniforme). Se completó 2023 desde la API oficial y se verificó
contra el portal (2021 0,00 %, 2022 0,04 %, 2023 0,00 %). Todo se recalculó con `--mode full` (5 434 s) y los 52 tests
pasan. Lo calculado con el archivo truncado quedó archivado en `data/raw/_csv_truncado_2026-11-28/`, que Git ignora.

## Checklist

| # | Requisito | Evidencia | Estado | Acción para cerrarlo |
|---|---|---|---|---|
| 1 | Dataset oficial Supertransporte, citado | recurso `eh75-8ah6`, CC BY-SA 4.0, SHA-256 del archivo en `forecast_manifest.json` | **completado** | — |
| 2 | Registros, variables, periodo y rutas reportados | `auditoria_crudo.json` (34,3 M filas, 10 variables), `rutas.parquet` (181 rutas aptas, 20 modeladas), verificación por año contra el portal | **completado** | — |
| 3 | Significado de las variables del diccionario + inconsistencias | `DICCIONARIO.md`, tabla "Diccionario oficial vs datos" (6 inconsistencias, p. ej. destino = municipio, no departamento) | **completado** | — |
| 4 | DIVIPOLA desde la fuente oficial | `gdxc-w37w` (DANE), 1 856/1 856 rutas cruzadas, nombres en `rutas.parquet` | **completado** | — |
| 5 | Caso de uso: quién, qué decisión, anticipación, información disponible | §1 del blog; exógenas solo de calendario | **completado** | — |
| 6 | Objetivo: pasajeros por ruta dirigida y día; agregación documentada | `data.serie_completa`, `DICCIONARIO.md`; `TIPO_DESPACHO = ORIGEN`, justificado con el diccionario oficial | **completado** | — |
| 7 | Días sin registro ≠ cero | NaN + máscara; `test_serie_distingue_cero_real_de_dia_desconocido`, `test_perdida_ignora_dias_desconocidos` | **completado** | — |
| 8 | Ceros con despacho y anomalías detectados y tratados | `anomalias_series.csv` (cero con despacho → desconocido; atípicos marcados), `anomalias_crudo.csv` (fechas imposibles); versión `pasajeros_sin_limpiar` | **completado** | (opcional) sensibilidad con la serie sin limpiar |
| 9 | Duplicados | 19,6 % de duplicados exactos conservados; patrón por mes y por pasajeros; presentes en la fuente (conteos del portal) | **completado** | presentarlo en el blog como inferencia, no como hecho certificado |
| 10 | Hipótesis explícitas (día de semana, festivos/puentes, temporadas, Semana Santa, fin de año, pospandemia) y cuáles se confirman | `eda.py`, `reports/tables/m1_hipotesis.csv` (H1-H9), `m1_efectos_por_ruta.csv`; solo datos ≤ 2022 | **completado** | — |
| 11 | Tendencia y estacionalidad de cada ruta | efectos por ruta (tabla); figuras M1-1 y M1-2 | **completado** | — |
| 12 | Exógenas disponibles al decidir, en el repo, con fuente primaria | `features.calendario` (Ley 51 de 1983, Pascua), `test_festivos_colombia_2023_ley_emiliani`; vacaciones de mitad de año = supuesto | **completado** | citar Ley 51/1983 en el blog |
| 13 | Ingenuo estacional | `baselines.naive_estacional`, tests; ejecutado (`pred_*_baselines.parquet`) | **completado** | — |
| 14 | Modelo estadístico/lineal | Ridge con rezagos + calendario, 8 configuraciones (`search.csv`, mejor MASE val 1,059) | **completado** | — |
| 15 | MLP con ventanas de rezagos, optimizado | `models.MLP`; 16 configuraciones (ventana, capas, unidades, dropout, lr, pérdida); mejor MASE val 0,992 | **completado** | — |
| 16 | Arquitectura secuencial (LSTM/GRU/CNN1D), optimizada | `models.GRU` (ecuaciones en el docstring); 12 configuraciones; mejor MASE val 0,987 | **completado** | — |
| 17 | Justificar método de búsqueda y global vs por ruta | §3 y §4.3 del blog (búsqueda aleatoria; modelo global por efectos con signo distinto entre rutas) | **completado** | — |
| 18 | Pérdida justificada para conteos | §4.2 del blog: Poisson NLL, sobredispersión (H9), MAE elegido en validación, pinball como Laplace asimétrica | **completado** | revisión cruzada con P2 (derivación conjunta y flota con regreso) |
| 19 | Cuantil alto (P90) | cabeza monotónica P75-P95 (redes), residuos de validación (referencias); tests de no cruce | **completado** (implementación) | — |
| 20 | Cobertura y pérdida cuantílica medidas | `m1_metrics.csv`, `m1_seeds_resumen.csv`: cobertura90 en test de 0,888 (MLP), 0,851 (GRU), 0,919 (Ridge) y 0,905 (ingenuo) | **completado** | mejora propuesta: recalibración conformal del P90 de las redes con validación |
| 21 | Particiones temporales y origen rodante a 30 días, sin fuga | particiones por fecha objetivo; orígenes diarios iguales para los 4 modelos; `test_ventana_nunca_usa_futuro`, `test_origenes_no_cruzan_particiones`; escala y denominadores MASE solo de entrenamiento | **completado** | — |
| 22 | Temporada alta en test | test 2023-S2 incluye julio y diciembre; `m1_metrics_temporada.csv` (en temporada alta Ridge es el mejor) | **completado** | — |
| 23 | MAE, RMSE, MASE por ruta y agregados; días 1-7/8-14/15-30 | `m1_metrics_ruta.csv`, `m1_metrics_segmento.csv`, `m1_metrics_horizonte.csv` | **completado** | — |
| 24 | Presupuesto de búsqueda (configuraciones y tiempo total), también referencias | `m1_presupuesto.csv`: 36 configuraciones, 2 169 s de cómputo, 0 mediciones inválidas | **completado** | — |
| 25 | ≥ 30 semillas por red final: media, desviación, mejor, peor | `seeds_{mlp,gru}.csv`, `m1_seeds_resumen.csv`: MASE test 0,856 ± 0,019 (MLP) y 0,922 ± 0,018 (GRU), con mejor y peor | **completado** | — |
| 26 | Parámetros entrenables de cada modelo | `search.csv`, `m1_seeds_resumen.csv`, figura M1-3 (MLP 862 132, GRU 46 772, Ridge 40 110) | **completado** | — |
| 27 | Figuras: series, descomposición, pronóstico vs real con banda P90, error por horizonte, arquitectura, curvas de aprendizaje, búsqueda, cajas de 30 semillas | `reports/figures/m1_01..10` generadas (M1-10: pronóstico frente a real en las 20 rutas, como pide el enunciado); M1-3, M1-6, M1-7, M1-8 y M1-10 revisadas visualmente | **completado** | la figura de flota/conductores es de P2 |
| 28 | Artefactos finales + metadata (app sin reentrenar) | `artifacts/forecasting/{mlp.pt, gru.pt, baselines.joblib, metadata.json}`; el artefacto reproduce el MASE de test guardado | **completado** | — |
| 29 | `forecast()` de 30 días con contrato §2.2 | `infer.py`, `INTEGRACION.md`, `tests/integration/test_forecast_contract.py` (pasa con artefactos reales) | **completado** | — |
| 30 | Interfaz consumible por P2/P5 | contrato y tabla de paso desde el mock de P5 en `INTEGRACION.md` | **parcial** (falta adopción de P5) | P5: usar `rutas_disponibles()`, renombrar columnas, limitar fechas y cuantiles |
| 31 | Tests unitarios M1 (30 días, orden, sin futuro, no negativos, MASE con serie constante, P90) | `tests/unit/test_forecasting.py` + integración: 52 tests pasan (2026-11-28, datos corregidos) | **completado** | — |
| 32 | Reproducibilidad: versiones fijas, semillas, un comando, demo < 2 min, `--config/--set` | `requirements-p1.txt`, `forecast.yaml` (semillas 42-71, despliegue 42), `cli.py`; `--mode demo` tarda 20 s | **completado** | prueba de clon limpio (P5) |
| 33 | Sección P1 del blog (caso de uso, limpieza, hipótesis, modelos, ecuaciones GRU, hiperparámetros, discusión red vs referencia) | `reports/blog_p1_borrador.md` con resultados definitivos | **parcial** | revisión con P2 (sección de costos) y formato final APA (P5) |
| 34 | Hallazgo de IA de P1 ("cacería de alucinaciones") | candidatos reales en el código generado con IA del commit `a54627a`: P90 = punto × 1,24 heurístico, columnas inexistentes (`fecha_despacho`, `origen_divipola`), festivos sin Ley Emiliani, ventanas de train que invadían validación | **parcial** | borrador con 5 casos verificados en `reports/hallucination_log_p1_borrador.md`; falta pegar los prompts literales [COMPLETAR] y que P5 lo consolide |
| 35 | Limitaciones (abordaje en vía, regreso como otra serie, demanda censurada por la oferta) | §7 del blog y `README.md` | **completado** | revisión cruzada con P2 (derivación conjunta y flota con regreso) |

## Pendientes fuera del código de P1 (2026-11-28)
| Pendiente | Responsable | Detalle |
|---|---|---|
| Prompts literales de la cacería | P1 | pegar en los campos [COMPLETAR] de `hallucination_log_p1_borrador.md` |
| Ratificar acuerdos y fijar fechas reales en `configs/evaluation.yaml` | P2 | tabla "Acuerdos P1 ↔ P2" en `INTEGRACION.md` |
| Reemplazar el mock de demanda por `forecast()` | P5 | tabla de paso en `INTEGRACION.md` |
| `requirements.txt` común: añadir `scikit-learn`, `pyarrow`, `pyyaml`, `joblib`, `python-dateutil` | P5 | sin ellos `forecast()` no carga Ridge ni la serie (ver `requirements-p1.txt`) |
| Horas reales de P1 en `docs/worklog.csv` | P1 | regla de equidad de la guía §1.1 |
| Video individual (2-3 min) y ficha de sustentación de 1 página | P1 | guía §15 |
| Mejora opcional: recalibrar el P90 de las redes con validación (conformal) | P1 | cobertura test MLP 0,888 frente a 0,90 nominal |
