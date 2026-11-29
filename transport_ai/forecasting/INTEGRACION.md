# Guía de integración P1 → P2 / P5

**Qué resuelve P1.** Dada una ruta dirigida y una fecha de corte, entrega la demanda diaria esperada (pasajeros/día
despachados desde el origen) para los 30 días siguientes, junto con un cuantil alto (P90 por defecto) para planear con margen.
**Qué recibe.** Solo `route_id`, `origin_date`, `horizon`, `quantile` (y opcionalmente `model`). No hace falta pasarle
historia ni variables: la función lee la serie procesada y el calendario del repositorio. No entrena ni descarga nada.

> Modelo por defecto: MLP (`metadata.json`). Su P90 cubre ~89 % en test (ligeramente por debajo del nominal); para
> dimensionamiento conservador P2 puede comparar con `model="ridge"`, cuya cobertura P90 en test es 0,92.

## Contrato (implementado en `transport_ai/forecasting/infer.py`)

Firma de la guía del equipo (§2.2), implementada sin cambios: `forecast(route_id, origin_date, horizon=30, quantile=0.90)`
en `transport_ai/forecasting/infer.py`. Solo carga artefactos: **no entrena ni descarga nada**.

```python
from transport_ai.forecasting import forecast, rutas_disponibles

rutas = rutas_disponibles()    # DataFrame: route_id, origen, destino, origen_nombre, destino_nombre, pasajeros_media, origin_min, origin_max
fc = forecast("50001-11001", "2023-12-31", horizon=30, quantile=0.90)       # modelo por defecto (metadata.json)
fc = forecast("50001-11001", "2023-11-30", quantile=0.85, model="ridge")    # opcional: mlp | gru | ridge | naive
demanda_plan = fc["upper_quantile"]   # P2: dimensionar con P90; fc["point"] para el caso base
```

**Ruta.** `route_id = "ORIGEN-DESTINO"` con códigos DIVIPOLA de 5 dígitos como texto (`"50001-11001"` =
Villavicencio → Bogotá). Es dirigida: `"11001-50001"` es otra serie con su propio pronóstico. Solo existen las 20 rutas
de `rutas_disponibles()`; las demás no tienen datos suficientes (criterios en `DICCIONARIO.md`).

**Entradas y errores** (todas las violaciones lanzan `ValueError` con mensaje explícito; nunca se rellena en silencio):

| Entrada | Tipo | Regla |
|---|---|---|
| `route_id` | `str` | debe estar en `rutas_disponibles()`; ruta inexistente o no modelada → error |
| `origin_date` | `str` ISO, `date` o `Timestamp` | fecha de corte = último día con historia. Entre `origin_min` (hay `window` días previos) y `origin_max` = 2023-12-31 (último dato). Fuera de rango → error (datos insuficientes o fecha futura sin historia) |
| `horizon` | `int` | 1–30; devuelve las primeras `horizon` filas del pronóstico a 30 días |
| `quantile` | `float` | 0.75–0.95 (P75…P95 entrenados; intermedios por interpolación lineal). P50 no se ofrece |
| `model` | `str` o `None` | opcional; `None` = `default_model` elegido con validación |

Días desconocidos dentro de la ventana de historia no producen error: el modelo los recibe enmascarados.

**Salida**: `pandas.DataFrame` de `horizon` filas, una por día, ordenado por `date`:

| Columna | Tipo | Significado |
|---|---|---|
| `date` | `datetime64` | día pronosticado: `origin_date + horizon` (empieza el día siguiente al corte) |
| `route_id` | `str` | ruta pedida |
| `point` | `float` | pronóstico puntual de pasajeros/día despachados desde el origen (≥ 0). Con pérdida MAE estima la mediana |
| `upper_quantile` | `float` | cuantil `quantile` (p. ej. P90), pasajeros/día, siempre ≥ `point`. **Unilateral**: nivel que la demanda no debería superar en ~90 % de los días; no es un intervalo de confianza. Su cobertura real se mide en test |
| `origin_date` | `datetime64` | fecha de corte |
| `model_version` | `str` | versión de artefactos (`m1-v2`) |
| `horizon` | `int` | 1..30 |
| `quantile`, `model` | `float`, `str` | trazabilidad |
| `observed` | `float` | dato real si existe (backtesting); NaN para fechas futuras. No usarlo como entrada |

Valores en pasajeros/día sin redondear: P2 aplica `ceil` en sus fórmulas. Ejemplo real:
`artifacts/forecasting/ejemplo_entrada.json` → `ejemplo_forecast.csv`. Contrato probado en
`tests/integration/test_forecast_contract.py`.

**Historia para gráficas (P5):** `pd.read_parquet("data/processed/forecasting/series.parquet")` filtrado por `route_id` y
`fecha <= origin_date`; la columna `pasajeros` tiene NaN en días desconocidos (no graficar como cero).

**Paso del mock de P5 a la función real** (rama `p5-app-web`, `transport_ai/common/mocks.py`):

| Mock P5 | Real P1 |
|---|---|
| `ROUTES` con ids `BOG-MED`, `BOG-CAL`… (no existen en los datos) | `rutas_disponibles()["route_id"]` (`"50001-11001"`…) |
| columnas `point_forecast`, `quantile_forecast` | `point`, `upper_quantile` (nombres de la guía §2.2): `fc.rename(columns={"point": "point_forecast", "upper_quantile": "quantile_forecast"})` si se quiere conservar la UI |
| fecha por defecto 2026-11-01 | entre `origin_min` y `origin_max` del catálogo (el dataset llega a 2023-12-31) |
| cuantiles `[0.50, 0.75, 0.90, 0.95]` | `[0.75, 0.80, 0.85, 0.90, 0.95]` |
| `historical_demand()` sintético | `series.parquet` (arriba) |
| `is_mock` | no existe: la salida real es real |

**Dependencias y archivos necesarios** (versionados; sin `data/raw/`):
`requirements-p1.txt` (torch, numpy, pandas, pyarrow, scikit-learn, pyyaml, python-dateutil, joblib) ·
`artifacts/forecasting/{metadata.json, mlp.pt, gru.pt, baselines.joblib}` ·
`data/processed/forecasting/series.parquet` · `transport_ai/common/paths.py` (rutas del repo).
Al fusionar con `p5-app-web` hay conflicto en `transport_ai/common/__init__.py`: P1 no importa desde ese
`__init__` (usa `common.paths` y `common.seeds` directamente), así que puede conservarse la versión de P5 siempre
que se mantengan los archivos `paths.py` y `seeds.py`.

## Ejemplo mínimo de integración (P2 / P5)

```python
import pandas as pd
from transport_ai.forecasting import forecast, rutas_disponibles

rutas = rutas_disponibles()
fila = rutas.iloc[0]                               # o la ruta elegida en un selector
try:
    fc = forecast(fila["route_id"], fila["origin_max"], horizon=30, quantile=0.90)
except FileNotFoundError:                          # artefactos ausentes (clon sin artifacts/forecasting)
    raise SystemExit("Falta artifacts/forecasting: ver README de M1")
except ValueError as e:                            # ruta no modelada, fecha fuera de rango, cuantil u horizonte inválidos
    raise SystemExit(f"Entrada inválida: {e}")

base = fc[["date", "route_id", "point"]]           # escenario base
plan = fc[["date", "route_id", "upper_quantile"]]  # escenario conservador (P90) para flota/conductores
print(fc[["date", "point", "upper_quantile"]].round(0).head())
```

**Cómo interpretar P90.** `upper_quantile` con `quantile=0.90` es el nivel de demanda que, según el modelo, no debería
superarse en ~9 de cada 10 días. Es unilateral (solo acota por arriba) y no es un intervalo de confianza del 90 %.
Dimensionar con P90 reduce los pasajeros sin atender a cambio de más vehículos-día sobrantes; esa decisión de costo es
de P2. La cobertura empírica medida en test está en `reports/tables/m1_metrics.csv` (`cobertura90`).

**Errores.** Se usan excepciones estándar de Python, sin clases propias:

| Situación | Excepción | Qué hacer |
|---|---|---|
| ruta inexistente o no modelada | `ValueError("Ruta ... no modelada. Ver rutas_disponibles()")` | ofrecer solo `rutas_disponibles()["route_id"]` |
| `origin_date` antes de `origin_min` (historia insuficiente) o después de `origin_max` (sin datos) | `ValueError("origin_date debe estar entre ...")` | limitar el selector de fecha a ese rango |
| `horizon` fuera de 1..30 | `ValueError` | — |
| `quantile` fuera de 0.75..0.95 | `ValueError` | ofrecer 0.75, 0.80, 0.85, 0.90, 0.95 |
| `model` desconocido | `ValueError` | `None`, `mlp`, `gru`, `ridge`, `naive` |
| faltan `artifacts/forecasting/*` o `series.parquet` | `FileNotFoundError` | revisar el clon o ejecutar el entrenamiento |

## Acuerdos P1 ↔ P2 (propuestos por P1 el 2026-11-28 tras revisar `origin/p2-operaciones`; P2 sin respuesta)
Revisado: `README_P2.md`, `configs/evaluation.yaml`, `transport_ai/forecasting/{rolling_origin,evaluation,mock}.py` de la rama
de P2 (commit `9155a20`). **No se modificó nada de P2.** Su adaptador `adapter_from_p1_forecast()` ya usa la firma real de
`forecast()` y renombra `upper_quantile` a `upper_q90`: la interfaz es compatible sin cambios.

| Tema | Decisión | Qué hace cada uno |
|---|---|---|
| Ruta | dirigida `ORIGEN-DESTINO` (DIVIPOLA); el regreso es otra serie | P2 ya lo modela así (máximo ida/regreso en flota) |
| Entrega de pronósticos | `experiments/m1/rolling_forecasts.parquet` con las columnas de P2 (`origin_date, date, horizon, route_id, model, y_true, point, upper_q90`) + `split` (`val`/`test`); 4 modelos (`naive, ridge, mlp, gru`), orígenes diarios, semilla de despliegue | P1 lo genera en `--mode report`. P2 lo pasa a `--forecast-path` (puede quedarse con un origen cada 10 días si quiere `step_days: 10`) |
| Serie para MASE | `data/processed/forecasting/series.parquet` con `date_col="fecha"`, `y_col="pasajeros"` (NaN = desconocido) | P2 ya admite nombres de columna en `rolling_origin_forecast` y `compute_mase_scales` |
| Particiones | train = objetivos 2021-07-01..2022-12-31, val = 2023-01-01..2023-06-30, test = 2023-07-01..2023-12-31 | P2 debe reemplazar sus fechas de simulación en `configs/evaluation.yaml` (`train_end: 2022-12-31`, `val_end: 2023-06-30`, `test_end: 2023-12-31`, `data_scope: REAL`) |
| "Mejor red" y "mejor referencia" (por validación, no test) | **MLP** (MASE val medio 0,974 frente a 1,022 de la GRU) y **Ridge** (1,059 frente a 1,331 del ingenuo) | P2 usa `--nn-model mlp --baseline-model ridge` |
| P90 | redes: cabeza cuantílica con pinball; referencias: cuantiles de residuos de validación. Cobertura test: MLP 0,888, Ridge 0,919 | P2 evalúa el valor del pronóstico con `point` y `upper_q90`; puede comparar con el P90 de Ridge |
| Reentrenamiento | pesos fijos en val/test; en cada origen solo se actualiza la ventana | `refit_every_origins` de P2 queda como informativo |
| Pérdida de conteos | Poisson rechazada empíricamente por la sobredispersión (var/media ≈ 48); se eligió MAE en validación | P2 conserva la derivación Poisson/NegBin en `docs/m1_math.md`; P1 aporta la evidencia (H9 del EDA y `search.csv`) |
| Temporada alta | P1: fin de año 15 dic-12 ene, vacaciones 15 jun-15 jul, Semana Santa por año (Pascua), festivos de la Ley 51/1983 | P2 debe alinear `high_season_recurring` (hoy 12-15..01-10 y 06-20..07-15) y añadir Semana Santa 2023 (2-9 abr) |
| Archivo `evaluation.py` | la guía lo asigna a P2. P1 renombró el suyo a `metricas.py` para evitar el conflicto al fusionar | evaluación oficial de M1 = P2. Su MASE usa la historia hasta cada origen; el de P1, el periodo de entrenamiento: las cifras pueden diferir un poco |
| `transport_ai/common/__init__.py` | conflicto con la rama de P5 (ver arriba) | conservar la versión de P5 y los archivos `paths.py` y `seeds.py` |
