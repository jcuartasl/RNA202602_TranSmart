# Módulo M1 — parte P2 (evaluación temporal, cuantiles, planeación operativa)

```bash
pip install -r requirements_p2.txt
# Ambos modos usan los datos REALES de P1 (data/processed/forecasting/series.parquet y
# experiments/m1/rolling_forecasts.parquet; requiere pyarrow). No reentrenan nada.
python -m transport_ai.operations.cli --mode demo          # salida aislada en reports/m1_ops/demo/
python -m transport_ai.operations.cli --mode demo --quantile 0 --occupancy 0.75   # recalcula sin reentrenar
python -m transport_ai.operations.cli --mode full          # salida aislada en reports/m1_ops/full/
python -m transport_ai.operations.cli --mode full --nn-model mlp --baseline-model ridge   # por defecto se eligen con VALIDACION
python -m transport_ai.operations.cli --mode demo --mock   # SOLO pruebas sin artefactos: datos simulados
python -m pytest tests/unit tests/integration -q
python -m streamlit run app/streamlit_app.py               # app: M1 (real), M3 (real); M2 pendiente
```
Servicio unico (CLI y app): `transport_ai.operations.service.plan_route(route_id, origin_date, quantile, occupancy_target=...)`
llama a `forecast()` de P1 por cada sentido del circuito y recalcula flota/conductores (cualquier cuantil 0.75-0.95).
El CLI calcula calibración, negocio y punto de equilibrio para P90 y también P95 cuando P1 exporta `upper_q95` en los mismos orígenes; `--quantile 0.95` requiere esa columna para el plan de despliegue. `m1_newsvendor_tau_by_circuit.csv` informa tau* por circuito. El MASE principal usa denominador fijo del entrenamiento y media macro por ruta (`ALL_MACRO`), como P1.
La configuración actual etiqueta los resultados como `SUPUESTO_DOCUMENTADO`: costos, jornada y ciclos son supuestos. Los topes de disponibilidad no se inventan; quedan sin especificar. Los 14 circuitos restantes se definieron a partir de las rutas seleccionadas por P1 y distancias viales de Google Maps; ciclo = ida y regreso de igual distancia / 45 km/h + 1 h total de terminales. Las distancias, tiempos de consulta y supuestos quedan en `data/processed/forecasting/p2_route_cycles.csv`. Los tres circuitos bidireccionales ya definidos conservan sus ciclos previos. Los valores son escenarios ilustrativos; el fallback global de 4 h queda solo para rutas no declaradas.

| Archivo | Contenido |
|---|---|
| `configs/operations.yaml`, `configs/evaluation.yaml` | parámetros con unidad/fuente/fecha; cortes, temporadas altas |
| `transport_ai/forecasting/rolling_origin.py` | origen rodante sin fuga, arnés, adaptador a `forecast()` de P1 |
| `transport_ai/forecasting/evaluation.py`, `losses.py` | MAE/RMSE/MASE, pinball, cobertura, desgloses, dispersión |
| `transport_ai/forecasting/mock.py` | series/pronósticos simulados, SOLO para pruebas (`--mock`) |
| `transport_ai/operations/{real_data,service}.py` | adaptadores a los artefactos reales de P1 y servicio único pronóstico → plan |
| `transport_ai/operations/{config,calculator,scenarios,costs,cli}.py` | `plan_operations`, ±10 %, influencia, temporada alta, flota, valor del pronóstico |
| `transport_ai/forecasting/figures_m1.py` | 6 figuras regenerables |
| `docs/m1_math.md`, `docs/legal_basis_m1.md`, `reports/hallucination_log.md` | derivaciones, base legal documentada, bitácora |

**Contrato con P1:** DataFrame largo `origin_date, date, horizon, route_id, model, y_true, point, upper_q90` (+ `split`); la serie real trae `fecha, pasajeros` y `operations/real_data.py` la normaliza a `date, route_id, y` (NaN = día sin registro). `configs/operations.yaml` usa los `route_id` DIVIPOLA reales (`50001-11001`...).
**Importante:** elegir "mejor red/mejor referencia" con **validación**, no con test.

