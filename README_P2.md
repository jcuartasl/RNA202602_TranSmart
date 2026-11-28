# Módulo M1 — parte P2 (evaluación temporal, cuantiles, planeación operativa)

```bash
pip install -r requirements_p2.txt
python -m transport_ai.operations.cli --mode demo          # ~7 s, datos SIMULADOS, salida en reports/demo/
python -m transport_ai.operations.cli --mode demo --quantile 0 --occupancy 0.75   # recalcula sin reentrenar
python -m transport_ai.operations.cli --mode full --series-path data/processed/forecasting/series.parquet \
   --forecast-path experiments/m1/rolling_forecasts.parquet --nn-model <red_validacion> --baseline-model <ref_validacion>
python -m pytest tests/unit -q
```
Modo `full` falla con mensaje claro si hay `null` críticos en `configs/operations.yaml` (salvo `--allow-illustrative`, que marca todo `ILUSTRATIVO`).

| Archivo | Contenido |
|---|---|
| `configs/operations.yaml`, `configs/evaluation.yaml` | parámetros con unidad/fuente/fecha; cortes, temporadas altas |
| `transport_ai/forecasting/rolling_origin.py` | origen rodante sin fuga, arnés, adaptador a `forecast()` de P1 |
| `transport_ai/forecasting/evaluation.py`, `losses.py` | MAE/RMSE/MASE, pinball, cobertura, desgloses, dispersión |
| `transport_ai/forecasting/mock.py` | series/pronósticos simulados (`scenario=demo`) |
| `transport_ai/operations/{config,calculator,scenarios,costs,cli}.py` | `plan_operations`, ±10 %, influencia, temporada alta, flota, valor del pronóstico |
| `transport_ai/forecasting/figures_m1.py` | 6 figuras regenerables |
| `docs/m1_math.md`, `docs/legal_basis_m1.md`, `reports/hallucination_log.md` | derivaciones, base legal (sin verificar), bitácora |

**Contrato con P1:** DataFrame largo `origin_date, date, horizon, route_id, model, y_true, point, upper_q90`; `series` con `date, route_id, y` (NaN = día sin registro).
**Importante:** elegir "mejor red/mejor referencia" con **validación**, no con test.
