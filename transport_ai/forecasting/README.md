# M1 — Pronóstico de demanda (P1)

Pronóstico a 30 días de pasajeros/día por ruta dirigida (origen → destino) con dos referencias
(ingenuo estacional, Ridge) y dos redes (MLP, GRU), todas con cuantiles P75–P95.

## Uso para P2 / P5

```python
from transport_ai.forecasting import forecast, rutas_disponibles
fc = forecast("50001-11001", "2023-12-31", horizon=30, quantile=0.90)   # date, route_id, point, upper_quantile, ...
```
Contrato completo, errores, interpretación de P90 y paso desde el mock de P5: **[INTEGRACION.md](INTEGRACION.md)**.

## Comandos

```bash
python -m pip install -r requirements-p1.txt
python -m transport_ai.forecasting.cli --mode demo        # < 2 min: inferencia + re-evaluación del artefacto + mini-entrenamiento real
python -m transport_ai.forecasting.cli --mode forecast --route 50001-11001 --origin 2023-12-31 --quantile 0.9
python -m transport_ai.forecasting.cli --mode full        # todo (horas en CPU); requiere data/raw/operacion_pasajeros.csv
python -m transport_ai.forecasting.cli --mode report      # tablas, figuras y metadata desde resultados guardados
python -m transport_ai.forecasting.cli --mode demo --set features.window=28 train.lr=0.003   # cambios sin tocar código
python -m pytest tests/unit/test_forecasting.py tests/integration -q
```

Etapas sueltas: `data` (crudo → series), `eda`, `search`, `seeds`, `report`.
El crudo (2,6 GB, recurso `eh75-8ah6` de datos.gov.co) y DIVIPOLA (`gdxc-w37w`) van en `data/raw/` (no versionado).

## Decisiones metodológicas

| Decisión | Elección | Razón |
|---|---|---|
| Objetivo | pasajeros/día con `TIPO_DESPACHO = ORIGEN` | pasajeros que salen del origen de la ruta; `TRANSITO` repetiría viajeros en terminales intermedias |
| Ruta | dirigida `ORIGEN-DESTINO`, municipios DIVIPOLA | el regreso tiene otro patrón (ver H2 en el EDA) |
| Periodo | 2021-01-01 .. 2023-12-31 | el portal declara datos desde 2021 y 2024 está casi vacío en la fuente (sin continuidad después de 2023); 0 días sin reporte nacional en 2021-23. 2023 se completó desde la API y se verificó contra el portal (`CORRECCION_DATASET.md`) |
| Faltantes | NaN + máscara, nunca 0 | día sin registro o cero con despachos > 0 = desconocido; pérdida y métricas lo ignoran |
| Duplicados exactos (19,6 %) | se conservan | tasa estable entre meses y decreciente con pasajeros: despachos distintos que comparten clave, no doble carga (inferencia; el archivo no trae empresa ni vehículo) |
| Rutas | 20 de mayor volumen entre 175 aptas (cobertura ≥ 98 %, hueco ≤ 3 d, ≥ 100 pax/día) | modelo global con one-hot de ruta: los efectos de calendario cambian de signo por ruta |
| Particiones | por fecha de los días objetivo: train 2021-07..2022-12, val 2023-S1, test 2023-S2 | ninguna ventana cruza particiones; test contiene julio y diciembre (temporada alta); 2021-S1 (confinamiento, paro) queda fuera como objetivo |
| Orígenes | diarios (rolling origin) en val y test, idénticos para los 4 modelos | pesos fijos; en cada origen solo se actualiza la ventana de entrada |
| Exógenas | solo calendario (Ley 51 de 1983, Semana Santa, temporadas) | se conocen antes del origen: sin fuga en los 30 días futuros |
| Multi-horizonte | multi-salida directa (30) | no realimenta predicciones; la ventana termina en `origin_date` (test de fuga) |
| Escala | media de entrenamiento por ruta | comparable entre rutas, sin usar val/test |
| Pérdida | MAE o Poisson (hiperparámetro) + pinball P75..P95 | sobredispersión fuerte (var/media ≈ 48): Poisson pura es inadecuada; se compara empíricamente |
| Cuantiles redes | cabeza monotónica `punto + Σ softplus` | P75 ≤ … ≤ P95 y ≥ punto por construcción |
| Cuantiles referencias | residuos de validación por horizonte | calibración conformal; su cobertura en val es optimista por construcción, se compara en test |
| Selección | MASE de validación; test solo al final | métrica primaria declarada: MASE (m = 7, denominador de entrenamiento), media simple entre rutas |
| Semillas | 30 por red (42..71), despliegue = 42 fijada antes de test | se reporta media, desviación, mejor y peor |

## Resultados (test 2023-S2, datos verificados contra el portal)

| Modelo | MASE test | Pinball90 | Cobertura90 | Parámetros |
|---|---|---|---|---|
| Ingenuo estacional | 1,210 | 98,5 | 0,905 | 0 |
| Ridge | 0,912 | 72,7 | 0,919 | 40 110 |
| **MLP**, 30 semillas | **0,856 ± 0,019** | **60,9 ± 0,9** | 0,888 ± 0,015 | 862 132 |
| GRU, 30 semillas | 0,922 ± 0,018 | 66,4 ± 1,7 | 0,851 ± 0,022 | 46 772 |

Modelo desplegado: MLP, semilla 42 (elegido con el MASE medio de validación). El MLP mejora a Ridge en 29 de 30 semillas;
la GRU no. El P90 de las redes está algo por debajo del 90 % nominal y Ridge es mejor en temporada alta. Discusión completa
en `reports/blog_p1_borrador.md`; tablas en `reports/tables/m1_*.csv`, figuras en `reports/figures/m1_0*.png`.
EDA (solo ≤ 2022): `reports/tables/m1_hipotesis.csv`.

## Archivos

`data.py` crudo → series y auditoría · `features.py` calendario y ventanas · `baselines.py` ingenuo y Ridge ·
`models.py` MLP/GRU y pérdida · `train.py` búsqueda y semillas · `metricas.py` métricas internas de P1 (la evaluación oficial M1 es `evaluation.py` de P2) ·
`infer.py` contrato · `eda.py` hipótesis · `reporte.py` tablas, figuras, metadata, demo · `cli.py`.

## Limitaciones
- La demanda observada son pasajeros despachados: no mide quien no encontró cupo ni quien sube en carretera.
- Pesos fijos durante el test (no se simula reentrenamiento mensual).
- No hay datos de 2024: el pronóstico operativo más reciente parte de 2023-12-31.
- Calendario escolar (vacaciones de mitad de año) aproximado como 15 jun–15 jul.
