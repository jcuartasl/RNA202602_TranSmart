# Documentación completa del Módulo de Pronóstico — Demanda a 30 días

> **Versión:** 2026-11-30 · **Estado:** Resultados finales reproducibles · **Autor:** Juan David Robayo
> **Horas asignadas en la guía de distribución:** 42 h

---

## 1. Contexto y qué construimos

Este módulo resuelve el **pronóstico de demanda de pasajeros** para una operación intermunicipal. El caso de uso es concreto: cada noche, la planeadora decide cuántos despachos, vehículos y conductores asignar a cada ruta durante los **30 días siguientes**. Si se queda corta, pasajeros se quedan en la terminal; si se pasa, vehículos y conductores quedan ociosos.

Lo que entrega el módulo es una función estable y versionada:

```python
forecast(route_id: str, origin_date: str, horizon: int = 30, quantile: float = 0.90) -> pd.DataFrame
```

Que devuelve, para cada uno de los 30 días, la **demanda esperada (punto)** y el **cuantil P90** (un nivel que la demanda no debería superar en ~9 de cada 10 días). El motor operativo toma esa salida y la convierte en flota y conductores; la aplicación la expone en la interfaz final.

---

## 2. Datos: de la fuente cruda a la serie limpia

### 2.1 Fuente oficial

- **Recurso:** `eh75-8ah6` en datos.gov.co — *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera*, Superintendencia de Transporte, licencia CC BY-SA 4.0.
- **Municipios:** DIVIPOLA DANE (`gdxc-w37w`), 1 856 rutas en el periodo.
- **Archivo crudo:** 34.3 M filas, 10 columnas (2021-2023 completo; SHA-256 en `data/manifests/forecast_manifest.json`).

### 2.2 El diccionario no coincide con los datos (y lo documentamos)

El diccionario oficial tiene **seis discrepancias** con el CSV real. Las principales:

| Diccionario dice | Realidad en el CSV |
|------------------|-------------------|
| `fecha_despacho` | `FECHA_DESPACHO` (formato `MM/DD/YYYY`, no `DD/MM/YYYY`) |
| `origen_divipola` | `MUNICIPIO_ORIGEN_RUTA` |
| `pasajeros_abordados` | `PASAJEROS` |
| `vehiculos_despachados` | `DESPACHOS` |
| `empresa_transportadora` | **No existe** |
| Destino = "código del departamento" | Contiene **códigos de municipio** |

Todo está documentado en `data/processed/forecasting/DICCIONARIO.md`.

### 2.3 Variable objetivo y decisiones de limpieza

- **Objetivo:** pasajeros/día por **ruta dirigida** (`ORIGEN-DESTINO`) con `TIPO_DESPACHO = ORIGEN`. El regreso (`DESTINO-ORIGEN`) es otra serie independiente.
- **Días sin registro ≠ cero:** quedan como `NaN`, se enmascaran en la pérdida y en las métricas, y la red recibe una **máscara de observación**.
- **Cero pasajeros con despachos > 0:** desconocido (hubo operación, no se registraron pasajeros).
- **Duplicados exactos (19,7 %):** se **conservan**. Su tasa es estable entre meses (17-23 %), cae con el volumen (37 % con 0 pax, 4 % con 20-80) y coincide con conteos del portal en 2021-2022. El patrón sugiere despachos distintos que comparten clave hora × clase × terminal (el archivo no trae empresa ni vehículo). Es una inferencia, no una certificación.
- **Atípicos** (fuera de [0,2; 5] × mediana móvil 28 días): se marcan y se conservan; se guarda la serie sin limpiar para análisis de sensibilidad.

### 2.4 El hallazgo crítico: descarga truncada de 2023 (y cómo lo corregimos)

Al contrastar la primera descarga con la **API del portal**, 2021-2022 coincidían (< 0,1 %), pero **en 2023 faltaba el 13,4 % de las filas y de los pasajeros, de forma uniforme en las 51 terminales y los 12 meses**. Eso creaba un escalón artificial del −13 % justo en la frontera entre entrenamiento y validación.

**Corrección:** se reemplazó 2023 por el año completo bajado de la API oficial (12.3 M filas, idéntico al conteo del portal). Verificación final contra el portal: 2021 0,00 %, 2022 0,04 % (4 791 filas, en entrenamiento) y 2023 0,00 % de faltante. Evidencia en `cobertura_vs_portal.csv`, `conteo_portal_por_anio.json` y `CORRECCION_DATASET.md`.

**Lección:** verificar conteos contra la fuente **antes** de modelar; las métricas con el archivo truncado eran optimistas en validación y test.

### 2.5 Selección de rutas

De 1 856 rutas, **175 son aptas** (≥ 98 % días válidos, ningún hueco > 3 días, ≥ 100 pax/día media). Se modelan las **20 de mayor volumen** con un **único modelo global** (codificación one-hot de ruta), que aprende interacciones ruta × calendario en vez de promediarlas.

---

## 3. EDA: hipótesis formuladas ANTES de medir

Siguiendo la guía metodológica (§13), las 9 hipótesis se escribieron **antes** de ver los números y se contrastaron **solo con 2021-2022** (nada de validación ni test). Para cada ruta se ajustó por MCO:

```
log(pasajeros) ~ día de semana + festivo + víspera + Semana Santa + fin de año + vacaciones mitad + tendencia
```

Una hipótesis se confirma si el efecto mediano va en la dirección esperada en **≥ 2/3 de las rutas**.

| Hipótesis | Efecto mediano | Rutas en dirección | Resultado |
|-----------|----------------|--------------------|-----------|
| H1: Viernes/domingo > martes/miércoles | +6,8 % | 12/20 | ❌ no confirmada |
| H2: Festivo aumenta la demanda | −20,9 % | 5/20 | ❌ no confirmada |
| H3: Víspera de festivo aumenta | +2,7 % | 12/20 | ❌ no confirmada |
| H4: Semana Santa aumenta | +15,1 % | 17/20 | ✅ confirmada |
| H5: Fin de año aumenta | +9,6 % | 18/20 | ✅ confirmada |
| H6: Vacaciones mitad aumentan | +0,6 % | 10/20 | ❌ no confirmada |
| H7: Recuperación pospandemia (2022 vs 2021-S1) | +82,3 % | 20/20 | ✅ confirmada |
| H8: Tendencia 2021-S2 → 2022-S2 | +29,3 % | 19/20 | ✅ confirmada |
| H9: Sobredispersión (var/residuo / media) | ≈ 48× | 20/20 | ✅ confirmada |

**Hallazgo principal:** los efectos de calendario **cambian de signo según el tipo de ruta** (Figura 9 del primer hito). En rutas hacia Bogotá el festivo es día de retorno y **sube** la demanda (Girardot→Bogotá +29 %, Villavicencio→Bogotá +26 %). En rutas pendulares regionales **baja** (Duitama→Sogamoso −47 %, Medellín→Rionegro −24 %). Por eso no se confirman H1-H3 en agregado y por eso se eligió **modelo global con codificación de ruta**.

La descomposición semanal y anual de Villavicencio→Bogotá está en la Figura 2 del primer hito. Tablas: `reports/tables/m1_hipotesis.csv` y `m1_efectos_por_ruta.csv`.

---

## 4. Modelos: cuatro familias, mismas entradas, mismo contrato

Todos comparten:
- **Escalado:** cada serie se divide por su media de entrenamiento.
- **Particiones por fecha de los días objetivo** (no por origen): entrenamiento objetivos 2021-07 a 2022-12 (2021-S1 fuera por confinamientos/paro), validación 2023-S1, test 2023-S2 (incluye julio y diciembre).
- **Orígenes diarios** (rolling origin): en val/test se pronostica desde cada día; los pesos se mantienen fijos y solo se actualiza la ventana de entrada.
- **Entrada común (ventana W × 16):** demanda escalada + máscara de observación + 14 variables de calendario (pasado y futuro) + one-hot ruta (20).

### 4.1 Ingenuo estacional (referencia dura)
```
ŷ(t₀+h) = y(t₀ + h − 7·⌈h/7⌉)
```
El mismo día de la semana más reciente. Sin hiperparámetros.

### 4.2 Ridge (referencia lineal fuerte)
Regresión lineal **multi-salida** (30 días × 2 cuantiles: punto + P90) sobre exactamente las mismas entradas que el MLP. El P90 se calibra con **cuantiles de residuos de validación** (no heurístico). Hiperparámetro: `α` (regularización L2).

### 4.3 MLP (red feed-forward)
Entrada aplanada (W×16 → vector) → capas densas ReLU + Dropout → cabeza **30 × 6 salidas** (punto + 5 cuantiles P75..P95).

### 4.4 GRU (red recurrente)
Codificador GRU lee la ventana día a día; su **último estado hₜ** se concatena con calendario futuro (30×F) + ruta → cabeza densa → **30 × 6 salidas**.

### 4.5 Cabeza de cuantiles **monótona por construcción** (clave en ambas redes)

Para cada día *h*, la red produce 6 logits `o_h0..o_h5`. La transformación es:

```
λ_h      = softplus(o_h0)                          # punto ≥ 0
q_h,k    = λ_h + Σ_{j≤k} softplus(o_hj)            # P75 ≤ P80 ≤ P85 ≤ P90 ≤ P95
```

Así **los cuantiles no pueden cruzarse** y todos son ≥ al punto **por construcción** (Cho et al., 2014). Un test unitario lo verifica (`test_redes_salida_no_negativa_y_cuantiles_monotonos`).

### 4.6 Sin fuga temporal (verificado en tests)

- La ventana **termina en la fecha de corte**; un test unitario verifica que alterar el futuro no cambia la entrada (`test_ventana_nunca_usa_futuro`).
- Particiones por **fecha de los días objetivo**: ningún objetivo cruza el corte (`test_origenes_no_cruzan_particiones`).
- MASE con denominador calculado sobre la **serie de entrenamiento de cada ruta** (`test_mase_serie_constante_no_definido`, `metricas.denominador_mase`).

---

## 5. Función de pérdida: conteos y cuantiles

La demanda es un **conteo**. Bajo Poisson con tasa λ, la log-verosimilitud negativa es `λ − y log λ` (el `log y!` no depende de λ). Pero el EDA muestra **sobredispersión fuerte** (H9: varianza ≈ 48× media), lo que viola Poisson (varianza = media).

Por eso la **pérdida puntual se trató como hiperparámetro**: **MAE** (estima la mediana condicional, robusto ante colas) frente a **Poisson NLL**. **En las dos redes ganó MAE en validación.**

Para el cuantil τ, la pérdida **pinball**:
```
ρ_τ(u) = τ·max(u, 0) + (1−τ)·max(−u, 0),  u = y − q
```
Es la log-verosimilitud negativa de una Laplace asimétrica; su minimizador es el cuantil τ condicional (Koenker y Bassett, 1978).

**Pérdida total:** suma del término puntual (MAE) + pinball de τ ∈ {0.75, 0.80, 0.85, 0.90, 0.95}, promediadas sobre días observados (la máscara ignora NaN).

---

## 6. Búsqueda de hiperparámetros y entrenamiento

- **Búsqueda aleatoria sin reemplazo** sobre grilla declarada en `configs/forecast.yaml` (Bergstra y Bengio, 2012).
- **Una semilla por configuración**, AdamW, **parada temprana** sobre pérdida de validación, selección por **MASE de validación** (test **no** se usó para elegir).
- **Hardware:** CPU 4 núcleos, sin GPU.

| Familia | Configs probadas | Tiempo medido | Mejor MASE val | Configuración elegida | Parámetros |
|---------|------------------|---------------|----------------|----------------------|------------|
| Ridge   | 8                | 5 s           | 1,059          | α = 100, ventana 56  | 40 k       |
| MLP     | 16               | 563 s         | 0,992          | ventana 56, [512,256], dropout 0.1, lr 1e-3, MAE | 862 k |
| GRU     | 12               | 1 600 s       | 0,987          | ventana 56, 32 u, 1 capa, dropout 0.1, lr 3e-3, MAE | 47 k |

---

## 7. Evaluación rigurosa: 30 semillas por red (60 entrenamientos totales)

La variabilidad entre semillas **no es ruido**: es parte del resultado. Se entrena **30 veces cada arquitectura** (configuración congelada, semillas 1..30) y se reporta la distribución completa.

**Métricas (declaradas de antemano):**
- **MASE** (principal): estacionalidad m=7, denominador = media simple entre rutas de la serie de entrenamiento.
- MAE, RMSE (pasajeros/día).
- **Pinball P90** y **Cobertura P90** = fracción de días con y ≤ P90 (Hyndman y Koehler, 2006).
- **Segmentos de horizonte:** 1-7, 8-14, 15-30 días.
- **Temporada:** alta (festivos, vísperas, SS, fin de año, vacaciones mitad) vs normal.
- **Por ruta:** 20 rutas × 4 modelos.

### 7.1 Resultados en test 2023-S2 (3 100 orígenes × 30 días, mismos para todos)

| Modelo | MASE test | MAE test | Pinball90 test | Cobertura90 test | MASE val | s/entrenamiento |
|--------|-----------|----------|----------------|------------------|----------|-----------------|
| Ingenuo estacional | 1,210 | 359,1 | 98,5 | 0,905 | 1,331 | — |
| Ridge | 0,912 | 268,0 | 72,7 | 0,919 | 1,059 | < 1 |
| **MLP (30 semillas)** | **0,856 ± 0,019** [0,828; 0,920] | 254,2 ± 4,7 | **60,9 ± 0,9** | 0,888 ± 0,015 | 0,974 ± 0,014 | 38 |
| GRU (30 semillas) | 0,922 ± 0,018 [0,897; 0,982] | 266,1 ± 4,1 | 66,4 ± 1,7 | 0,851 ± 0,022 | 1,022 ± 0,022 | 70 |

**MASE por tramo de horizonte** (semilla de despliegue 42; MLP / GRU / Ridge / ingenuo):
- Días 1-7: 0,84 / 0,90 / 0,87 / 1,12
- Días 8-14: 0,86 / 0,89 / 0,90 / 1,21
- Días 15-30: 0,90 / 0,93 / 0,94 / 1,25  (Figura 8 del primer hito)

**Temporada alta vs normal** (semilla 42): en días normales el MLP es el mejor (MASE 0,78 vs 0,84 Ridge), pero **en temporada alta Ridge es el mejor** (1,26 vs 1,32 MLP y 1,37 GRU), y **todos pierden cobertura P90** (0,85-0,86).

### 7.2 Lectura honesta de los resultados

- **El MLP es el único que mejora de forma consistente a la referencia lineal:** −6 % MASE y −16 % pinball P90 frente a Ridge. La peor de sus 30 semillas (0,920) queda apenas por encima de Ridge (0,912); la media y 29 de 30 semillas quedan por debajo.
- **La ventaja no es uniforme por ruta:** con semilla de despliegue, MLP gana a Ridge en 12 de 20 rutas (`m1_metrics_ruta.csv`). Mayores ganancias: Manizales→Chinchiná (0,82 vs 1,04) y Fusagasugá→Bogotá (0,64 vs 0,73). Ridge gana en Villavicencio→Bogotá y Armenia→Pereira. Villavicencio→Bogotá concentra el mayor error: su demanda cae a menos de la mitad entre julio y septiembre de 2023 (Figura 10 del primer hito), un quiebre que ningún modelo basado en calendario anticipa (hipótesis: cierre de la vía al Llano, **no verificada**).
- **Entre semillas, MASE val y MASE test casi no correlacionan** (r = 0,12 en MLP): elegir "la mejor semilla" por validación no sirve; por eso se reporta la distribución completa y se despliega la semilla fijada de antemano (deploy_seed = 42 en config).
- **La GRU no supera a Ridge en MASE** (0,922 vs 0,912; solo 9/30 semillas por debajo), aunque sí mejora pinball P90 en las 30 semillas (66,4 vs 72,7). Con datos corregidos, la búsqueda prefirió GRU pequeña (32 unidades). La memoria recurrente no aporta sobre una ventana de 56 días que el MLP ve completa.
- **El P90 de las redes queda subcalibrado en test** (0,888 MLP, 0,851 GRU). Las referencias, cuyo cuantil se calibra con residuos de validación, cubren 0,905-0,919. Las redes aprenden el cuantil solo en entrenamiento y el error crece en 2023. Una **recalibración conformal con validación** cerraría la brecha; queda como mejora propuesta.
- **Modelo de despliegue:** **MLP**, elegido con el **MASE medio de validación** (0,974 vs 1,022 GRU), **nunca con test**.

Tablas completas en `reports/tables/m1_*.csv`.

---

## 8. Las 10 figuras del primer hito (entregables visuales)

| Figura | Archivo | Qué muestra |
|--------|---------|-------------|
| 1 | `m1_01_series_rutas.png` | Pasajeros/día por ruta (diario + media móvil 7d); sombreado val/test |
| 2 | `m1_02_estacionalidad.png` | Descomposición Villavicencio→Bogotá: tendencia 28d + perfil semanal |
| 3 | `m1_03_arquitecturas.png` | Diagramas MLP y GRU con nº de parámetros (config elegida en val) |
| 4 | `m1_04_curvas_aprendizaje.png` | Train/val loss por época; línea punteada = época restaurada por early stopping |
| 5 | `m1_05_busqueda.png` | Búsqueda aleatoria: cada punto = una config; círculo = elegida |
| 6 | `m1_06_semillas.png` | Boxplots 30 semillas MLP/GRU vs referencias (test) |
| 7 | `m1_07_pronostico_p90.png` | Pronóstico 30 días desde 2023-11-30: punto + banda P90 vs observado |
| 8 | `m1_08_error_horizonte.png` | MASE por día de horizonte 1-30 (semilla de despliegue) |
| 9 | `m1_09_efecto_festivo.png` | Efecto % de un festivo por ruta (azul sube/retorno, naranja baja/pendular) |
| 10 | `m1_10_pronostico_por_ruta.png` | Test 2023-S2 por ruta: observado + punto + banda P90 del modelo desplegado (orígenes cada 30d sin solape) |

Generadas desde `reporte.correr(cfg)` sin reentrenar (artefactos congelados en `artifacts/forecasting/`).

---

## 9. Contrato de inferencia para el motor operativo y la aplicación (estable y versionado)

```python
from transport_ai.forecasting.infer import forecast, metadata

# Pronóstico
df = forecast("50001-11001", "2023-12-31", horizon=30, quantile=0.90)
# Columnas: date, point, upper_quantile, (observed si existe en datos), route_id, model, model_version

# Metadatos del artefacto desplegado
meta = metadata()
# default_model, criterio_default ("menor MASE medio de validación en 30 semillas"),
# val_mase_medio_30_semillas, rutas, scale, levels, horizon, origin_min/max, splits, deploy_seed, catálogo...
```

**Garantías del contrato:**
- **Determinista** dado el artefacto y la semilla de despliegue.
- **Offline:** `git clone + pip install + streamlit run` funciona sin red (datos + modelos en el repo).
- **Validación de entrada:** `infer.py` verifica ruta conocida, fecha ≥ `origin_min`, horizonte ≤ 30, cuantil soportado.
- **Exportación para evaluación operativa:** `reporte.exportar_p2()` genera `rolling_forecasts.parquet` en el contrato de evaluación del motor operativo (columnas `origin_date, date, horizon, route_id, model, y_true, point, upper_q90, split`).

---

## 10. Configuración externa y reproducibilidad

Todo lo configurable vive en **YAMLs** (no en código):

- `configs/forecast.yaml`: datos, features, splits, búsqueda, entrenamiento, semillas, inferencia.
- `configs/operations.yaml`: parámetros operativos con validación estricta y bandera `--allow-illustrative`.
- `configs/evaluation.yaml`: métricas, horizontes, segmentos.

**Validación de config:** un `null` crítico **nunca** se rellena en silencio.
- `allow_illustrative=False` (default) → `ConfigError` con lista de parámetros faltantes.
- `allow_illustrative=True` → usa `illustrative_value` y marca `scenario_label="ILUSTRATIVO"` en toda la salida.

**Reproducibilidad completa:**
```
git clone <repo>
pip install -e .
streamlit run app.py   # o: python -m transport_ai.forecasting.cli --mode demo
```
Datos procesados en `data/processed/forecasting/`, modelos en `artifacts/forecasting/`. **Cero dependencias externas en tiempo de ejecución.**

---

## 11. CLI: dos modos para humanos y para CI

```bash
# Completo: EDA + búsqueda + 30 semillas × 2 redes + figuras + tablas + metadata (~2-3 h en CPU)
python -m transport_ai.forecasting.cli --mode full

# Demo (< 2 min): inferencia con artefactos congelados + re-evaluación en test + mini-entrenamiento 5 épocas (solo demo)
python -m transport_ai.forecasting.cli --mode demo
```

El modo `full` es idempotente: regenera todo desde `experiments/m1` y `artifacts/forecasting` sin reentrenar (salvo el mini-ensayo del demo).

---

## 12. Tests: 109 pasando en 124 s

Cobertura de:
- **Datos:** cargador, diccionario, completado 2023, series, validación de duplicados/atípicos.
- **Features:** calendario colombiano (Ley 51 + Pascua), festivos 2023 exactos, ventanas, orígenes sin fuga.
- **Modelos:** salida no negativa, cuantiles monótonos, GRU/MLP forward, baseline cuantiles no cruzan.
- **Entrenamiento:** pérdida MAE/Poisson/Pinball, early stopping, checkpoint, búsqueda aleatoria.
- **Evaluación:** MASE denominador train-only, cobertura, cruce cuantiles, segmentos horizonte/temporada.
- **Rolling origin:** particiones por objetivo, subconjunto no solapado, ventana nunca usa futuro.
- **Contrato inferencia:** forecast firma, metadata, validación entrada, exportación para evaluación operativa.
- **Operaciones:** calculator, scenarios, costs, config validation, fleet options.

```bash
pytest -q  # 109 passed in 124s
```

---

## 13. Integración: lo que consume el motor operativo

El motor operativo recibe el `DataFrame` de `forecast()` o el `rolling_forecasts.parquet` y aplica su motor:

```
despachos = ceil(demanda / (asientos × ocupación_objetivo))
viajes    = max(despachos_ida, despachos_vuelta, servicio_mínimo)
vueltas   = max(1, floor(horas_operación / ciclo))
vehículos = ceil(viajes / vueltas)
conductores = max( ceil(vehículos/(1-ausentismo)), ceil(horas_servicio / (h_efectivas*(1-ausentismo))) )
```

El motor operativo expone:
- **Escenarios de demanda ±10 %** (`scenarios.demand_scenarios`)
- **Barrido de parámetros y ranking de influencia** (`parameter_sweep`, `influence_ranking`)
- **Curva de escalones por redondeo** (`rounding_step_curve`: por qué −10 % demanda ≠ −10 % flota)
- **Temporada alta: extra vehículos/conductores vs semana normal** (`high_season_extra`)
- **Análisis de opciones de flota** (propia / arrendada / convenio) (`fleet_option_analysis`)
- **Valor del pronóstico (business table):** pasajeros sin atender, vehículos-día sobrantes, costos, cuantil óptimo newsvendor, breakeven ratio (`costs.value_of_forecast`, `costs.newsvendor_tau`, `costs.breakeven_ratio`)

**Contrato de datos:** el motor valida el `forecast_df` (`calculator.validate_forecast_df`): columnas requeridas, point ≥ 0, sin NaN, sin cruce cuantiles, 30 filas por (origen, modelo, ruta), sin fechas duplicadas.

---

## 14. Limitaciones y riesgos conocidos (para que la aplicación y stakeholders decidan)

1. **P90 de redes subcalibrado en test** (0,85-0,89); la temporada alta es el régimen con peor error para todos. Recalibración conformal pendiente.
2. **Demanda censurada por oferta:** se observan pasajeros despachados en terminal de origen; no se ve quien sube en la vía. Si no hay cupo, el pasajero no aparece.
3. **No hay datos continuos después de 2023** (2024 casi vacío en la fuente). El pronóstico operativo más reciente parte del 2023-12-31.
4. **Pesos fijos durante el test:** no se simula reentrenamiento periódico.
5. **Vacaciones de mitad de año** aproximadas como 15 jun-15 jul (supuesto, no calendario oficial).
6. **Explicación de duplicados** es una inferencia; la fuente no la documenta.
7. **20 rutas de alto volumen:** resultados no se extienden automáticamente a rutas pequeñas o intermitentes.

---

## 15. Lecciones aprendidas (para el siguiente ciclo)

| Qué pasó | Qué hicimos | Qué queda |
|----------|-------------|-----------|
| Descarga truncada 2023 (-13 %) pasó desapercibida | Verificar conteos contra API del portal **antes** de modelar; guardar evidencia | Automatizar verificación de integridad en CI |
| Diccionario oficial ≠ CSV real | Documentar cada discrepancia en `DICCIONARIO.md` y usar cabecera real | Script de validación de esquema contra muestra de la API |
| Festivos colombianos mal implementados (Ley 51 + Pascua) | Reescribir `features.festivos()` con test contra 18 festivos 2023 reales | Mantener test de regresión anual |
| Fuga temporal por split por origen (ventana 30d cruza corte) | Particiones por **fecha de los días objetivo**; tests de fuga obligatorios antes de entrenar | Plantilla de test de fuga para cualquier serie temporal |
| "P90" heurístico = punto × 1.24 (alucinación) | Cabeza de cuantiles entrenada con pinball + monótona por construcción; baseline con residuos de val | Recalibración conformal del P90 de redes |
| Elegir "mejor semilla" por validación no generaliza | Reportar distribución completa 30 semillas; desplegar semilla fijada de antemano | Documentar protocolo de selección de semilla de despliegue |
| GRU no justifica complejidad vs MLP | Reportar honestamente: MASE igual, pinball mejor, 2× tiempo, menos parámetros | Explorar arquitecturas con atención o transformers si hay más datos |

---

## 16. Estructura del código (para mantenimiento)

```
transport_ai/forecasting/
├── __init__.py           # exports públicos: forecast, metadata, cli
├── cli.py                # --mode full / --mode demo
├── config.py             # carga y validación configs/forecast.yaml
├── data.py               # cargador, limpieza, completado 2023, series, diccionario
├── features.py           # calendario (Ley 51 + Pascua), variables, ventanas, orígenes
├── baselines.py          # naive + Ridge (cuantiles por residuos val)
├── models.py             # MLP + GRU (ecuaciones en docstrings), cabeza monótona
├── losses.py             # MAE, Poisson/NB NLL, Pinball, índice de dispersión
├── train.py              # búsqueda aleatoria, 30 semillas, checkpoint, early stopping
├── infer.py              # forecast() contrato estable, metadata(), validación entrada
├── evaluation.py         # métricas (MASE train-only), segmentos, cobertura, fix crossing
├── rolling_origin.py     # particiones por objetivo, subconjunto no solapado, fuga tests
├── metricas.py           # métricas internas del primer hito
├── reporte.py            # tablas, 10 figuras, metadata despliegue, export evaluación, demo
├── eda.py                # 9 hipótesis pre-registradas, solo 2021-2022
├── mock.py               # series/modelos sintéticos para desarrollar operación sin pronóstico
└── INTEGRACION.md        # guía de uso para el motor operativo y la aplicación
```

**Común (compartido):**
```
transport_ai/common/
├── paths.py      # rutas FIGURES, TABLES, ARTIFACTS, EXPERIMENTS, ROOT
├── seeds.py      # set_seed, torch/np/random consistentes
├── metrics.py    # MASE, pinball, coverage, denominador train-only
├── serialization.py  # save/load checkpoints, joblib, json
└── logging.py    # setup logging consistente
```

---

## 17. Artefactos entregados (lista de verificación)

- [x] **Modelos entrenados:** `artifacts/forecasting/mlp.pt`, `gru.pt`, `baselines.joblib`
- [x] **Metadata de despliegue:** `artifacts/forecasting/metadata.json` (versión, default_model, criterio, 30 semillas, catálogo rutas, splits, deploy_seed, test_metrics_deploy)
- [x] **Ejemplo de uso:** `ejemplo_forecast.csv` + `ejemplo_entrada.json`
- [x] **10 figuras del primer hito:** `reports/figures/m1_01..10_*.png`
- [x] **Tablas de métricas:** `reports/tables/m1_*.csv` (global, por ruta, segmento, horizonte, temporada, semillas, presupuesto)
- [x] **Export para evaluación operativa:** `experiments/m1/rolling_forecasts.parquet` (contrato evaluación)
- [x] **EDA:** `m1_hipotesis.csv`, `m1_efectos_por_ruta.csv`
- [x] **Blog borrador:** `reports/blog_p1_borrador.md`
- [x] **Cacería de alucinaciones:** `reports/hallucination_log_p1_borrador.md` (5 casos reales documentados con commit, evidencia y corrección)
- [x] **Tests:** 109 passing
- [x] **Configuración:** `configs/forecast.yaml` (fuente única de verdad)

---

## 18. Próximos pasos sugeridos (fuera de alcance de este módulo)

1. **Recalibración conformal del P90** de MLP/GRU con validación (cierra brecha de cobertura 0,89 → 0,90+).
2. **Reentrenamiento periódico simulado** (rolling retrain cada N orígenes) para medir degradación real.
3. **Extensión a rutas pequeñas/intermitentes** (modelos jerárquicos o meta-learning).
4. **Incorporar variables exógenas** (clima, eventos, precio combustible) si hay fuente confiable.
5. **Automatizar verificación de integridad de datos** en CI contra API del portal.

---

## 19. Referencias (verificar DOIs antes de publicar)

- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR, 13*, 281-305.
- Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder. *EMNLP 2014*, 1724-1734. https://doi.org/10.3115/v1/D14-1179
- Congreso de Colombia. (1983). *Ley 51 de 1983*.
- DANE. (2025). *DIVIPOLA - Códigos municipios*. https://www.datos.gov.co/d/gdxc-w37w
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *IJF, 22*(4), 679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33-50. https://doi.org/10.2307/1913643
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Superintendencia de Transporte. (2026). *Operación de pasajeros y despacho de vehículos...*. https://www.datos.gov.co/d/eh75-8ah6

---

*Documento generado como parte de la entrega. Para dudas técnicas, revisar `transport_ai/forecasting/INTEGRACION.md` o abrir issue en el repositorio.*