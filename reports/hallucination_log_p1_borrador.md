# Cacería de la alucinación — borrador P1 (M1, pronóstico de demanda)

Plantilla de la guía §13. Para P5, que consolida en `reports/hallucination_log.md`. Solo casos **reales** y verificables
con Git o con la fuente primaria. Los campos **[COMPLETAR]** los llena P1: no se reconstruyen de memoria.

---
**ID y módulo:** H-P1-1 · M1
**Persona y fecha:** P1 · código generado con IA el 2026-11-27 (commit `a54627a`), detectado el 2026-11-27
**Categoría:** matemáticas / código
1) Prompt literal: **[COMPLETAR: prompt usado para generar `transport_ai/forecasting/` en `a54627a`]**
2) Fragmento exacto (`git show a54627a:transport_ai/forecasting/baselines.py`, líneas 67-70; `train.py`, línea 173):
   `# Para baseline no hay modelo probabilístico: usar punto + buffer heurístico` ·
   `quantile_factor = 1.0 + (quantile - 0.50) * 0.6` · `quantile = point * quantile_factor` ·
   `# Aquí usamos pérdida puntual; P90 se estima en inferencia con factor heurístico.`
3) Señal: el "P90" era siempre el punto × 1,24. No dependía de los datos, de la ruta ni del horizonte, y el código lo
   presentaba como cuantil.
4) Evidencia: un cuantil τ minimiza la pérdida pinball ρ_τ(y − q) (Koenker y Bassett, 1978); un múltiplo fijo del punto no
   tiene esa propiedad. Su cobertura dependería por completo de la dispersión de cada ruta.
5) Corrección: cabeza de cuantiles entrenada con pinball (`models.salida`, `models.perdida`) y, en las referencias, cuantiles
   de residuos de validación (`baselines.offsets_cuantiles`). La cobertura P90 se mide en test (`reports/tables/m1_metrics.csv`).
   Tests: `test_redes_salida_no_negativa_y_cuantiles_monotonos`, `test_cuantiles_baseline_no_cruzan`.
6) Lección: exigir que todo cuantil salga de una pérdida o de una distribución estimada, y medir su cobertura antes de usarlo.

---
**ID y módulo:** H-P1-2 · M1
**Persona y fecha:** P1 · commit `a54627a` (2026-11-27), detectado el 2026-11-27
**Categoría:** datos del mundo real
1) Prompt literal: **[COMPLETAR]**
2) Fragmento exacto (`data.py`, líneas 18-24; `configs/forecast.yaml`, líneas 7 y 65):
   columnas esperadas `"fecha_despacho"`, `"origen_divipola"`, `"pasajeros_abordados"`, `"vehiculos_despachados"`,
   `"empresa_transportadora"`; `source_url: "https://www.datos.gov.co/resource/xxxx-xxxx.csv"  # TODO: URL exacta`;
   `train_end: "2024-12-31"`.
3) Señal: el cargador fallaba con el CSV real, la URL era un marcador de posición y las particiones usaban 2024-2025 sin
   haber mirado los datos.
4) Evidencia: la cabecera real del recurso `eh75-8ah6` es `TERMINAL, CLASE_VEHICULO, NIVEL_SERVICIO, MUNICIPIO_ORIGEN_RUTA,
   MUNICIPIO_DESTINO_RUTA, FECHA_DESPACHO, HORA_DESPACHO, TIPO_DESPACHO, DESPACHOS, PASAJEROS`. No existe ninguna columna
   de empresa ni de vehículos. El conteo por año de la API del portal da 106 498 filas en 2024 frente a ~12 M en 2022-2023
   (`data/processed/forecasting/conteo_portal_por_anio.json`).
5) Corrección: `data.COLS` con la cabecera real, recurso y licencia documentados (`DICCIONARIO.md`) y particiones en
   2021-2023 (`configs/forecast.yaml`).
6) Lección: leer la cabecera y contar filas por año en la fuente antes de escribir el cargador o fijar particiones.

---
**ID y módulo:** H-P1-3 · M1
**Persona y fecha:** P1 · commit `a54627a` (2026-11-27), detectado el 2026-11-27
**Categoría:** datos del mundo real / conceptos (norma colombiana)
1) Prompt literal: **[COMPLETAR]**
2) Fragmento exacto (`features.py`, líneas 18-34 y 105-108): `FESTIVOS_FIJOS` incluye `(1, 6): "Reyes Magos"` y
   `(3, 19): "San José"` como fechas fijas, más el comentario
   `# (Ley 51: si festivo cae sábado/domingo, se mueve a lunes siguiente)` y `if f.dayofweek == 4:  # Viernes -> puente lunes`.
   Además faltan Ascensión, Corpus Christi y Sagrado Corazón.
3) Señal: con ese código, 2023 tenía festivos el 6 de enero y el 19 de marzo, que no fueron festivos ese año.
4) Evidencia: la Ley 51 de 1983 traslada al lunes siguiente siete festivos (6 ene, 19 mar, 29 jun, 15 ago, 12 oct, 1 nov,
   11 nov) **cualquiera que sea el día en que caigan**, no solo si caen en fin de semana, y fija como lunes los tres festivos
   que dependen de la Pascua. Festivos oficiales de 2023: 9 ene, 20 mar, 22 may, 12 jun, 19 jun, 3 jul, 21 ago, 16 oct,
   6 nov y 13 nov, entre otros.
5) Corrección: `features.festivos()` (fijos + trasladables + Pascua) y `test_festivos_colombia_2023_ley_emiliani`, que
   compara con los 18 festivos de 2023.
6) Lección: contrastar un calendario generado con la norma y con al menos un año real completo en un test.

---
**ID y módulo:** H-P1-4 · M1
**Persona y fecha:** P1 · commit `a54627a` (2026-11-27), detectado el 2026-11-27
**Categoría:** código / matemáticas (fuga temporal y MASE)
1) Prompt literal: **[COMPLETAR]**
2) Fragmento exacto: `splits.py` línea 44 `train_mask = fecha_origen <= pd.Timestamp(train_end)`;
   `train.py` línea 289 `y_train_flat = y[splits["train"]].mean(axis=1)  # Aproximación`.
3) Señal: el split se hacía por fecha de origen, pero cada ventana predice 30 días. Además, el denominador del MASE no
   era la serie de entrenamiento.
4) Evidencia: una ventana con origen el día `train_end` tiene objetivos hasta `train_end + 30`, que están dentro de
   validación: hay fuga de objetivos. MASE = MAE / media(|y_t − y_{t−m}|) sobre la serie de entrenamiento (Hyndman y Koehler,
   2006), no sobre medias de ventanas.
5) Corrección: particiones por fecha de los días objetivo (`features.origenes`) y `metricas.denominador_mase`. Tests:
   `test_origenes_no_cruzan_particiones`, `test_ventana_nunca_usa_futuro`, `test_mase_serie_constante_no_definido`.
6) Lección: escribir el test de fuga ("alterar el futuro no cambia la entrada; ningún objetivo cruza el corte") antes de entrenar.

---
**ID y módulo:** H-P1-5 · M1
**Persona y fecha:** P1 con el asistente (Claude), 2026-11-27, detectado por el propio asistente el 2026-11-28
**Categoría:** datos del mundo real
1) Prompt literal: mensaje de P1 que empieza con "# CONTEXTO COMPLETO, AUDITORÍA Y DESARROLLO DE P1 — TranSmart"
   **[COMPLETAR: pegar el texto completo desde la conversación]**.
2) Fragmento exacto (comentario escrito por la IA en `configs/forecast.yaml`, versión del commit `b64fdb3`):
   `inicio: "2021-01-01"  # 2019-2020 y 2025-2026 tienen < 0.1 % de registros; 2024 no existe en el archivo`.
3) Señal: el diccionario oficial dice que el conjunto se actualiza (última actualización: 2026-05-03), lo que no encajaba
   con casi nada de datos en 2025-2026.
4) Evidencia: el conteo por año en la API del portal da 11,7 M filas en 2025 y 3,1 M en 2026, y en 2023 el archivo local
   tenía un 13,4 % menos de filas, de forma uniforme por terminal y mes (`conteo_portal_por_anio.json`,
   `cobertura_vs_portal.csv`). La IA atribuyó a la fuente lo que era una descarga truncada; las métricas de validación y
   test calculadas con ese archivo eran engañosas.
5) Corrección: 2023 completado desde la API y verificado por año (`data.completar_anio`, `CORRECCION_DATASET.md`); todo
   el pipeline se re-ejecutó. Lo anterior quedó archivado como evidencia en `data/raw/_csv_truncado_2026-11-28/`.
6) Lección: antes de afirmar algo sobre la cobertura de una fuente, comparar los conteos locales con los del portal.

---
**Verificaciones sin hallazgo** (para el informe honesto): DIVIPOLA (las 1 856 rutas existen en `gdxc-w37w`), referencias
del blog P1 (DOI de Cho et al. 2014, Hyndman y Koehler 2006 y Koenker y Bassett 1978, pendientes de comprobación final por P5).
