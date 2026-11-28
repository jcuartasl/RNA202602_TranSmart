# M1 · Pronóstico de demanda de pasajeros a 30 días (borrador P1)

> **Estado del borrador (2026-11-28).** Resultados **definitivos** con el dataset corregido: 2023 se completó desde la API
> oficial y se verificó año por año contra el portal (§2.3). La búsqueda, las 60 semillas, las tablas y las figuras se
> recalcularon. Los resultados con el archivo truncado quedaron archivados como evidencia y no se usan.

## 1. Caso de uso
La planeadora de operación de una empresa intermunicipal decide, al cierre de cada día (la **fecha de corte**), cuántos
despachos, vehículos y conductores asignar a cada ruta durante los **30 días siguientes**. Quedarse corto deja pasajeros
en la terminal y sobrar deja vehículos y conductores ociosos. En el momento de decidir conoce la demanda observada hasta
la fecha de corte y el calendario (festivos, Semana Santa, temporadas). Por eso el modelo **solo usa esa información**:
historia hasta el corte y variables de calendario, que se conocen con años de anticipación. P1 entrega la demanda
esperada y un cuantil alto (P90); P2 la convierte en flota y conductores.

## 2. Datos
### 2.1 Fuente
*Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera*,
Superintendencia de Transporte, datos.gov.co, recurso `eh75-8ah6`, licencia CC BY-SA 4.0. Cada fila es terminal × clase
de vehículo × nivel de servicio × ruta (municipio origen → destino) × fecha × hora × tipo de despacho, con número de
despachos y de pasajeros. Los municipios se identifican con DIVIPOLA (DANE, recurso `gdxc-w37w`): las 1 856 rutas del
periodo cruzan con la tabla oficial.

Archivo usado: 34 319 493 filas y 10 variables (2021-2023 completo; SHA-256 en `data/manifests/forecast_manifest.json`).
El diccionario oficial no coincide con los datos en seis puntos, documentados en `DICCIONARIO.md`. Por ejemplo, el
destino aparece descrito como "código del departamento" pero contiene códigos de municipio, y las fechas vienen como
`MM/DD/YYYY` y no `DD/MM/YYYY`.

### 2.2 Variable objetivo y limpieza
- **Objetivo**: pasajeros por día y **ruta dirigida** (`ORIGEN-DESTINO`) con `TIPO_DESPACHO = ORIGEN`. Según el
  diccionario, las terminales de tránsito solo reportan quienes abordan allí; sumarlas mezclaría orígenes distintos.
  El regreso (`DESTINO-ORIGEN`) es otra serie.
- **Días sin registro ≠ cero**: quedan como desconocidos (NaN), se enmascaran en la pérdida y en las métricas, y la red
  recibe una máscara de observación.
- **Cero pasajeros con despachos > 0** en el día: desconocido. Hubo operación, pero no se registraron pasajeros.
- **Duplicados exactos (19,7 %)**: se conservan. Su tasa es estable entre meses (17-23 %), cae con el número de pasajeros
  (37 % con 0 pasajeros, 4 % con 20-80) y está presente en la fuente oficial (conteos idénticos a los del portal en 2021-2022).
  El patrón es el de despachos distintos que comparten la clave hora × clase × terminal, porque el archivo no trae empresa
  ni vehículo; una doble carga daría una tasa uniforme. Es una inferencia, no una certificación de la fuente.
- **Atípicos** (fuera de [0,2; 5] × la mediana móvil de 28 días): se marcan y se conservan. Se guarda la serie sin limpiar
  para análisis de sensibilidad.
- **Periodo**: 2021-01-01 a 2023-12-31. El portal declara datos desde 2021, y 2024 está casi vacío en la fuente
  (106 498 filas): no hay continuidad después de 2023.
- **Rutas**: de 1 856 rutas, 175 son aptas (≥ 98 % de días válidos, ningún hueco > 3 días, ≥ 100 pasajeros/día). Se
  modelan las 20 de mayor volumen con un único modelo global.

### 2.3 Hallazgo de calidad: descarga truncada (corregido)
Al contrastar la primera descarga con la API del portal, 2021-2022 coincidían (< 0,1 %), pero en **2023 faltaba el 13,4 % de
las filas y de los pasajeros, de forma uniforme en las 51 terminales y los 12 meses**. Eso creaba un escalón artificial del
−13 % justo en la frontera entre entrenamiento y validación. Se corrigió reemplazando 2023 por el año completo bajado de la
API oficial (12 306 865 filas, idéntico al conteo del portal). Verificación final contra el portal: 2021 0,00 %, 2022 0,04 %
(4 791 filas, en entrenamiento) y 2023 0,00 % de faltante. Evidencia: `cobertura_vs_portal.csv`, `conteo_portal_por_anio.json`
y `CORRECCION_DATASET.md`. Las 20 rutas seleccionadas no cambiaron. **Lección**: verificar los conteos contra la fuente antes
de modelar; las métricas con el archivo truncado eran optimistas en validación y test.

## 3. EDA e hipótesis
Las hipótesis se formularon antes de medir y se contrastaron **solo con 2021-2022**, para no mirar validación ni test.
Para cada ruta se ajustó, por mínimos cuadrados, log(pasajeros) ~ día de semana + festivo + víspera + Semana Santa +
fin de año + vacaciones de mitad de año + tendencia. Una hipótesis se da por confirmada si el efecto mediano va en la
dirección esperada en ≥ 2/3 de las rutas (`reports/tables/m1_hipotesis.csv`).

| Hipótesis | Efecto mediano | Rutas en dirección | Resultado |
|---|---|---|---|
| H1 viernes/domingo > martes/miércoles | +6,8 % | 12/20 | no confirmada |
| H2 festivo aumenta la demanda | −20,9 % | 5/20 | no confirmada |
| H3 víspera de festivo aumenta | +2,7 % | 12/20 | no confirmada |
| H4 Semana Santa aumenta | +15,1 % | 17/20 | confirmada |
| H5 fin de año aumenta | +9,6 % | 18/20 | confirmada |
| H6 vacaciones de mitad de año aumentan | +0,6 % | 10/20 | no confirmada |
| H7 recuperación pospandemia (2022 vs 2021-S1) | +82,3 % | 20/20 | confirmada |
| H8 tendencia 2021-S2 → 2022-S2 | +29,3 % | 19/20 | confirmada |
| H9 sobredispersión (var/media del residuo) | ≈ 48 | 20/20 | confirmada |

El hallazgo principal es que **los efectos de calendario cambian de signo según el tipo de ruta** (Figura M1-9). En las rutas
hacia Bogotá el festivo es día de retorno y sube la demanda (Girardot→Bogotá +29 %, Villavicencio→Bogotá +26 %). En las rutas
pendulares regionales baja (Duitama→Sogamoso −47 %, Medellín→Rionegro −24 %). Por eso no se confirman H1-H3 en agregado,
y por eso se eligió un **modelo global con codificación de ruta**, que aprende interacciones ruta × calendario en vez de
promediarlas. La descomposición semanal y anual de Villavicencio→Bogotá está en la Figura M1-2.

## 4. Modelos
Los cuatro modelos comparten datos, escalado, orígenes y métricas:
- **Escalado**: cada serie se divide por su media de entrenamiento.
- **Particiones** por fecha de los días objetivo, de modo que ninguna ventana cruza dos particiones: entrenamiento con
  objetivos de 2021-07 a 2022-12 (2021-S1 queda fuera por confinamientos y paro nacional), validación 2023-S1 y test 2023-S2
  (incluye julio y diciembre).
- **Orígenes diarios** (origen rodante): en val/test se pronostica desde cada día; los pesos se mantienen fijos y solo
  se actualiza la ventana de entrada.

1. **Ingenuo estacional**: ŷ(t₀+h) = y(t₀ + h − 7⌈h/7⌉), es decir, el mismo día de la semana más reciente.
2. **Ridge**: regresión lineal multi-salida sobre las mismas entradas que el MLP (ventana de rezagos + máscara + calendario
   pasado y futuro + ruta).
3. **MLP**: entrada aplanada → capas densas ReLU con dropout → 30 × 6 salidas.
4. **GRU**: un codificador recurrente lee la ventana; su último estado, junto con el calendario de los 30 días futuros y
   la ruta, pasa a una cabeza densa que produce 30 × 6 salidas.

Ambas redes predicen directamente los 30 días (multi-salida), sin realimentar sus propias predicciones. La ventana termina
en la fecha de corte; un test unitario verifica que alterar el futuro no cambia la entrada.

### 4.1 GRU: intuición y ecuaciones
La GRU resume la historia en un estado hₜ que se actualiza día a día. Una **compuerta de actualización** zₜ decide cuánto del
estado anterior conservar y una **compuerta de reinicio** rₜ decide cuánto del pasado usar para proponer el nuevo contenido:

$$z_t=\sigma(W_z x_t+U_z h_{t-1}+b_z),\qquad r_t=\sigma(W_r x_t+U_r h_{t-1}+b_r)$$
$$\tilde h_t=\tanh\big(W_h x_t+U_h(r_t\odot h_{t-1})+b_h\big),\qquad h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t$$

Aquí xₜ ∈ ℝ¹⁶ = [demanda escalada, máscara, 14 variables de calendario]. La salida es o = W₂ ReLU(W₁[h_L ‖ calendario₁..₃₀ ‖ ruta]),
reorganizada en 30 × 6. Para cada día h, el punto es λ_h = softplus(o_{h,0}) ≥ 0 y los cuantiles
q_{h,k} = λ_h + Σ_{j≤k} softplus(o_{h,j}). Así P75 ≤ … ≤ P95 y todos son ≥ λ_h **por construcción**: los cuantiles no pueden
cruzarse (Cho et al., 2014).

### 4.2 Función de pérdida
La demanda es un conteo. Bajo un modelo Poisson con tasa λ, la log-verosimilitud negativa es λ − y log λ + log y!; el último
término no depende de λ y se omite. Pero el EDA muestra **sobredispersión fuerte** (varianza del residuo ≈ 48 × la media,
H9), lo que viola el supuesto Poisson de varianza igual a la media. Por eso la pérdida puntual se trató como hiperparámetro:
**MAE** (estimador de la mediana condicional, robusto ante colas) frente a Poisson. **En las dos redes ganó MAE en
validación.**

Para el cuantil τ, la pérdida pinball ρ_τ(u) = τ·max(u, 0) + (1 − τ)·max(−u, 0), con u = y − q, es la log-verosimilitud
negativa de una distribución de Laplace asimétrica, y su minimizador es el cuantil τ condicional (Koenker y Bassett, 1978).
La pérdida total suma el término puntual y las pinball de τ ∈ {0,75; 0,80; 0,85; 0,90; 0,95}, promediadas sobre los días
observados.

### 4.3 Búsqueda de hiperparámetros
Se usó búsqueda aleatoria sin reemplazo sobre una grilla declarada en `configs/forecast.yaml` (Bergstra y Bengio, 2012),
con una semilla por configuración, AdamW, parada temprana sobre la pérdida de validación y selección por **MASE de
validación**. Test no se usó para elegir.

| Familia | Configuraciones | Tiempo de cómputo medido | Mejor MASE val | Elegida | Parámetros |
|---|---|---|---|---|---|
| Ridge | 8 | 5 s | 1,059 | α = 100, ventana 56 | 40 110 |
| MLP | 16 | 563 s | 0,992 | ventana 56, [512, 256], dropout 0,1, lr 1e-3, MAE | 862 132 |
| GRU | 12 | 1 600 s | 0,987 | ventana 56, 32 unidades, 1 capa, dropout 0,1, lr 3e-3, MAE | 46 772 |

El ingenuo estacional no tiene hiperparámetros. Hardware: CPU de 4 núcleos, sin GPU.

## 5. Resultados (test 2023-S2, 3 100 orígenes × 30 días, mismos para todos)
Métrica principal declarada de antemano: **MASE**, con estacionalidad m = 7 y denominador calculado con el entrenamiento
de cada ruta, como media simple entre rutas. Complementos: MAE, RMSE (pasajeros/día), pinball P90 y cobertura P90 =
fracción de días con y ≤ P90 (Hyndman y Koehler, 2006). Tablas en `reports/tables/m1_*.csv`.

**30 semillas por red** (configuración congelada; media ± desviación [mejor, peor]):

| Modelo | MASE test | MAE test | Pinball90 test | Cobertura90 test | MASE val | s/entrenamiento |
|---|---|---|---|---|---|---|
| Ingenuo estacional | 1,210 | 359,1 | 98,5 | 0,905 | 1,331 | — |
| Ridge | 0,912 | 268,0 | 72,7 | 0,919 | 1,059 | < 1 |
| **MLP** (30 semillas) | **0,856 ± 0,019** [0,828; 0,920] | 254,2 ± 4,7 | **60,9 ± 0,9** | 0,888 ± 0,015 | 0,974 ± 0,014 | 38 |
| GRU (30 semillas) | 0,922 ± 0,018 [0,897; 0,982] | 266,1 ± 4,1 | 66,4 ± 1,7 | 0,851 ± 0,022 | 1,022 ± 0,022 | 70 |

MASE por tramo de horizonte (semilla de despliegue 42; MLP / GRU / Ridge / ingenuo): días 1-7: 0,84 / 0,90 / 0,87 / 1,12;
días 8-14: 0,86 / 0,89 / 0,90 / 1,21; días 15-30: 0,90 / 0,93 / 0,94 / 1,25 (Figura M1-8).

Temporada alta frente a normal (días festivos, vísperas, Semana Santa, fin de año y vacaciones de mitad de año en test;
semilla 42): en días normales el MLP es el mejor (MASE 0,78 frente a 0,84 de Ridge), pero **en temporada alta Ridge es el
mejor** (1,26 frente a 1,32 del MLP y 1,37 de la GRU), y todos los modelos pierden cobertura P90 (0,85-0,86).

Lectura:
- **El MLP es el único modelo que mejora de forma consistente a la referencia lineal**: −6 % de MASE y −16 % de pinball P90
  frente a Ridge. La peor de sus 30 semillas (0,920) queda apenas por encima de Ridge (0,912); la media y 29 de las 30
  semillas quedan por debajo.
- **La ventaja no es uniforme por ruta**: con la semilla de despliegue, el MLP gana a Ridge en 12 de 20 rutas
  (`m1_metrics_ruta.csv`). Las mayores ganancias están en Manizales→Chinchiná (0,82 frente a 1,04) y Fusagasugá→Bogotá
  (0,64 frente a 0,73); Ridge gana, por ejemplo, en Villavicencio→Bogotá y Armenia→Pereira. Villavicencio→Bogotá concentra el
  mayor error: su demanda cae a menos de la mitad entre julio y septiembre de 2023 (Figura M1-10), un quiebre que ningún
  modelo basado en calendario anticipa. Que sea un cierre de la vía al Llano es una hipótesis **no verificada**.
- Entre semillas, el MASE de validación y el de test casi no están correlacionados (r = 0,12 en el MLP): elegir "la mejor
  semilla" por validación no sirve, y por eso se reporta la distribución completa y se despliega la semilla fijada de antemano.
- **La GRU no supera a Ridge** en MASE (0,922 frente a 0,912; solo 9 de 30 semillas quedan por debajo), aunque sí lo mejora en pinball P90 en las 30 semillas (66,4 frente a 72,7). Con
  datos corregidos, la búsqueda prefirió una GRU pequeña (32 unidades). La memoria recurrente no aporta sobre una ventana de
  56 días que el MLP ve completa.
- **El P90 de las redes queda por debajo del 90 % nominal** (0,888 el MLP, 0,851 la GRU). En cambio, las referencias, cuyo
  cuantil se calibra con residuos de validación, cubren 0,905-0,919. Las redes aprenden el cuantil solo en entrenamiento y
  el error crece en 2023. Una recalibración conformal con validación cerraría la brecha; queda como mejora propuesta.
- El modelo de despliegue es el **MLP**, elegido con el MASE medio de validación (0,974 frente a 1,022 de la GRU), no con test.

Figuras: M1-1 series, M1-2 descomposición, M1-3 arquitecturas con número de parámetros, M1-4 curvas de aprendizaje,
M1-5 búsqueda, M1-6 cajas de las 30 semillas, M1-7 pronóstico frente a observado con banda P90, M1-8 error por día de
horizonte, M1-9 efecto del festivo por ruta, M1-10 pronóstico frente a observado en las 20 rutas (`reports/figures/m1_*.png`).

## 6. Pronóstico a 30 días y P90
`forecast(route_id, origin_date, horizon=30, quantile=0.90)` devuelve, para cada día siguiente a la fecha de corte, `point`
(demanda esperada) y `upper_quantile` (P90). **P90 es unilateral**: un nivel que la demanda no debería superar en ~9 de cada
10 días, no un "intervalo de confianza del 90 %". Su calibración se verifica empíricamente con la cobertura en test. MAE y
MASE penalizan igual quedarse corto que pasarse, mientras que el negocio no; por eso P2 compara dimensionar con el punto o
con P90 según el costo relativo. Detalles de uso en `transport_ai/forecasting/INTEGRACION.md`.

## 7. Limitaciones y riesgos
- El P90 de las redes está subcalibrado en test (0,85-0,89); la temporada alta es el régimen con peor error para todos.
- Se observan pasajeros despachados en la terminal de origen: no se ve a quien sube en la vía, y la demanda está **censurada
  por la oferta** (si no hay cupo, el pasajero no aparece).
- No hay datos continuos después de 2023 (2024 casi vacío en la fuente). El pronóstico operativo más reciente parte del
  2023-12-31.
- Pesos fijos durante el test: no se simula reentrenamiento periódico.
- Las vacaciones de mitad de año se aproximan como 15 jun-15 jul (supuesto, no calendario oficial).
- La explicación de los duplicados es una inferencia; la fuente no la documenta.
- 20 rutas de alto volumen: los resultados no se extienden automáticamente a rutas pequeñas o intermitentes.

## 8. Conclusiones
Frente a una referencia lineal bien ajustada que usa exactamente las mismas entradas, el MLP mejora de forma consistente
entre semillas: −6 % de MASE y −16 % de pérdida cuantílica P90. La GRU no justifica su complejidad: iguala a Ridge en MASE
y tarda casi el doble que el MLP en entrenar. El costo del MLP es de 862 k parámetros frente a 40 k de Ridge, y ~38 s de
entrenamiento frente a < 1 s. Las referencias son más robustas en temporada alta y su P90 calibrado en validación cubre
mejor. Para la operación, la conclusión es usar el MLP como pronóstico base y recalibrar su P90 (o usar el de Ridge) para el
dimensionamiento conservador. El costo de quedarse corto frente al de sobrar lo cuantifica P2 con estas mismas predicciones.

## Referencias (verificar DOI antes de publicar)
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281-305.
- Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *Proceedings of EMNLP 2014*, 1724-1734. https://doi.org/10.3115/v1/D14-1179
- Congreso de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso remunerado de algunos días festivos*.
- Departamento Administrativo Nacional de Estadística. (2025). *DIVIPOLA - Códigos municipios* [Conjunto de datos]. datos.gov.co. https://www.datos.gov.co/d/gdxc-w37w
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33-50. https://doi.org/10.2307/1913643
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations*.
- Superintendencia de Transporte. (2026). *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. datos.gov.co. https://www.datos.gov.co/d/eh75-8ah6
