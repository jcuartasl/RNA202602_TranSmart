# TranSmart AI — Sistema Inteligente Integrado para Transporte Intermunicipal

> **Proyecto:** Redes Neuronales y Algoritmos Bioinspirados (2026-02) · Universidad Nacional de Colombia.  
> **Alcance:** Integración de tres módulos de aprendizaje profundo y analítica operativa —**M1** (pronóstico de demanda y planeación de flota en Colombia), **M2** (detección de conducción distractiva en cabina) y **M3** (recomendación de destinos turísticos en India)— en una plataforma web reproducible en Streamlit.

---

## 1. Visión general y separación de dominios

Una empresa de transporte intermunicipal enfrenta decisiones distintas en tres frentes:

1. **Módulo 1 (Colombia · P1 y P2):** decidir cada día, al cierre de operación, cuántos despachos, vehículos y conductores programar para los **30 días siguientes** en cada corredor, equilibrando el riesgo de dejar pasajeros sin cupo frente al costo de flota ociosa.
2. **Módulo 2 (Seguridad vial · P3):** evaluar si una cámara en cabina puede detectar distracción del conductor a tiempo y activar una política de alertas sin saturar al operador ni vulnerar su privacidad.
3. **Módulo 3 (Turismo · P4):** recomendar `K` destinos turísticos a viajeros con historial y a usuarios nuevos (*cold-start*) a partir de sus preferencias.

**Regla de diseño:** cada módulo opera sobre su propio dominio, datos y métricas. Los resultados del recomendador turístico en India (M3) **nunca** se mezclan ni se convierten en demanda operativa de las rutas colombianas (M1).

---

## 2. Fundamentos matemáticos compartidos

Los tres módulos neuronales comparten principios de optimización, regularización y evaluación sin fuga de datos:

- **Optimización con AdamW (Loshchilov & Hutter, 2019):** separa el decaimiento de pesos $\lambda$ de la actualización adaptativa del gradiente:
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
  $$\theta_t = \theta_{t-1} - \eta \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1}\right)$$
- **Control de varianza e incertidumbre:** todas las arquitecturas elegidas se entrenan con **30 semillas independientes** usando exactamente las mismas particiones y presupuestos que sus *baselines* clásicos. La selección de hiperparámetros se hace exclusivamente en validación; el conjunto de *test* se reserva para la evaluación final.
- **Regularización:** combinación de *dropout*, decaimiento de pesos y parada temprana (*early stopping*) monitoreando la métrica o pérdida de validación.

---

## 3. Módulo 1 — Pronóstico de demanda a 30 días y planeación operativa (Colombia)

### 3.1 Datos, DIVIPOLA y corrección de calidad (P1)
- **Fuente:** *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* (Superintendencia de Transporte, `datos.gov.co`, recurso `eh75-8ah6`, licencia CC BY-SA 4.0), cruzada con códigos municipales **DIVIPOLA** (DANE, recurso `gdxc-w37w`).
- **Volumen y periodo:** 34 319 493 filas (2021-01-01 a 2023-12-31; 2024 está casi vacío en la fuente y no ofrece continuidad). Se modelan las **20 rutas dirigidas de mayor volumen** (`TIPO_DESPACHO = ORIGEN`), tratando los días sin registro como desconocidos (`NaN`, enmascarados) y nunca como cero.
- **Hallazgo crítico corregido:** al auditar la descarga inicial contra la API del portal oficial, 2023 presentaba un faltante uniforme del **13,4 %** en las 51 terminales y 12 meses. Se re-descargó el año completo desde la API (12 306 865 filas), llevando el faltante en 2023 a `0,00 %` (`data/processed/forecasting/cobertura_vs_portal.csv`).

![Series de rutas M1](figures/m1_01_series_rutas.png)

### 3.2 Análisis exploratorio e hipótesis (2021–2022)
Las nueve hipótesis (`H1`–`H9`) se contrastaron únicamente en 2021–2022 (`reports/tables/m1_hipotesis.csv`). Se confirmaron Semana Santa (`+15,1 %`, 17/20 rutas), fin de año (`+9,6 %`, 18/20), recuperación pospandemia (`+82,3 %`, 20/20), tendencia 2021-S2 → 2022-S2 (`+29,3 %`, 19/20) y fuerte **sobredispersión** (varianza/media $\approx 48$, `H9`). En contraste, el efecto de los festivos cambia de signo según el tipo de corredor (sube en retornos hacia Bogotá como Girardot→Bogotá `+29 %` y cae en corredores pendulares regionales como Duitama→Sogamoso `-47 %`), lo que justificó un **modelo global con codificación de ruta**.

![Efecto de festivos por ruta](figures/m1_09_efecto_festivo.png)

### 3.3 Modelos de pronóstico y pérdida cuantílica
Se compararon cuatro enfoques sobre las mismas ventanas de 56 días, máscara de observación, calendario futuro y código de ruta, evaluados con **origen rodante** en test (`2023-S2`, 3 100 orígenes × 30 días):

1. **Ingenuo estacional** ($m = 7$).
2. **Ridge** multi-salida (40 110 parámetros).
3. **MLP** multi-salida ReLU con *dropout* (862 132 parámetros).
4. **GRU** (Cho et al., 2014) con codificador recurrente y cabeza densa (46 772 parámetros).

Las redes producen directamente 30 × 6 salidas: el punto $\lambda_h = \mathrm{softplus}(o_{h,0}) \ge 0$ y los cuantiles ordenados por construcción $q_{h,k} = \lambda_h + \sum_{j \le k} \mathrm{softplus}(o_{h,j})$, evitando cruce de cuantiles. Dada la sobredispersión, la pérdida puntual elegida en validación fue **MAE** (frente a Poisson), combinada con la pérdida *pinball* (Koenker & Bassett, 1978) para $\tau \in \{0.75, 0.80, 0.85, 0.90, 0.95\}$:

$$\rho_\tau(u) = \tau \max(u, 0) + (1 - \tau) \max(-u, 0), \qquad u = y - q.$$

| Modelo | MASE test | MAE test | Pinball P90 test | Cobertura P90 test | MASE val | Tiempo entreno |
|---|---:|---:|---:|---:|---:|---:|
| Ingenuo estacional | 1,210 | 359,1 | 98,5 | 0,905 | 1,331 | — |
| Ridge | 0,912 | 268,0 | 72,7 | 0,919 | 1,059 | < 1 s |
| **MLP (30 semillas)** | **0,856 ± 0,019** | **254,2 ± 4,7** | **60,9 ± 0,9** | 0,888 ± 0,015 | **0,974 ± 0,014** | 38 s |
| GRU (30 semillas) | 0,922 ± 0,018 | 266,1 ± 4,1 | 66,4 ± 1,7 | 0,851 ± 0,022 | 1,022 ± 0,022 | 70 s |

![Distribución de 30 semillas M1](figures/m1_06_semillas.png)

**Lectura honesta:** el **MLP** supera consistentemente a Ridge (−6 % en MASE y −16 % en *pinball* P90) y es el modelo desplegado. La GRU iguala a Ridge en MASE y tarda casi el doble. Sin embargo, en **temporada alta** Ridge es más robusto (`1,26` vs. `1,32` del MLP) y el P90 de las redes queda ligeramente subcalibrado en test (`0,888` vs. `0,919` de Ridge).

![Pronóstico P90 M1](figures/m1_07_pronostico_p90.png)

### 3.4 De demanda a decisión operativa (P2)
El motor operativo (`transport_ai/operations/calculator.py`, detallado en `docs/m1_math.md`) traduce cada pronóstico diario en salidas por sentido, viajes redondos por circuito (`C01`–`C17`, documentados en `data/processed/forecasting/p2_route_cycles.csv`), vehículos requeridos y conductores (incorporando jornada efectiva, simultaneidad y ausentismo según la base legal revisada en `docs/legal_basis_m1.md`):

$$\text{dep}_s = \left\lceil \frac{D_s}{\text{asientos} \times \text{ocupación\_objetivo}} \right\rceil, \qquad \text{viajes} = \max(\text{dep}_{\text{ida}}, \text{dep}_{\text{regreso}}, \text{servicio\_mínimo}).$$

- **Punto vs. P90:** dimensionar con el punto sigue la demanda esperada, mientras que **P90** protege contra pasajeros no atendidos (nótese que la demanda observada está censurada por la oferta disponible).
- **Alcance de supuestos:** parámetros como capacidad estándar (40 plazas), ocupación objetivo, jornada efectiva, ausentismo y costos están documentados como `SUPUESTO_DOCUMENTADO` / escenarios ilustrativos (`configs/operations.yaml`) y no representan estados financieros de una empresa específica. Las corridas de `reports/m1_ops/` muestran el comportamiento del motor y sus curvas de sensibilidad.

![Flota y conductores diarios](m1_ops/full/figures/m1_fleet_drivers_daily.png)

---

## 4. Módulo 2 — Detección de conducción distractiva y política de alertas (P3)

### 4.1 Auditoría del dataset y prevención de fuga
Se utilizó el *Multi-Class Driver Behavior Image Dataset* (Afridi et al., Mendeley Data, DOI `10.17632/mzb4b6dff3.1`), con 7 286 archivos en cinco clases (`safe_driving`, `turning`, `texting_phone`, `talking_phone`, `other_activities`). La auditoría (`transport_ai/vision/audit.py`) detectó:
- **10 archivos corruptos** (excluidos) y **113 fotos con rotación EXIF** de 90° (corregidas).
- **Cuatro orígenes distintos** en los archivos: `img_N` (6 629 imágenes, 91 %, montaje homogéneo en un mismo carro), `celular_2024` (404 fotos reales de celular en buses/carro), `png_2019` (183 capturas de video) y `otro` (60 imágenes). Esto revela que la composición real difiere de la descripción oficial del repositorio.

![Ejemplos por clase M2](figures/m2_01_ejemplos_por_clase.png)

Para evitar que fotogramas casi idénticos del mismo conductor aparezcan en entrenamiento y evaluación, se agruparon las imágenes por componentes conexas usando hash perceptual **dHash** ($\le 5$ bits de distancia de Hamming) y ventanas de sesión ($\le 120$ s), logrando **494 grupos** con **0 % de fuga** en validación y test. Sin esta agrupación (partición aleatoria), el 88 % del test tiene un casi-duplicado en entrenamiento y el F1 macro se infla artificialmente de `0,591` a `0,899` en la referencia y de `0,822` a `0,937` en el ajuste fino.

![Casi duplicados entre clases M2](figures/m2_03_casi_duplicados_entre_clases.png)

### 4.2 Modelos, resultados y desempeño por origen
Todas las imágenes se normalizaron a $224 \times 224$ RGB sin relleno (para no delatar el origen por bandas negras):
- **Referencia:** MobileNetV3-Large (Howard et al., 2019) congelada + regresión logística multinomial (`C = 0,1`).
- **CNN propia:** entrenada desde cero (`160 × 160`, 294 645 parámetros entrenables).
- **Ajuste fino (modelo desplegado):** MobileNetV3-Large descongelando los últimos 6 bloques (4 016 493 parámetros entrenables, semilla 42 fijada antes de test).

| Modelo | Parámetros entrenables | F1 val | F1 test (30 semillas) | Peor / mejor test | F1 desplegado (semilla 42) |
|---|---:|---:|---:|---:|---:|
| Referencia (logística) | 4 805 | 0,554 | 0,591 (determinista) | 0,591 / 0,591 | 0,591 |
| CNN propia | 294 645 | 0,609 ± 0,072 | 0,617 ± 0,107 | 0,289 / 0,767 | 0,538 |
| **Ajuste fino MobileNetV3** | 4 016 493 | **0,817 ± 0,031** | **0,794 ± 0,047** | 0,654 / 0,863 | **0,822** |

![Semillas M2](figures/m2_06_semillas.png)

**Hallazgo crítico de generalización:** desagregando el test por origen (`reports/tables/m2_por_origen.csv`), el ajuste fino alcanza `0,854 ± 0,054` en `img_N` (900 imágenes), pero cae a **`0,238 ± 0,078`** en `celular_2024` (136 fotos reales en buses/carros, cercano al azar para 5 clases). Con solo 111 fotos de celular en entrenamiento, las redes aprendieron el montaje del vehículo mayoritario.

### 4.3 Grad-CAM y política de alertas
Usando **Grad-CAM** (Selvaraju et al., 2017) sobre 10 aciertos y 10 errores estratificados, el modelo de ajuste fino enfoca manos, teléfono y postura en sus aciertos, pero en fotos de celular la atención se dispersa hacia el techo o ventanas, clasificando casi todo como `other_activities`.

![Grad-CAM ajuste fino](figures/m2_08_gradcam_ajuste.png)

La probabilidad de alerta suma `texting_phone`, `talking_phone` y `other_activities` (excluyendo `turning` por defecto). Minimizando el costo $C(u) = c_{\text{fa}} \mathrm{FA}(u) + c_{\text{om}} \mathrm{OM}(u)$ en validación con relación $c_{\text{om}} / c_{\text{fa}} = 5$, el umbral óptimo es **`0,15`**. En test global detecta el `97,7 %` de distracciones (108 falsas alarmas y 13,5 omisiones por cada 1 000 imágenes), pero en `celular_2024` genera **456 falsas alarmas por cada 1 000 imágenes**. Por ello el módulo se marca explícitamente como **experimental** y **no listo para operar en buses reales sin recolección local**.

![Política de alertas M2](figures/m2_10_alertas.png)

---

## 5. Módulo 3 — Recomendación de destinos turísticos en India y *cold-start* (P4)

### 5.1 Datos normalizados por entidad y prevención de fuga
- **Fuente:** *Travel Recommendation Dataset* (Aman Mehra, Kaggle). La verificación de procedencia real o sintética en la fuente continúa pendiente.
- **Normalización:** los datos crudos contenían 999 usuarios y 1 000 IDs de destino que colapsaron en **5 entidades lógicas únicas** (`place_0001`–`place_0005`, normalizando nombre, estado y tipo). Tras consolidar duplicados y excluir 160 pares contradictorios, quedaron 1 644 pares usuario-lugar (`seed=42`: 373 positivos en *train*, 17 en validación, 90 en *test* y 81 en `cold_test` de 66 usuarios nuevos).

### 5.2 Arquitectura de Dos Torres y pérdida BCE
Se compararon tres *baselines* (popularidad, similitud coseno `item-knn` y emparejamiento de contenido para *cold-start*) frente a una **red neuronal de dos torres** (15 041 parámetros entrenables; *embedding* 16, oculta 32, latente 24, *dropout* 0,2):

$$\mathbf{h}_u = f_\theta([\mathbf{e}_u; \mathbf{p}_u]), \qquad \mathbf{h}_d = g_\phi([\mathbf{e}_d; \mathbf{t}_d]), \qquad z_{ud} = \frac{\mathbf{h}_u^T \mathbf{h}_d}{\sqrt{q}}.$$

El entrenamiento usa `BCEWithLogitsLoss` con razón 2:1 de negativos **submuestreados únicamente de calificaciones explícitas 1–3** (nunca asumiendo ausencia como rechazo), y validación con BCE sobre negativos explícitos retenidos (`validation_nonpositive`, Figura M3-10). El puntaje `sigmoid(z_ud)` sirve exclusivamente para ordenar el ranking y **no** representa una probabilidad calibrada de compra.

![Arquitectura dos torres](figures/m3_entities_v2/m3_09_arquitectura_dos_torres.png)

### 5.3 Resultados, *cold-start* y lectura de negocio
En validación (`17` usuarios con positivos):
- **Baselines (`NDCG@1`):** Popularidad `0,17647`, Item-KNN `0,17647`, Contenido `0,05882`.
- **Red Dos Torres (30 semillas):** `NDCG@1` medio **`0,43725 ± 0,14711`** (mejor `0,70588` con semilla 42; peor `0,17647`), cobertura media `0,78 ± 0,15177` y tiempo total de 30 entrenamientos `29,3 s`.

![Curvas BCE train y validación M3](figures/m3_entities_v2/m3_10_curvas_bce_train_validation.png)

Para usuarios nuevos (*cold-start*), la interfaz no simula historial previo y usa únicamente el perfil de preferencias (`Beach`, `Historical`, `Nature`, `Adventure`, `City`) junto con el índice de usuario desconocido. En un escenario exploratorio de campaña hacia *Goa Beaches* sobre 333 perfiles con preferencia de playa (suponiendo 50 % de exposición y 3 % de conversión), se estimarían ~5 conversiones; es un cálculo ilustrativo y no una métrica observada.

---

## 6. Arquitectura e integración en la plataforma web (P5)

Los tres módulos convergen en una aplicación web multipágina construida en **Streamlit** ([Abrir aplicación desplegada](https://jcuartasl-rna202602-transmart-appstreamlit-app-i0yx0k.streamlit.app) · `app/streamlit_app.py` y `app/pages/`), diseñada bajo el principio de **solo inferencia en vivo**: la interfaz nunca reentrena modelos ni descarga datos externos; carga los artefactos congelados (`artifacts/forecasting/`, `artifacts/vision/ajuste.pt`, `artifacts/recommender_entities_v2/neural/best.pt`) mediante caché (`@st.cache_data` y `@st.cache_resource`) y respeta la separación estricta entre el dominio operativo colombiano (M1/M2) y el catálogo turístico de India (M3).

### 6.1 Portada, trazabilidad y experiencia visual
- **Portada ejecutiva (`app/streamlit_app.py`):** presenta los tres casos de negocio, una tabla dinámica de **trazabilidad de modelos** (versión, artefacto cargado y responsable de cada módulo) y enlaces directos a la documentación técnica del repositorio.
- **Tema adaptativo (`app/ui_theme.py`):** usa variables CSS nativas de Streamlit (`--secondary-background-color` y `--text-color`) para mantener contraste legible tanto en modo claro como en modo oscuro, junto con una barra lateral persistente que resume el estado de integración de M1, M2 y M3.

### 6.2 Flujo interactivo y contratos por pantalla
1. **Módulo 1 — Demanda y Operación (`app/pages/1_Demanda_y_Operacion.py`):**
   - Conecta la salida de `forecast(route_id, origin_date, horizon=30, quantile, model)` (P1) con `plan_operations(...)` (P2) mediante un adaptador de columnas cuantílicas.
   - Permite seleccionar cualquiera de las **20 rutas DIVIPOLA reales**, acotar la fecha de corte al rango válido (`origin_min`–`origin_max`), comparar modelos en vivo (`MLP`, `GRU`, `Ridge`, `Naive`) y ajustar dos controles operativos —**ocupación objetivo** (`0,50`–`0,95`) y **cuantil** (`0,75`–`0,95`)— recalculando únicamente el motor de flota y conductores sin volver a entrenar.
2. **Módulo 2 — Conducción Distractiva (`app/pages/2_Conduccion_Distractiva.py`):**
   - Invoca `classify_driver(image_bytes, alert_threshold)` (P3) con procesamiento **estrictamente en memoria** (las fotografías subidas nunca se escriben en disco) y límite máximo de `5 MB` por archivo, además de incluir la imagen de ejemplo del repositorio para pruebas rápidas.
   - Permite ajustar el **umbral de alerta** (por defecto `0,15`, calibrado en validación), muestra lado a lado la imagen analizada y su mapa de atención **Grad-CAM**, presenta las probabilidades de las 5 clases e incluye una advertencia visible de uso experimental.
3. **Módulo 3 — Recomendación de Destinos (`app/pages/3_Recomendacion_Destinos.py`):**
   - Invoca `recommend(user_id, profile, k, method)` (P4) sobre el catálogo normalizado de 5 entidades (`place_0001`–`place_0005`).
   - Soporta tanto **usuarios existentes** (mostrando su historial observado en entrenamiento) como **perfiles nuevos (*cold-start*)** sin simular interacciones previas, con selección de preferencias (`Beach`, `Historical`, `Nature`, `Adventure`, `City`), método (`neural`, `neural-hybrid`, `item-knn`, `content`, `popularity`) y parámetro `K` (`1–5`), aclarando que el puntaje es de ordenamiento y no una probabilidad de compra.

### 6.3 Calidad, pruebas automatizadas y publicación continua
- **Integración continua (`.github/workflows/ci.yml`):** valida sintaxis y ejecuta la suite completa con `pytest` (`148` pruebas en verde), combinando las pruebas unitarias de P1–P4, las pruebas de integración de cada pantalla con `streamlit.testing.v1.AppTest` (`tests/integration/test_m1_streamlit.py`, `test_m2_streamlit.py`, `test_p4_streamlit.py`) y las pruebas *smoke* de los contratos (`tests/smoke/test_app_mocks.py`).
- **Publicación del reporte (`.github/workflows/pages.yml`):** compila automáticamente `reports/blog.md` a un sitio estático HTML5 con soporte matemático en KaTeX y despliegue en GitHub Pages.

---

## 7. Videos del proyecto y sustentación

| Video | Responsable | Enlace |
|---|---|---|
| Video promocional del sistema | Equipo TranSmart AI | https://youtu.be/fXRc8NnnBts |
| Arquitectura, App Web, CI/CD y Blog (P5) | Omar | https://youtu.be/A-BampZ_34o |
| Sustentación técnica — Módulo | Juan David Robayo | https://youtu.be/uAzM7Jgx29c |
| Sustentación técnica — Módulo | Jonhatan Cuartas Londoño | https://www.youtube.com/watch?v=jb87ElTZurc |
| Sustentación técnica — Módulo | Sebastián Villegas | https://youtu.be/XYmDhe47Rk4 |
| Sustentación técnica — Módulo | César Peñuela | https://youtu.be/Lgn-Tz4Kexw |

---

## 8. Ética, limitaciones y conclusiones conjuntas

1. **Cuándo aporta valor la red neuronal:** en M1, el **MLP** supera de forma consistente a Ridge en error medio y pérdida cuantílica; en M2, el **ajuste fino de MobileNetV3** supera en ~20 puntos de F1 a la referencia congelada y a la CNN propia; en M3, las **Dos Torres** mejoran el ordenamiento en validación frente a los *baselines*, aunque con muestra pequeña (17 usuarios) y catálogo de 5 entidades.
2. **Dónde mandan los datos y no la arquitectura:** la corrección de la descarga truncada en M1, la auditoría de casi-duplicados con dHash en M2 y el colapso de 1 000 IDs a 5 entidades en M3 tuvieron mayor impacto que cualquier ajuste de hiperparámetros.
3. **Uso responsable:**
   - M1 no sustituye la planeación financiera/legal de una empresa real mientras los parámetros de `operations.yaml` sean supuestos documentados.
   - M2 procesa imágenes solo en memoria, exige consentimiento informado y **no** debe desplegarse en buses reales sin reentrenar y validar con fotos locales de cabina.
   - M3 mantiene el dominio turístico de India estrictamente separado de la operación colombiana y aclara que sus puntajes no son probabilidades de compra.

---

## 9. Referencias (APA 7)

- Afridi, S., et al. (2025). *Multi-Class Driver Behavior Image Dataset* [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305.
- Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 1724–1734. https://doi.org/10.3115/v1/D14-1179
- Congreso de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso remunerado de algunos días festivos*.
- Departamento Administrativo Nacional de Estadística [DANE]. (2025). *DIVIPOLA - Códigos municipios* [Conjunto de datos]. datos.gov.co. https://www.datos.gov.co/d/gdxc-w37w
- Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 1314–1324.
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *Proceedings of the 32nd International Conference on Machine Learning (ICML)*, 448–456.
- Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50. https://doi.org/10.2307/1913643
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations (ICLR)*.
- Mehra, A. (s. f.). *Travel Recommendation Dataset* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626.
- Superintendencia de Transporte. (2026). *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. datos.gov.co. https://www.datos.gov.co/d/eh75-8ah6
