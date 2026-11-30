# M2 · Seguridad vial: detección de distracción del conductor (P3)

**Responsable:** P3 · **Estado:** borrador para integración (P5) · Numeración provisional: Figura M2-x y Tabla M2-x.
Código: `transport_ai/vision/`; configuración: `configs/vision.yaml`; cada cifra se regenera con los comandos del README del módulo.

## 1. Problema y decisión de negocio

La empresa quiere saber si una cámara en la cabina puede detectar a tiempo que el conductor está distraído y generar
una alerta. El modelo clasifica cada foto en cinco clases: conducción segura, giro, escribir en el teléfono, hablar por
teléfono y otras actividades riesgosas. La alerta se activa cuando la probabilidad conjunta de las clases de riesgo
supera un umbral. La pregunta de fondo no es solo qué tan alto es el F1, sino si un modelo así es confiable para operar
en buses reales.

## 2. Datos: fuente, auditoría y procedencia

Se usó el *Multi-Class Driver Behavior Image Dataset* (Afridi et al., Mendeley Data, DOI 10.17632/mzb4b6dff3.1),
descargado el 29 de noviembre de 2026. Contiene 7 286 archivos en cinco carpetas, una por clase: 1 679 de conducción
segura, 1 343 de giro, 1 561 de escribir, 1 513 de hablar y 1 190 de otras actividades.

La auditoría (`python -m transport_ai.vision.cli particion`) encontró:

- **10 archivos corruptos** (6 en otras actividades y 4 en giro) cuyos primeros bytes son ceros; se excluyeron.
- **0 duplicados exactos** por SHA-256.
- **113 fotos con rotación EXIF** de 90 grados, que se corrigieron al leerlas.
- **Cuatro orígenes** distintos, identificados por la convención del nombre de archivo (Tabla M2-1).

| Origen | Imágenes legibles | Formato y resolución | Fecha en el nombre | Contenido observado |
|---|---|---|---|---|
| `img_N` | 6 629 (91 %) | JPG 640 × 480 | no | Siempre el mismo modelo de carro, cámara desde el asiento del pasajero, muchos conductores |
| `celular_2024` | 404 | JPG de celular, vertical, hasta 3072 × 4096 | 30 sep. 2024 | Buses y un carro, fotos de celular |
| `png_2019` | 183 | PNG RGBA 683 × 384 | 24 abr. 2019 | Un solo conductor y carro; ícono de pausa: capturas de un video |
| `otro` | 60 | JPG de otra cámara | no | Buses; solo en otras actividades |

*Tabla M2-1. Orígenes del conjunto según la auditoría. Fuente: elaboración propia (`data/manifests/vision_splits.csv`).*

**La composición no coincide con la descripción oficial.** Mendeley describe fotos de alta resolución tomadas con
celulares en buses y carros de Ashulia (Dhaka, Bangladesh) en octubre de 2024. Solo los orígenes `celular_2024` y `otro`
(464 imágenes, cerca del 6 %) encajan con esa descripción. El origen mayoritario tiene el mismo montaje controlado que el
conjunto *State Farm Distracted Driver Detection* de Kaggle (nombres `img_<número>.jpg` a 640 × 480, el mismo carro y
ángulo de cámara); es una hipótesis que no se pudo verificar contra ese conjunto. Además, la clase "giro" de ese origen
muestra sobre todo conductores mirando hacia atrás o al pasajero, no el giro del volante que describe la documentación,
y "otras actividades" incluye beber o arreglarse el pelo. Las Figuras M2-1 y M2-2 muestran ejemplos por clase y por origen.

![Figura M2-1](figures/m2_01_ejemplos_por_clase.png)

*Figura M2-1. Seis imágenes al azar por clase. Fuente: elaboración propia con datos de Afridi et al.*

![Figura M2-2](figures/m2_02_ejemplos_por_origen.png)

*Figura M2-2. Una imagen por origen y clase. Fuente: elaboración propia con datos de Afridi et al.*

## 3. Prevención de fuga entre particiones

El riesgo principal de este conjunto son los **casi-duplicados**: fotogramas seguidos del mismo conductor que difieren en
pocos píxeles. Para detectarlos se usó un hash perceptual por diferencias (dHash): cada imagen se lleva a escala de
grises de 9 × 8 píxeles y se codifica con 64 bits $b_{ij} = \mathbf{1}[g_{i,j+1} \gt g_{i,j}]$; la distancia entre dos
imágenes es el número de bits distintos (distancia de Hamming). En el origen `img_N`, la mediana de la distancia al
vecino más cercano es de solo 2 bits y el 94.7 % de las imágenes tiene una vecina a 5 bits o menos.

Las imágenes se agruparon como componentes conexas de tres relaciones: casi-duplicado (dHash a 5 bits o menos), misma
sesión de tiempo (fotos con fecha separadas por menos de dos minutos) y misma cámara (origen `otro`). El umbral de 5 bits
se eligió midiendo la fuga residual: con 3 bits, el 53 % de las imágenes de test conservaba un casi-duplicado en train;
con 4 bits, el 14 %; con 5 bits, el 1.3 %, y al combinarlo con las sesiones de tiempo, 0 %. Con umbrales mayores, el
encadenamiento une casi todo el conjunto en un solo grupo (con 8 bits, el 68 % de `img_N`).

La partición 70/15/15, estratificada por clase y sin que ningún grupo cruce particiones, dejó 5 210 imágenes de
entrenamiento, 1 030 de validación y 1 036 de test, en 494 grupos. Ninguna imagen de validación o test tiene un
casi-duplicado en train (`data/manifests/vision_auditoria.json`). La Figura M2-3 muestra pares casi idénticos con
etiquetas distintas: son el mismo conductor haciendo dos cosas, por lo que los grupos se forman por escena y no por clase.

![Figura M2-3](figures/m2_03_casi_duplicados_entre_clases.png)

*Figura M2-3. Pares a 2 bits o menos con clases distintas (1 025 en total). Fuente: elaboración propia.*

**¿Cuánto importa?** Con una partición aleatoria por imagen (`python -m transport_ai.vision.cli fuga`), el 88 % del test
tiene un casi-duplicado en entrenamiento, y el F1 macro sube de 0.591 a 0.899 en la referencia y de 0.822 a 0.937 en el
ajuste fino (Tabla M2-2). La fuga no solo infla las cifras: reduce la ventaja del ajuste fino sobre la referencia de 23 a
4 puntos, es decir, cambiaría la conclusión sobre si vale la pena entrenar la red.

| Partición | Test con casi-duplicado en train | F1 referencia | F1 ajuste fino (semilla 42) |
|---|---|---|---|
| Por grupos (la usada) | 0 % | 0.591 | 0.822 |
| Aleatoria por imagen | 88 % | 0.899 | 0.937 |

*Tabla M2-2. Efecto de la fuga. Fuente: elaboración propia (`reports/tables/m2_fuga_aleatoria_vs_grupos.csv`).*

## 4. Modelos y protocolo

Todas las imágenes se llevaron a 224 × 224 píxeles (rotación EXIF, RGB y redimensionado directo, sin relleno: unas
bandas negras solo en las fotos verticales delatarían el origen) y se normalizaron con las medias y desviaciones de ImageNet.

- **Referencia:** MobileNetV3-Large (Howard et al., 2019) preentrenada en ImageNet y **congelada** como extractor de 960
  características; encima, regresión logística multinomial estandarizada. Se probaron 7 valores de C y se eligió por F1
  macro de validación (C = 0.1). El extractor no se actualiza: se verifica que sus pesos no cambian.
- **CNN propia, desde cero:** bloques de [convolución 3 × 3, batch norm, ReLU] dos veces más max-pooling 2 × 2, pooling
  promedio global, dropout y capa lineal. Configuración elegida: canales (16, 32, 64, 128), dropout 0.2, tasa 0.002,
  160 × 160 píxeles; 294 645 parámetros entrenables.
- **Ajuste fino:** la misma MobileNetV3-Large con una cabeza nueva de 5 salidas. Etapa 1: 2 épocas entrenando solo la
  cabeza (tasa 0.001). Etapa 2: se descongelan los últimos 6 bloques (tasa 0.0003, dropout 0.4); las batch norm de las
  capas congeladas conservan sus estadísticas de ImageNet. 4 016 493 parámetros entrenables de 4 208 437.

Las redes usan AdamW (decaimiento de pesos de 0.0001), aumento de datos en la GPU (escala de 0.85 a 1, giro de hasta
10 grados, traslación, brillo y contraste) y parada temprana por F1 macro de validación. La búsqueda de hiperparámetros
fue aleatoria con una semilla y sin tocar el test; la configuración elegida se entrenó con 30 semillas (42 a 71). El
modelo desplegado es el de la semilla 42, fijada antes de ver el test. Hardware: GPU GeForce GTX 1050 Ti de 4 GB.

## 5. Fundamentación matemática

**Convolución.** Con un mapa de entrada $X$ de $C$ canales y un núcleo $K$ de tamaño $k \times k$, el canal $c'$ de salida es
$$Y_{c',i,j} = b_{c'} + \sum_{c=1}^{C}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} K_{c',c,u,v}\thinspace X_{c,\thinspace i+u,\thinspace j+v},$$
con $k^2 C C'$ pesos. Con $k = 3$ y relleno de 1, el tamaño espacial se conserva.

**Max-pooling 2 × 2:** $Y_{c,i,j} = \max_{u,v \in \lbrace 0,1 \rbrace} X_{c,\thinspace 2i+u,\thinspace 2j+v}$, que reduce la
resolución a la mitad. **ReLU:** $\mathrm{ReLU}(z) = \max(0, z)$.

**Batch normalization** (Ioffe y Szegedy, 2015). En entrenamiento, con la media $\mu_B$ y la varianza $\sigma_B^2$ del lote,
$$\hat x = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y = \gamma \hat x + \beta;$$
en inferencia se usan promedios móviles de $\mu$ y $\sigma^2$.

**Softmax y entropía cruzada.** Para logits $z \in \mathbb{R}^5$, $p_k = e^{z_k} / \sum_{j} e^{z_j}$. Si cada etiqueta sigue
una distribución multinomial (categórica) con probabilidades $p_i$, la verosimilitud es $\prod_i \prod_k p_{ik}^{y_{ik}}$, y
minimizar su logaritmo negativo da la entropía cruzada
$$\mathcal{L} = -\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{5} y_{ik}\log p_{ik}, \qquad \frac{\partial \mathcal{L}_i}{\partial z_{ik}} = p_{ik} - y_{ik}.$$
La regresión logística multinomial es el mismo modelo con $z = W\phi(x) + b$ sobre las características congeladas
$\phi(x)$, con penalización L2: $\min_{W,b} \tfrac{1}{2}\lVert W \rVert_F^2 + C\sum_i \mathcal{L}_i$.

**AdamW** (Loshchilov y Hutter, 2019). Con gradiente $g_t$:
$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$, correcciones $\hat m_t$ y $\hat v_t$, y
$\theta_t = \theta_{t-1} - \eta\left(\hat m_t / (\sqrt{\hat v_t} + \epsilon) + \lambda\theta_{t-1}\right)$, con el decaimiento de
pesos $\lambda$ separado del gradiente.

**Ajuste fino.** Los parámetros se dividen en $\theta = (\theta_{\mathrm{cong}}, \theta_{\mathrm{ent}})$; solo
$\theta_{\mathrm{ent}}$ (la cabeza y, en la etapa 2, los últimos bloques) recibe actualizaciones, con una tasa menor que la
usada al entrenar desde cero, para no destruir las características aprendidas en ImageNet.

**Grad-CAM** (Selvaraju et al., 2017). Para la clase $c$ y los mapas $A^k$ de la última capa convolucional,
$$\alpha_k^c = \frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}}, \qquad L^c = \mathrm{ReLU}\Big(\sum_k \alpha_k^c A^k\Big),$$
que se reescala al tamaño de la imagen. Muestra qué zonas aumentan la puntuación de la clase; no prueba causalidad.

**Métricas.** Para la clase $k$: precisión $P_k = TP_k / (TP_k + FP_k)$, recall $R_k = TP_k / (TP_k + FN_k)$ y
$F1_k = 2P_kR_k / (P_k + R_k)$. El **F1 macro** es el promedio simple de los $F1_k$, de modo que todas las clases pesan
igual; la exactitud es la fracción de aciertos. La matriz de confusión cuenta las imágenes por clase real y predicha.

## 6. Resultados

| Modelo | Configs buscadas | Cómputo | Parámetros entrenables | F1 val | F1 test (media ± d.e.) | Peor / mejor (test) | F1 test, modelo desplegado |
|---|---|---|---|---|---|---|---|
| Referencia (logística) | 7 | 36 s | 4 805 | 0.554 | 0.591 (determinista) | 0.591 / 0.591 | 0.591 |
| CNN propia | 8 | 41 min + 2.0 h (30 semillas) | 294 645 | 0.609 ± 0.072 | 0.617 ± 0.107 | 0.289 / 0.767 | 0.538 |
| Ajuste fino MobileNetV3 | 6 | 17 min + 1.7 h (30 semillas) | 4 016 493 | 0.817 ± 0.031 | 0.794 ± 0.047 | 0.654 / 0.863 | 0.822 |

*Tabla M2-3. Comparación con presupuesto declarado. Fuente: elaboración propia (`reports/tables/m2_comparacion.csv`).*

Como se observa en la Tabla M2-3 y en la Figura M2-6, el **ajuste fino supera a la referencia en unos 20 puntos de F1** y
hasta su peor semilla la supera. La **CNN propia apenas supera a la referencia en promedio y es muy inestable**: su
desviación duplica la del ajuste fino y su peor semilla cae a 0.289. Las curvas de la Figura M2-5 muestran por qué: la
pérdida de entrenamiento de la CNN baja sin parar mientras la de validación oscila entre 1 y 2.7, señal de que memoriza;
con 5 210 imágenes, una red desde cero no alcanza lo que la preentrenada trae de ImageNet. En el ajuste fino, la pérdida
de validación toca su mínimo en la época 4 y la parada temprana selecciona ese punto.

La búsqueda con una sola semilla tiene un **sesgo de selección**: la configuración ganadora de la CNN obtuvo 0.703 en
validación en la búsqueda, pero su media con 30 semillas es 0.609 (Figura M2-4). Con el ajuste fino, mucho más estable,
no ocurre (0.811 frente a 0.817). Es la razón para exigir 30 semillas.

![Figura M2-4](figures/m2_04_busqueda.png)

*Figura M2-4. F1 de validación de cada configuración de la búsqueda. Fuente: elaboración propia.*

![Figura M2-5](figures/m2_05_curvas_aprendizaje.png)

*Figura M2-5. Pérdida y F1 de validación por época, semilla 42. Fuente: elaboración propia.*

![Figura M2-6](figures/m2_06_semillas.png)

*Figura M2-6. F1 macro en test de las 30 semillas; la línea es la referencia. Fuente: elaboración propia.*

Por clase (Figura M2-7), el ajuste fino es más débil en "otras actividades" (F1 0.59), que funciona como cajón de sastre:
absorbe parte de "hablar" y de "giro". La referencia casi no reconoce "hablar" (recall 0.25): las características
genéricas de ImageNet no distinguen bien una mano con teléfono en la oreja de una mano en la cara.

![Figura M2-7](figures/m2_07_confusion.png)

*Figura M2-7. Matrices de confusión en test, normalizadas por fila. Fuente: elaboración propia.*

**El hallazgo principal está en el desempeño por origen** (Tabla M2-4). En el carro del origen `img_N`, el ajuste fino
logra un F1 de 0.85; en las fotos de celular en buses y carros reales, que son las que corresponden al caso de uso, los
tres modelos quedan cerca del azar (para cinco clases, alrededor de 0.20). Con solo 111 fotos de celular en
entrenamiento, el modelo aprendió el montaje de un carro concreto más que la distracción en general. Son 136 imágenes de
pocas sesiones, por lo que la cifra es ruidosa, pero la diferencia es demasiado grande para atribuirla al azar.

| Modelo | `img_N` (900 imágenes) | `celular_2024` (136 imágenes) |
|---|---|---|
| Referencia | 0.639 | 0.247 |
| CNN propia | 0.658 ± 0.120 | 0.125 ± 0.038 |
| Ajuste fino | 0.854 ± 0.054 | 0.238 ± 0.078 |

*Tabla M2-4. F1 macro en test por origen. Fuente: elaboración propia (`reports/tables/m2_por_origen.csv`).*

## 7. Interpretabilidad: Grad-CAM en 10 aciertos y 10 errores

Los ejemplos se eligieron al azar con semilla fija, dos aciertos por clase y los errores estratificados por clase real,
para no seleccionar los casos favorables (`reports/tables/m2_ejemplos_ajuste.csv` y `m2_ejemplos_cnn.csv`).

En los **aciertos del ajuste fino** (Figura M2-8), las zonas activadas corresponden al comportamiento: la mano con el
teléfono en la oreja en "hablar", las manos con el teléfono en "escribir", el torso y la cabeza girados en "giro" y las
manos sobre el volante en "segura". En sus **errores**, 6 de 10 son fotos de celular: el mapa se dispersa por el techo, las
ventanas o el fondo y no se fija en el teléfono, y casi todas terminan en "otras actividades". En dos fotos de "escribir"
el teléfono está en las manos al centro y el modelo mira el fondo a la izquierda. Los errores del origen `img_N` son más
razonables: una mano levantada junto a la ventana confunde "segura" con "otras", y una mano a la altura de las piernas
confunde "otras" con "escribir".

La **CNN propia** (Figura M2-9) también mira manos y teléfono en sus aciertos, pero confunde la posición de la mano en el
volante con un teléfono ("segura" predicha como "escribir") y en las fotos de celular se activa con el techo del vehículo:
aprende atajos de la escena. Se repiten pocos conductores porque la partición por grupos deja relativamente pocos
conductores distintos en test, lo que también explica parte de la variabilidad entre semillas.

![Figura M2-8](figures/m2_08_gradcam_ajuste.png)

*Figura M2-8. Grad-CAM del ajuste fino (semilla 42): 10 aciertos y 10 errores. Fuente: elaboración propia.*

![Figura M2-9](figures/m2_09_gradcam_cnn.png)

*Figura M2-9. Grad-CAM de la CNN propia (semilla 42): 10 aciertos y 10 errores. Fuente: elaboración propia.*

## 8. Política de alertas

Alertan escribir, hablar y otras actividades; la probabilidad de alerta es la suma de sus probabilidades. El giro no alerta
por defecto: según la documentación representa un giro normal del volante, y alertar en cada giro saturaría al conductor.
El umbral se eligió en validación minimizando el costo $C(u) = c_{fa}\thinspace FA(u) + c_{om}\thinspace OM(u)$, con un costo
de omisión 5 veces el de una falsa alarma (supuesto editable en el YAML). El umbral elegido es **0.15**, y no cambia para
razones de costo entre 2 y 10; solo con costos iguales pasaría a 0.90 (Figura M2-10).

En test, con el modelo desplegado, se detecta el 97.7 % de las distracciones, con 108 falsas alarmas y 13.5 omisiones por
cada 1 000 imágenes (precisión de la alerta 0.84; entre las 30 semillas, 125 ± 50 falsas alarmas y 19 ± 10 omisiones).
Pero en las fotos de celular hay **456 falsas alarmas por cada 1 000 imágenes**: el modelo clasifica casi todo como
"otras actividades" y alerta casi siempre. Si el giro también alertara, las falsas alarmas bajarían a 58 por 1 000, porque
el "giro" de este conjunto son sobre todo conductores mirando hacia atrás; en operación convendría combinarlo con señales
de contexto, como la direccional o el ángulo del volante. Estas cifras son por cada 1 000 imágenes, no por 1 000
situaciones independientes, porque hay fotogramas cercanos.

![Figura M2-10](figures/m2_10_alertas.png)

*Figura M2-10. Costo por umbral en validación y falsas alarmas y omisiones en test. Fuente: elaboración propia.*

## 9. Limitaciones, transferencia a Colombia y ética

- **El modelo no está listo para operar en buses.** Su desempeño en fotos reales de buses está cerca del azar; el 0.79 global
  se debe casi por completo al carro del origen mayoritario. Antes de cualquier uso habría que recolectar fotos en buses
  colombianos (de día y de noche, distintas cámaras y vehículos) y validar con ellas.
- **Procedencia incierta:** la mayor parte del conjunto no corresponde a su descripción, y las PNG de 2019 son capturas de
  un video. Hay pocos conductores y sesiones independientes, sobre todo en los orígenes de celular.
- **Las etiquetas mezclan conceptos:** "giro" incluye mirar hacia atrás y "otras" agrupa comportamientos muy distintos.
- **Privacidad y consentimiento:** fotografiar conductores exige consentimiento informado, finalidad explícita y no guardar
  las imágenes sin necesidad (la función `classify_driver` no las almacena). Las alertas deben revisarse por personas y
  acompañarse de medidas no algorítmicas: capacitación, pausas activas y protocolos de revisión.

## Referencias candidatas (verificar autores, año, título y DOI en la fuente primaria antes de integrar)

- Afridi et al. *Multi-Class Driver Behavior Image Dataset*. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1
- Artículo asociado en *Data in Brief*. https://doi.org/10.1016/j.dib.2025.111529
- Howard, A., et al. (2019). Searching for MobileNetV3. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*.
- Ioffe, S., y Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML*.
- Loshchilov, I., y Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
- Deng, J., et al. (2009). ImageNet: A large-scale hierarchical image database. *CVPR*.
- State Farm (2016). *State Farm Distracted Driver Detection* [competencia]. Kaggle.
