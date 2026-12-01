# Módulo M2: detección de distracción del conductor (P3)

Clasifica una foto del conductor en cinco clases (`safe_driving`, `turning`, `texting_phone`, `talking_phone`,
`other_activities`) y decide si se genera una alerta. Compara tres enfoques bajo el mismo protocolo:
regresión logística sobre características de MobileNetV3-Large congelada (referencia), una CNN propia entrenada
desde cero y el ajuste fino de MobileNetV3-Large.

## Uso en la app (P5)

```python
from transport_ai.vision.infer import classify_driver
r = classify_driver(open("foto.jpg", "rb").read(), alert_threshold=0.15)
r["class_name"], r["class_probabilities"], r["alert_probability"], r["alert_bool"], r["gradcam_image"]
```

- Entrada: bytes de una imagen JPG o PNG (se aplica la rotación EXIF y se convierte a RGB de 224 × 224).
- `alert_threshold` entre 0 y 1; si se omite, usa `alertas.umbral` de `configs/vision.yaml` (0.15, elegido en validación).
- `alert_probability` = suma de las probabilidades de `alertas.clases_alerta` (escribir, hablar y otras actividades;
  el giro no alerta por defecto).
- `gradcam_image` es una imagen PIL de 224 × 224 con el mapa Grad-CAM superpuesto.
- Carga `artifacts/vision/ajuste.pt` una sola vez (caché) y no reentrena. Funciona en CPU.
- Ejemplo real: `artifacts/vision/ejemplo_entrada.jpg` → `ejemplo_salida.json` y `ejemplo_gradcam.png`.

## Comandos (desde la raíz del repositorio)

| Comando | Qué hace | Tiempo aprox. (GTX 1050 Ti) |
|---|---|---|
| `python -m transport_ai.vision.cli particion` | Auditoría (corruptos, SHA-256, dHash, EXIF) y partición por grupos sin fuga | 35 s |
| `python -m transport_ai.vision.cli preprocesar` | Imágenes a 224 × 224 en `data/processed/vision/224` | 70 s |
| `python -m transport_ai.vision.cli referencia` | Extractor congelado + logística, C elegido en validación | 40 s |
| `python -m transport_ai.vision.cli buscar --familia cnn` (o `ajuste`) | Búsqueda aleatoria de hiperparámetros, una semilla, sin tocar test | 41 min / 17 min |
| `python -m transport_ai.vision.cli semillas --familia cnn` (o `ajuste`) | 30 semillas de la configuración elegida; evalúa en test | 2.0 h / 1.7 h |
| `python -m transport_ai.vision.cli reporte` | Tablas y figuras desde los resultados guardados | 20 s |
| `python -m transport_ai.vision.cli alertas` | Política de alertas: umbral por costo en validación | 3 s |
| `python -m transport_ai.vision.cli fuga` | Partición aleatoria frente a partición por grupos | 4.5 min |
| `python -m transport_ai.vision.cli demo` | Corrida breve real (CNN, 1 época, 10 % de los datos) | 12 s |

Todos aceptan `--config ruta.yaml`; los parámetros (umbral de duplicados, fracciones, espacios de búsqueda,
semillas, costos y clases de alerta) se cambian en `configs/vision.yaml` sin tocar el código.
La búsqueda y las semillas son reanudables: si se interrumpen, continúan donde iban.

## Datos y partición

- Fuente: Multi-Class Driver Behavior Image Dataset, Mendeley Data, DOI 10.17632/mzb4b6dff3.1 (descargado el 2026-11-29).
- Crudos en `data/raw/vision/` (no versionados). Procesados en `data/processed/vision/224/` (versionados).
- `data/manifests/vision_splits.csv`: una fila por imagen con origen, SHA-256, dHash, grupo y partición.
- `data/manifests/vision_auditoria.json`: 494 grupos, 0 grupos que cruzan particiones, 0 % de imágenes de val o
  test con un casi-duplicado (≤ 5 bits de dHash) en train.

## Modelos guardados (`artifacts/vision/`)

| Archivo | Modelo | Semilla |
|---|---|---|
| `ajuste.pt` | MobileNetV3-Large con ajuste fino (el que usa la app) | 42, fijada antes de ver test |
| `cnn.pt` | CNN propia | 42 |
| `referencia_logistica.joblib` | Escalador + regresión logística sobre MobileNetV3 congelada | determinista |

## Pruebas

`python -m pytest tests/unit/test_vision_*.py -q` (18 pruebas: auditoría, partición, preprocesamiento,
arquitecturas, entrenamiento y contrato de `classify_driver`).
