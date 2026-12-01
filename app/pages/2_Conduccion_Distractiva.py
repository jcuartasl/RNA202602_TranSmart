from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from app.ui_theme import apply_transmart_theme, render_sidebar_footer
from transport_ai.common.mocks import MAX_IMAGE_BYTES, generate_sample_driver_image
from transport_ai.vision.infer import classify_driver

VISION_CONFIG = ROOT_DIR / "configs/vision.yaml"
VISION_MODEL = ROOT_DIR / "artifacts/vision/ajuste.pt"
SAMPLE_IMAGE = ROOT_DIR / "artifacts/vision/ejemplo_entrada.jpg"

VISION_CLASS_LABELS: dict[str, str] = {
    "safe_driving": "Conducción segura",
    "turning": "Giro / maniobra",
    "texting_phone": "Escribir en teléfono",
    "talking_phone": "Hablar por teléfono",
    "other_activities": "Otra actividad / distracción",
}

st.set_page_config(
    page_title="M2 · Conducción Distractiva | TranSmart AI",
    page_icon="📷",
    layout="wide",
)

apply_transmart_theme()
render_sidebar_footer()

st.title("📷 Módulo 2: Detección de Conducción Distractiva")

st.warning(
    "**Uso experimental y privacidad:** Esta herramienta es de apoyo analítico y **no sustituye "
    "supervisión humana ni normativa vial**. Las imágenes cargadas se procesan en memoria y **no se "
    "almacenan en disco**.",
    icon="⚠️",
)

missing = [
    str(p.relative_to(ROOT_DIR))
    for p in (VISION_CONFIG, VISION_MODEL)
    if not p.exists()
]
if missing:
    st.error("Faltan artefactos requeridos para M2 (P3): " + ", ".join(f"`{m}`" for m in missing))
    st.stop()

left_ctrl, right_ctrl = st.columns([1.4, 1.0])

with left_ctrl:
    uploaded_file = st.file_uploader(
        "Subir imagen de cabina (JPG/PNG · máx. 5 MB)",
        type=["jpg", "jpeg", "png"],
    )
    use_demo_img = st.checkbox(
        "Usar imagen de ejemplo del repositorio si no he subido una",
        value=True,
    )

with right_ctrl:
    alert_threshold = st.slider(
        "Umbral de alerta (probabilidad de distracción)",
        min_value=0.05,
        max_value=0.95,
        value=0.15,
        step=0.05,
        help="Valor por defecto calibrado en validación (P3): 0.15.",
    )

image_bytes: bytes | None = None
if uploaded_file is not None:
    if uploaded_file.size > MAX_IMAGE_BYTES:
        st.error("El archivo supera el límite de 5 MB. Por favor sube una imagen más liviana.")
    else:
        image_bytes = uploaded_file.getvalue()
elif use_demo_img:
    image_bytes = SAMPLE_IMAGE.read_bytes() if SAMPLE_IMAGE.exists() else generate_sample_driver_image()

if image_bytes is None:
    st.info("Sube una imagen JPG o PNG (o activa la imagen de ejemplo) para ejecutar el análisis.")
else:
    try:
        result = classify_driver(image_bytes=image_bytes, alert_threshold=alert_threshold)
    except ValueError as err:
        st.error(f"No se pudo procesar la imagen: {err}")
    except Exception as exc:
        st.error(f"Error al ejecutar inferencia de M2 (P3): {exc}")
    else:
        pred_label = VISION_CLASS_LABELS.get(result["class_name"], result["class_name"])
        kpi1, kpi2, kpi3 = st.columns(3)
        kpi1.metric("Clase predicha", pred_label)
        kpi2.metric("Probabilidad de alerta", f"{result['alert_probability']:.1%}")
        kpi3.metric(
            "Decisión operativa",
            "🚨 ALERTA ACTIVA" if result["alert_bool"] else "✅ Sin alerta",
            delta=f"Umbral {alert_threshold:.0%}",
        )

        img_col1, img_col2 = st.columns(2, gap="medium")
        with img_col1:
            st.image(image_bytes, caption="Imagen analizada (en memoria)", use_container_width=True)
        with img_col2:
            st.image(
                result["gradcam_image"],
                caption=f"Mapa de atención Grad-CAM ({result.get('model_version', 'P3')})",
                use_container_width=True,
            )

        st.subheader("Distribución de probabilidades por clase")
        probs_df = pd.DataFrame(
            [
                {
                    "Clase": VISION_CLASS_LABELS.get(cls, cls),
                    "Probabilidad": prob,
                }
                for cls, prob in result["class_probabilities"].items()
            ]
        ).set_index("Clase")
        st.bar_chart(probs_df, use_container_width=True)
