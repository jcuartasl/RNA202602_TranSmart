from __future__ import annotations

from pathlib import Path
from PIL import Image
from streamlit.testing.v1 import AppTest

from transport_ai.vision.infer import classify_driver

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_IMAGE = REPO_ROOT / "artifacts/vision/ejemplo_entrada.jpg"


def test_m2_p3_classify_driver_real_inference() -> None:
    image_bytes = SAMPLE_IMAGE.read_bytes()
    res_low = classify_driver(image_bytes, alert_threshold=0.0)
    res_high = classify_driver(image_bytes, alert_threshold=1.0)

    assert len(res_low["class_probabilities"]) == 5
    assert abs(sum(res_low["class_probabilities"].values()) - 1.0) < 1e-4
    assert res_low["alert_bool"] is True
    assert res_high["alert_bool"] == (res_high["alert_probability"] >= 1.0)
    assert isinstance(res_low["gradcam_image"], Image.Image)


def test_streamlit_page2_uses_real_m2_pipeline() -> None:
    at = AppTest.from_file(str(REPO_ROOT / "app/pages/2_Conduccion_Distractiva.py"))
    at.run(timeout=30)
    assert not at.exception
    assert len(at.metric) == 3
