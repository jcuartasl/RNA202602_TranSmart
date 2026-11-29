"""Utilidades compartidas y contratos mock para TranSmart AI."""

from transport_ai.common.logging_utils import log_metrics, setup_logging
from transport_ai.common.metrics import coverage, mae, mase, pinball_loss, rmse
from transport_ai.common.mocks import (
    ALERT_CLASSES,
    DESTINATIONS,
    DRIVER_CLASSES,
    DRIVER_CLASS_LABELS,
    MAX_IMAGE_BYTES,
    MODEL_METADATA,
    ROUTES,
    USER_HISTORIES,
    classify_driver,
    forecast,
    generate_sample_driver_image,
    historical_demand,
    plan_operations,
    recommend,
)
from transport_ai.common.paths import (
    ARTIFACTS,
    CONFIGS,
    DATA_PROCESSED,
    EXPERIMENTS,
    FIGURES,
    TABLES,
)
from transport_ai.common.seeds import SEEDS, set_seed
from transport_ai.common.serialization import load_checkpoint, save_checkpoint

__all__ = [
    "ALERT_CLASSES",
    "ARTIFACTS",
    "CONFIGS",
    "DATA_PROCESSED",
    "DESTINATIONS",
    "DRIVER_CLASSES",
    "DRIVER_CLASS_LABELS",
    "EXPERIMENTS",
    "FIGURES",
    "MAX_IMAGE_BYTES",
    "MODEL_METADATA",
    "ROUTES",
    "SEEDS",
    "TABLES",
    "USER_HISTORIES",
    "classify_driver",
    "coverage",
    "forecast",
    "generate_sample_driver_image",
    "historical_demand",
    "load_checkpoint",
    "log_metrics",
    "mae",
    "mase",
    "pinball_loss",
    "plan_operations",
    "recommend",
    "rmse",
    "save_checkpoint",
    "set_seed",
    "setup_logging",
]
