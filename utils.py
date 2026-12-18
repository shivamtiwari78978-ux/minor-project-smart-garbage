"""Image preprocessing, MobileNetV2 waste inference, and municipal bin mapping."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from database import BLUE_BIN, RED_BIN

CLASS_NAMES: tuple[str, ...] = (
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
)
TARGET_SIZE: tuple[int, int] = (224, 224)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "model" / "waste_classifier.h5"

BIN_CLASS_MAP: dict[str, str] = {
    "cardboard": BLUE_BIN,
    "glass": BLUE_BIN,
    "metal": BLUE_BIN,
    "paper": BLUE_BIN,
    "plastic": BLUE_BIN,
    "trash": RED_BIN,
}

CLASS_DISPLAY_META: dict[str, dict[str, str]] = {
    "cardboard": {"label": "Cardboard", "icon": "📦"},
    "glass": {"label": "Glass", "icon": "🍾"},
    "metal": {"label": "Metal", "icon": "🥫"},
    "paper": {"label": "Paper", "icon": "📄"},
    "plastic": {"label": "Plastic", "icon": "🧴"},
    "trash": {"label": "Trash (General Reject)", "icon": "🗑️"},
}

BIN_DETAILS: dict[str, dict[str, str]] = {
    BLUE_BIN: {
        "bin_type": BLUE_BIN,
        "short_name": "Blue Bin",
        "category": "Dry Recyclable",
        "color": "#2563EB",
        "badge_bg": "rgba(37, 99, 235, 0.14)",
        "border_color": "rgba(59, 130, 246, 0.55)",
        "icon": "♻️",
        "instruction": (
            "Ensure the item is dry and free of food residue, flatten if bulky, "
            "and place it into the Blue Bin (Dry Recyclable)."
        ),
    },
    RED_BIN: {
        "bin_type": RED_BIN,
        "short_name": "Red Bin",
        "category": "Non-Recyclable / Reject",
        "color": "#DC2626",
        "badge_bg": "rgba(220, 38, 38, 0.14)",
        "border_color": "rgba(239, 68, 68, 0.55)",
        "icon": "🚯",
        "instruction": (
            "Non-recyclable or contaminated material detected. Dispose securely "
            "into the Red Bin (Non-Recyclable / Reject) for municipal processing."
        ),
    },
}


@st.cache_resource(show_spinner="Loading CNN waste classification model...")
def load_waste_model(
    model_path: str = str(DEFAULT_MODEL_PATH),
) -> tuple[Any | None, dict[str, Any]]:
    """Load the trained Keras MobileNetV2 model once, or report fallback mock mode."""
    resolved = Path(model_path)
    if not resolved.is_file():
        return None, {
            "loaded": False,
            "mode": "mock",
            "model_path": str(resolved),
            "message": (
                f"Trained model file `{resolved.name}` was not found at "
                "`model/waste_classifier.h5`. Running with deterministic demo fallback "
                "predictions so the full dashboard workflow can be tested."
            ),
        }

    try:
        # Suppress verbose TensorFlow C++ informational logs in Streamlit output.
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        model = tf.keras.models.load_model(str(resolved), compile=False)
        return model, {
            "loaded": True,
            "mode": "mobilenetv2",
            "model_path": str(resolved),
            "message": "MobileNetV2 CNN model loaded and ready for inference.",
        }
    except Exception as exc:  # noqa: BLE001
        return None, {
            "loaded": False,
            "mode": "mock",
            "model_path": str(resolved),
            "message": (
                f"Failed to load `{resolved.name}` ({exc}). "
                "Falling back to deterministic demo predictor."
            ),
        }


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Normalize a PIL image to a (1, 224, 224, 3) float32 tensor in [0, 1]."""
    oriented = ImageOps.exif_transpose(image).convert("RGB")
    resized = oriented.resize(TARGET_SIZE, Image.Resampling.BILINEAR)
    img_array = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)


def compute_image_digest(image: Image.Image) -> str:
    """Generate a stable digest for an uploaded or captured image across reruns."""
    oriented = ImageOps.exif_transpose(image).convert("RGB")
    thumb = oriented.resize((64, 64), Image.Resampling.BILINEAR)
    return hashlib.sha256(thumb.tobytes()).hexdigest()[:16]


def _normalize_probabilities(raw_scores: np.ndarray) -> np.ndarray:
    """Ensure model outputs form a valid probability distribution summing to 1."""
    scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    if np.any(scores < 0.0) or not np.isclose(np.sum(scores), 1.0, atol=1e-2):
        shifted = scores - np.max(scores)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores)
    total = float(np.sum(scores))
    return scores / total if total > 0.0 else np.full_like(scores, 1.0 / len(scores))


def _mock_predict(img_batch: np.ndarray) -> np.ndarray:
    """Deterministic fallback predictor seeded by image pixel content."""
    quantized = np.clip((img_batch[0] * 255.0), 0, 255).astype(np.uint8)
    seed_bytes = hashlib.sha256(quantized[::4, ::4, :].tobytes()).digest()
    seed = int.from_bytes(seed_bytes[:8], byteorder="little", signed=False)
    rng = np.random.default_rng(seed)

    winner_idx = int(rng.integers(0, len(CLASS_NAMES)))
    logits = rng.uniform(-1.2, 0.4, size=len(CLASS_NAMES))
    logits[winner_idx] = float(rng.uniform(2.6, 4.1))
    return _normalize_probabilities(logits)


def get_bin_info(waste_class: str) -> dict[str, str]:
    """Map a predicted waste class to its municipal bin metadata."""
    normalized = waste_class.strip().lower()
    bin_type = BIN_CLASS_MAP.get(normalized, RED_BIN)
    return dict(BIN_DETAILS[bin_type])


def predict_waste(image: Image.Image, model: Any | None = None) -> dict[str, Any]:
    """Run preprocessing and classification (CNN or fallback) on a PIL image."""
    img_batch = preprocess_image(image)
    is_mock = model is None

    if not is_mock:
        raw_preds = model.predict(img_batch, verbose=0)[0]
        probs = _normalize_probabilities(raw_preds)
    else:
        probs = _mock_predict(img_batch)

    if len(probs) != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} output classes, got {len(probs)}."
        )

    best_idx = int(np.argmax(probs))
    waste_class = CLASS_NAMES[best_idx]
    confidence = float(probs[best_idx])

    probabilities = {
        cls_name: float(probs[idx]) for idx, cls_name in enumerate(CLASS_NAMES)
    }
    sorted_probabilities = dict(
        sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    )

    return {
        "waste_class": waste_class,
        "confidence": confidence,
        "probabilities": sorted_probabilities,
        "bin_info": get_bin_info(waste_class),
        "is_mock": is_mock,
    }
