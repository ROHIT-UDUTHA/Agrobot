"""
Inference Module for Plant Disease Classification.

Provides functions to load the trained model, run predictions on single
images, and optionally generate Grad-CAM explainability overlays.

Usage (CLI)::

    python predict.py --image path/to/leaf.jpg
    python predict.py --image path/to/leaf.jpg --gradcam

The ``--gradcam`` flag additionally generates and saves a Grad-CAM
visualisation under ``results/gradcam/``.
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image

from config import IMG_SIZE, MODEL_PATH, CLASS_LABELS_PATH, GRADCAM_DIR

# Lazy import to avoid circular-import issues at module level
import gradcam as gradcam_module

logger = logging.getLogger(__name__)

# ─── Module-Level Cache ──────────────────────────────────────────────────────
_cached_model: Optional[tf.keras.Model] = None
_cached_class_labels: Optional[List[str]] = None


# ─── Model & Label Loading ───────────────────────────────────────────────────

def load_model_and_labels() -> Tuple[tf.keras.Model, List[str]]:
    """Load the trained Keras model and class-label list.

    Results are cached at module level so repeated calls are essentially free.

    Returns
    -------
    tuple[tf.keras.Model, list[str]]
        ``(model, class_labels)`` where *class_labels* is an ordered list of
        human-readable class names.

    Raises
    ------
    FileNotFoundError
        If the model or label file does not exist.
    """
    global _cached_model, _cached_class_labels

    if _cached_model is not None and _cached_class_labels is not None:
        return _cached_model, _cached_class_labels

    # ── Load model ────────────────────────────────────────────────────────
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Please train the model first."
        )
    logger.info("Loading model from %s …", MODEL_PATH)
    _cached_model = tf.keras.models.load_model(MODEL_PATH)
    logger.info("Model loaded successfully.")

    # ── Load class labels ─────────────────────────────────────────────────
    if not os.path.isfile(CLASS_LABELS_PATH):
        raise FileNotFoundError(
            f"Class labels file not found at {CLASS_LABELS_PATH}. "
            "Please ensure training has completed."
        )
    with open(CLASS_LABELS_PATH, "r", encoding="utf-8") as fh:
        _cached_class_labels = json.load(fh)
    logger.info(
        "Loaded %d class labels from %s", len(_cached_class_labels), CLASS_LABELS_PATH
    )

    return _cached_model, _cached_class_labels


# ─── Prediction ──────────────────────────────────────────────────────────────

def predict(
    image_path: str,
    model: Optional[tf.keras.Model] = None,
    class_labels: Optional[List[str]] = None,
) -> Dict:
    """Run inference on a single image.

    Parameters
    ----------
    image_path : str
        Path to the input image.
    model : tf.keras.Model, optional
        Pre-loaded model.  If *None*, :func:`load_model_and_labels` is called.
    class_labels : list[str], optional
        Ordered class names.  If *None*, loaded alongside the model.

    Returns
    -------
    dict
        ``{
            "prediction": str,
            "confidence": float,        # percentage, e.g. 96.4
            "top_predictions": [
                {"class": str, "score": float},
                …
            ]
        }``
        ``top_predictions`` contains the top-3 classes sorted by descending
        score.
    """
    if model is None or class_labels is None:
        model, class_labels = load_model_and_labels()

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # ── Load & preprocess ─────────────────────────────────────────────────
    img = keras_image.load_img(image_path, target_size=IMG_SIZE)
    img_array = keras_image.img_to_array(img)  # float32 0-255
    img_batch = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)

    # The model includes its own preprocessing (preprocess_input + augment),
    # so we feed raw 0-255 float32 values.

    # ── Inference ─────────────────────────────────────────────────────────
    preds = model.predict(img_batch, verbose=0)
    pred_scores = preds[0]  # shape: (num_classes,)

    # Top-3 predictions
    top3_indices = np.argsort(pred_scores)[::-1][:3]
    top_predictions = [
        {
            "class": class_labels[int(idx)],
            "score": round(float(pred_scores[idx]) * 100.0, 2),
        }
        for idx in top3_indices
    ]

    best_idx = int(top3_indices[0])
    result: Dict = {
        "prediction": class_labels[best_idx],
        "confidence": round(float(pred_scores[best_idx]) * 100.0, 2),
        "top_predictions": top_predictions,
    }

    logger.info(
        "Prediction: %s (%.2f%%)", result["prediction"], result["confidence"]
    )
    return result


# ─── Prediction + Grad-CAM ───────────────────────────────────────────────────

def predict_with_gradcam(
    image_path: str,
    model: Optional[tf.keras.Model] = None,
    class_labels: Optional[List[str]] = None,
) -> Dict:
    """Run inference **and** generate a Grad-CAM overlay.

    Returns the same dict as :func:`predict` with an additional key
    ``gradcam_overlay`` (a BGR ``np.ndarray``).

    Parameters
    ----------
    image_path : str
        Path to the input image.
    model : tf.keras.Model, optional
        Pre-loaded model.
    class_labels : list[str], optional
        Ordered class names.

    Returns
    -------
    dict
        Prediction dict augmented with ``gradcam_overlay``.
    """
    if model is None or class_labels is None:
        model, class_labels = load_model_and_labels()

    # Standard prediction
    result = predict(image_path, model=model, class_labels=class_labels)

    # Grad-CAM overlay
    gcam_result = gradcam_module.apply_gradcam(
        image_path, model, class_labels=class_labels
    )
    result["gradcam_overlay"] = gcam_result["overlay"]

    return result


# ─── CLI ──────────────────────────────────────────────────────────────────────

def _format_results(result: Dict) -> str:
    """Pretty-print prediction results for the terminal."""
    lines = [
        "",
        "=" * 56,
        "  Plant Disease Classification — Prediction Results",
        "=" * 56,
        "",
        f"  Predicted Class : {result['prediction']}",
        f"  Confidence      : {result['confidence']:.2f}%",
        "",
        "  Top-3 Predictions:",
        "  " + "-" * 42,
    ]
    for i, entry in enumerate(result["top_predictions"], start=1):
        lines.append(f"    {i}. {entry['class']:<35s} {entry['score']:6.2f}%")
    lines.append("  " + "-" * 42)
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """CLI entry-point."""
    parser = argparse.ArgumentParser(
        description="Plant Disease Classification — Predict from a leaf image."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input leaf image.",
    )
    parser.add_argument(
        "--gradcam",
        action="store_true",
        default=False,
        help="Generate and save a Grad-CAM visualisation.",
    )
    args = parser.parse_args()

    # Set up basic logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    )

    image_path = os.path.abspath(args.image)
    if not os.path.isfile(image_path):
        print(f"[ERROR] Image file not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    model, class_labels = load_model_and_labels()

    if args.gradcam:
        result = predict_with_gradcam(image_path, model=model, class_labels=class_labels)

        # Save Grad-CAM overlay
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        save_path = os.path.join(GRADCAM_DIR, f"{base_name}_gradcam.png")
        gradcam_module.save_gradcam(result["gradcam_overlay"], save_path)
        print(f"\n  Grad-CAM overlay saved to: {save_path}")
    else:
        result = predict(image_path, model=model, class_labels=class_labels)

    print(_format_results(result))


if __name__ == "__main__":
    main()
