"""
evaluate.py — Standalone Evaluation for the Plant Disease Classifier
=====================================================================
Loads the best saved model and class labels, runs inference on the
held-out test set, and produces:
  • Per-class and macro precision / recall / F1-score
  • sklearn classification report  → results/classification_report.txt
  • Confusion-matrix heatmap       → results/confusion_matrix.png

All paths and settings are imported from config.py.

Usage:
    python evaluate.py
"""

# ── Standard library ─────────────────────────────────────────────────────────
import json
import os
import sys
import warnings

# ── Third-party ──────────────────────────────────────────────────────────────
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ── Project configuration ───────────────────────────────────────────────────
from config import (
    TEST_DIR,
    MODEL_PATH,
    CLASS_LABELS_PATH,
    RESULTS_DIR,
    IMG_SIZE,
    BATCH_SIZE,
)

# ── Suppress non-critical warnings for cleaner output ────────────────────────
warnings.filterwarnings("ignore", category=UserWarning)


# ═════════════════════════════════════════════════════════════════════════════
# HELPER UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def _load_model():
    """
    Load the Keras model from ``MODEL_PATH``.
    Exits with an informative error if the file does not exist.

    Returns:
        tf.keras.Model: The loaded model.
    """
    if not os.path.exists(MODEL_PATH):
        print(f"\n  ✗ Model file not found: {MODEL_PATH}")
        print("    Please run train.py first to train and save the model.")
        sys.exit(1)

    print(f"  Loading model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"  ✓ Model loaded — {model.count_params():,} parameters")
    return model


def _load_class_labels():
    """
    Load the ordered class-label list from ``CLASS_LABELS_PATH``.
    Exits with an informative error if the file does not exist.

    Returns:
        list[str]: Ordered class names.
    """
    if not os.path.exists(CLASS_LABELS_PATH):
        print(f"\n  ✗ Class labels file not found: {CLASS_LABELS_PATH}")
        print("    Please run train.py first to generate class_labels.json.")
        sys.exit(1)

    with open(CLASS_LABELS_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    print(f"  ✓ Loaded {len(class_names)} class labels from: {CLASS_LABELS_PATH}")
    return class_names


def _load_test_dataset():
    """
    Load the test dataset from ``TEST_DIR`` using
    ``tf.keras.utils.image_dataset_from_directory``.

    No train/val split is applied — the entire directory is used for evaluation.

    Returns:
        tf.data.Dataset: The test dataset.
    """
    print(f"  Loading test data from: {TEST_DIR}")

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,  # Deterministic order for reproducible reports
    )

    test_ds = test_ds.cache().prefetch(tf.data.AUTOTUNE)

    num_batches = tf.data.experimental.cardinality(test_ds).numpy()
    print(f"  ✓ Test batches: {num_batches}")
    return test_ds


# ═════════════════════════════════════════════════════════════════════════════
# EVALUATION LOGIC
# ═════════════════════════════════════════════════════════════════════════════

def generate_predictions(model, test_ds):
    """
    Run inference over the entire test set and collect ground-truth labels
    alongside predicted labels.

    Args:
        model: The loaded Keras model.
        test_ds: The test tf.data.Dataset.

    Returns:
        tuple: (y_true, y_pred) — 1-D numpy arrays of integer class indices.
    """
    print("\n  Generating predictions …")

    y_true = []
    y_pred = []

    for batch_idx, (images, labels) in enumerate(test_ds):
        predictions = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(predictions, axis=1))

        # Progress feedback every 10 batches
        if (batch_idx + 1) % 10 == 0:
            print(f"    Processed {batch_idx + 1} batches …")

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    print(f"  ✓ Predictions complete — {len(y_true)} samples evaluated")
    return y_true, y_pred


def compute_and_print_metrics(y_true, y_pred, class_names):
    """
    Compute and print overall + per-class classification metrics.

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        class_names: Ordered list of class name strings.

    Returns:
        str: The full sklearn classification report string.
    """
    print("\n" + "=" * 70)
    print("  CLASSIFICATION METRICS")
    print("=" * 70)

    # ── Overall (macro-averaged) metrics ─────────────────────────────────
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print(f"\n  Overall Accuracy      : {accuracy:.4f}")
    print(f"  Macro Precision       : {precision_macro:.4f}")
    print(f"  Macro Recall          : {recall_macro:.4f}")
    print(f"  Macro F1-Score        : {f1_macro:.4f}")

    # ── Per-class metrics ────────────────────────────────────────────────
    precision_per = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per = f1_score(y_true, y_pred, average=None, zero_division=0)

    print(f"\n  {'Class':<35} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("  " + "-" * 67)
    for idx, name in enumerate(class_names):
        print(f"  {name:<35} {precision_per[idx]:>10.4f} {recall_per[idx]:>10.4f} {f1_per[idx]:>10.4f}")

    # ── Full sklearn report ──────────────────────────────────────────────
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4
    )
    print("\n  Full Classification Report:")
    print("  " + "-" * 66)
    for line in report.split("\n"):
        print(f"  {line}")

    return report


def save_classification_report(report, accuracy):
    """
    Write the classification report to a text file.

    Args:
        report: The sklearn classification report string.
        accuracy: Overall accuracy as a float.
    """
    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Plant Disease Classification — Test-Set Evaluation Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Overall Accuracy : {accuracy:.4f}\n\n")
        f.write(report)

    print(f"\n  ✓ Classification report saved → {report_path}")


def save_confusion_matrix(y_true, y_pred, class_names):
    """
    Generate and save a confusion-matrix heatmap using seaborn with a dark
    background style.

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        class_names: Ordered list of class name strings.
    """
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    num_classes = len(class_names)

    print(f"\n  Generating confusion matrix heatmap …")

    cm = confusion_matrix(y_true, y_pred)

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(max(14, num_classes), max(12, num_classes - 2)))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="magma",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
    )

    ax.set_xlabel("Predicted Label", fontsize=13, labelpad=10)
    ax.set_ylabel("True Label", fontsize=13, labelpad=10)
    ax.set_title("Confusion Matrix — Test Set Evaluation",
                 fontsize=15, fontweight="bold", pad=15)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=200, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"  ✓ Confusion matrix saved → {cm_path}")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def main():
    """Run the full standalone evaluation pipeline."""

    print("\n" + "═" * 70)
    print("  🌿  PLANT DISEASE CLASSIFIER — STANDALONE EVALUATION")
    print("═" * 70)
    print(f"  TensorFlow version : {tf.__version__}")
    print(f"  GPUs available     : {len(tf.config.list_physical_devices('GPU'))}")

    # ── 1. Load saved model ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  STEP 1 — Loading Saved Model & Labels")
    print("=" * 70)

    model = _load_model()
    class_names = _load_class_labels()

    # ── 2. Load test dataset ─────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  STEP 2 — Loading Test Dataset")
    print("=" * 70)

    test_ds = _load_test_dataset()

    # ── 3. Generate predictions ──────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  STEP 3 — Running Inference")
    print("=" * 70)

    y_true, y_pred = generate_predictions(model, test_ds)

    # ── 4. Compute & print metrics ───────────────────────────────────────
    report = compute_and_print_metrics(y_true, y_pred, class_names)

    # ── 5. Save classification report ────────────────────────────────────
    accuracy = accuracy_score(y_true, y_pred)
    save_classification_report(report, accuracy)

    # ── 6. Save confusion matrix ─────────────────────────────────────────
    save_confusion_matrix(y_true, y_pred, class_names)

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  🏁  EVALUATION COMPLETE")
    print("═" * 70)
    print(f"  Samples evaluated  : {len(y_true)}")
    print(f"  Overall accuracy   : {accuracy:.4f}")
    print(f"  Report saved to    : {os.path.join(RESULTS_DIR, 'classification_report.txt')}")
    print(f"  Confusion matrix   : {os.path.join(RESULTS_DIR, 'confusion_matrix.png')}")
    print("═" * 70 + "\n")


if __name__ == "__main__":
    main()
