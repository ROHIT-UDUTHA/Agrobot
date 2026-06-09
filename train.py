"""
train.py — Plant Disease Classification Training Pipeline
==========================================================
Two-phase transfer-learning pipeline built on EfficientNetB0:
  Phase 1: Feature extraction (base frozen)
  Phase 2: Fine-tuning (top layers unfrozen)

All hyperparameters, paths, and class metadata are imported from config.py.

Usage:
    python train.py
"""

# ── Standard library ─────────────────────────────────────────────────────────
import json
import time
import warnings

# ── Third-party ──────────────────────────────────────────────────────────────
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — safe for headless servers
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

# ── Project configuration ───────────────────────────────────────────────────
from config import (
    TRAIN_DIR,
    TEST_DIR,
    MODEL_PATH,
    HISTORY_PATH,
    CLASS_LABELS_PATH,
    RESULTS_DIR,
    IMG_SIZE,
    IMG_SHAPE,
    BATCH_SIZE,
    VALIDATION_SPLIT,
    SEED,
    PHASE1_EPOCHS,
    PHASE1_LR,
    PHASE2_EPOCHS,
    PHASE2_LR,
    FINE_TUNE_AT,
    ROTATION_FACTOR,
    ZOOM_FACTOR,
    BRIGHTNESS_FACTOR,
    CONTRAST_FACTOR,
    EARLY_STOP_PATIENCE,
    REDUCE_LR_PATIENCE,
    REDUCE_LR_FACTOR,
    CLASS_NAMES,
    NUM_CLASSES,
)

# ── Suppress non-critical warnings for cleaner output ────────────────────────
warnings.filterwarnings("ignore", category=UserWarning)


# ═════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

def load_datasets():
    """
    Load training, validation, and test datasets using
    ``tf.keras.utils.image_dataset_from_directory``.

    The training directory is split into training (80 %) and validation (20 %)
    subsets using a fixed seed for reproducibility.  Both splits are cached and
    prefetched for throughput.  The test set is loaded separately with no split.

    Returns:
        tuple: (train_ds, val_ds, test_ds) — tf.data.Dataset objects.
    """
    print("\n" + "=" * 70)
    print("  STEP 1 — Loading Datasets")
    print("=" * 70)
    print(f"  Train directory : {TRAIN_DIR}")
    print(f"  Test directory  : {TEST_DIR}")
    print(f"  Image size      : {IMG_SIZE}")
    print(f"  Batch size      : {BATCH_SIZE}")
    print(f"  Validation split: {VALIDATION_SPLIT}")
    print(f"  Random seed     : {SEED}")

    # ── Training subset ──────────────────────────────────────────────────
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=SEED,
    )

    # ── Validation subset ────────────────────────────────────────────────
    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
    )

    # ── Test set (no split) ──────────────────────────────────────────────
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,  # Deterministic ordering for evaluation
    )

    # ── Performance optimisation: cache + prefetch ───────────────────────
    train_ds = train_ds.cache().prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.cache().prefetch(tf.data.AUTOTUNE)

    print(f"\n  [+] Training batches   : {tf.data.experimental.cardinality(train_ds).numpy()}")
    print(f"  [+] Validation batches : {tf.data.experimental.cardinality(val_ds).numpy()}")
    print(f"  [+] Test batches       : {tf.data.experimental.cardinality(test_ds).numpy()}")
    print(f"  [+] Number of classes  : {NUM_CLASSES}")
    print(f"  [+] Class names        : {CLASS_NAMES}")

    return train_ds, val_ds, test_ds


# ═════════════════════════════════════════════════════════════════════════════
# 2. DATA AUGMENTATION LAYER
# ═════════════════════════════════════════════════════════════════════════════

def build_augmentation_layer():
    """
    Build a ``tf.keras.Sequential`` data-augmentation block that is applied
    **only during training** (all layers respect the ``training`` flag).

    Returns:
        tf.keras.Sequential: The augmentation pipeline.
    """
    print("\n" + "=" * 70)
    print("  STEP 2 — Building Data Augmentation Layer")
    print("=" * 70)
    print(f"  RandomFlip        : horizontal")
    print(f"  RandomRotation    : {ROTATION_FACTOR}")
    print(f"  RandomZoom        : {ZOOM_FACTOR}")
    print(f"  RandomBrightness  : {BRIGHTNESS_FACTOR}")
    print(f"  RandomContrast    : {CONTRAST_FACTOR}")

    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(ROTATION_FACTOR),
            tf.keras.layers.RandomZoom(ZOOM_FACTOR),
            tf.keras.layers.RandomBrightness(BRIGHTNESS_FACTOR),
            tf.keras.layers.RandomContrast(CONTRAST_FACTOR),
        ],
        name="data_augmentation",
    )

    print("  [+] Augmentation layer built successfully.")
    return augmentation


# ═════════════════════════════════════════════════════════════════════════════
# 3. MODEL ARCHITECTURE (Functional API)
# ═════════════════════════════════════════════════════════════════════════════

def build_model(augmentation):
    """
    Build the full classification model using the Keras Functional API:

        Input → preprocess_input → augmentation → EfficientNetB0
              → GlobalAveragePooling2D → BatchNorm → Dropout(0.3)
              → Dense(256, relu) → BatchNorm → Dropout(0.3)
              → Dense(NUM_CLASSES, softmax)

    The augmentation block is active only during training.

    Args:
        augmentation: A ``tf.keras.Sequential`` augmentation layer.

    Returns:
        tuple: (model, base_model) so we can freeze/unfreeze later.
    """
    print("\n" + "=" * 70)
    print("  STEP 3 — Building Model Architecture")
    print("=" * 70)

    # ── Pre-trained backbone ─────────────────────────────────────────────
    base_model = tf.keras.applications.EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=IMG_SHAPE,
    )
    base_model.trainable = False  # Frozen for Phase 1
    print(f"  [+] EfficientNetB0 loaded — {len(base_model.layers)} layers (frozen)")

    # ── Functional API graph ─────────────────────────────────────────────
    inputs = tf.keras.Input(shape=IMG_SHAPE, name="input_image")

    # EfficientNet-specific preprocessing (scales pixels to expected range)
    x = tf.keras.applications.efficientnet.preprocess_input(inputs)

    # Augmentation (only active during training)
    x = augmentation(x, training=True)

    # Feature extraction backbone
    x = base_model(x, training=False)

    # Classification head
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.BatchNormalization(name="bn_1")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout_1")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="dense_256")(x)
    x = tf.keras.layers.BatchNormalization(name="bn_2")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout_2")(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="PlantDiseaseClassifier")

    print(f"  [+] Model built — total params: {model.count_params():,}")
    model.summary(print_fn=lambda line: print(f"    {line}"))

    return model, base_model


# ═════════════════════════════════════════════════════════════════════════════
# 4. CALLBACKS
# ═════════════════════════════════════════════════════════════════════════════

def build_callbacks():
    """
    Create the shared callback list used for both training phases:
      • EarlyStopping  — stops training when val_loss stagnates
      • ModelCheckpoint — saves the best model by val_accuracy
      • ReduceLROnPlateau — halves LR when val_loss plateaus

    Returns:
        list: List of ``tf.keras.callbacks.Callback`` instances.
    """
    print("\n  Building callbacks …")
    print(f"    EarlyStopping      : patience={EARLY_STOP_PATIENCE}, restore_best_weights=True")
    print(f"    ModelCheckpoint    : save_best_only=True, monitor=val_accuracy")
    print(f"    ReduceLROnPlateau  : patience={REDUCE_LR_PATIENCE}, factor={REDUCE_LR_FACTOR}")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            save_best_only=True,
            monitor="val_accuracy",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=REDUCE_LR_PATIENCE,
            factor=REDUCE_LR_FACTOR,
            verbose=1,
        ),
    ]
    return callbacks


# ═════════════════════════════════════════════════════════════════════════════
# 5. PHASE 1 — FEATURE EXTRACTION
# ═════════════════════════════════════════════════════════════════════════════

def train_phase1(model, train_ds, val_ds, callbacks):
    """
    Phase 1: Train only the classification head while the EfficientNetB0
    backbone remains completely frozen.

    Args:
        model: The compiled Keras model.
        train_ds: Training dataset.
        val_ds: Validation dataset.
        callbacks: List of Keras callbacks.

    Returns:
        tf.keras.callbacks.History: Training history for Phase 1.
    """
    print("\n" + "=" * 70)
    print("  PHASE 1 — Feature Extraction (base frozen)")
    print("=" * 70)
    print(f"  Epochs        : {PHASE1_EPOCHS}")
    print(f"  Learning rate : {PHASE1_LR}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    print(f"\n  [+] Phase 1 complete — best val_accuracy: "
          f"{max(history.history['val_accuracy']):.4f}")
    return history


# ═════════════════════════════════════════════════════════════════════════════
# 6. PHASE 2 — FINE-TUNING
# ═════════════════════════════════════════════════════════════════════════════

def train_phase2(model, base_model, train_ds, val_ds, callbacks, initial_epoch):
    """
    Phase 2: Unfreeze the top layers of EfficientNetB0 (from ``FINE_TUNE_AT``
    onward) and continue training with a much lower learning rate.

    Args:
        model: The Keras model from Phase 1.
        base_model: The EfficientNetB0 backbone.
        train_ds: Training dataset.
        val_ds: Validation dataset.
        callbacks: List of Keras callbacks.
        initial_epoch: The epoch number to resume from (end of Phase 1).

    Returns:
        tf.keras.callbacks.History: Training history for Phase 2.
    """
    print("\n" + "=" * 70)
    print("  PHASE 2 — Fine-Tuning (partial unfreeze)")
    print("=" * 70)
    print(f"  Unfreezing from layer : {FINE_TUNE_AT}")
    print(f"  Epochs                : {PHASE2_EPOCHS} (total: {initial_epoch + PHASE2_EPOCHS})")
    print(f"  Learning rate         : {PHASE2_LR}")

    # Unfreeze the top portion of the base model
    base_model.trainable = True
    for layer in base_model.layers[:FINE_TUNE_AT]:
        layer.trainable = False

    trainable_count = sum(1 for layer in base_model.layers if layer.trainable)
    frozen_count = sum(1 for layer in base_model.layers if not layer.trainable)
    print(f"  Base model — trainable: {trainable_count}, frozen: {frozen_count}")

    # Re-compile with a lower learning rate to avoid catastrophic forgetting
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE2_LR),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=initial_epoch + PHASE2_EPOCHS,
        initial_epoch=initial_epoch,
        callbacks=callbacks,
        verbose=1,
    )

    print(f"\n  [+] Phase 2 complete — best val_accuracy: "
          f"{max(history.history['val_accuracy']):.4f}")
    return history


# ═════════════════════════════════════════════════════════════════════════════
# 7. SAVE TRAINING ARTIFACTS
# ═════════════════════════════════════════════════════════════════════════════

def save_training_artifacts(history_p1, history_p2):
    """
    Merge the two phase histories and persist:
      • Combined training history  → HISTORY_PATH  (JSON)
      • Ordered class names        → CLASS_LABELS_PATH (JSON)

    Args:
        history_p1: History object from Phase 1.
        history_p2: History object from Phase 2.

    Returns:
        dict: The combined history dictionary.
    """
    print("\n" + "=" * 70)
    print("  STEP 7 — Saving Training Artifacts")
    print("=" * 70)

    # ── Combine histories ────────────────────────────────────────────────
    combined = {}
    for key in history_p1.history:
        combined[key] = history_p1.history[key] + history_p2.history[key]

    # Convert numpy floats → native Python floats for JSON serialisation
    combined_serialisable = {
        k: [float(v) for v in vals] for k, vals in combined.items()
    }

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(combined_serialisable, f, indent=2)
    print(f"  [+] Training history saved → {HISTORY_PATH}")

    # ── Save class labels ────────────────────────────────────────────────
    with open(CLASS_LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(CLASS_NAMES, f, indent=2)
    print(f"  [+] Class labels saved     → {CLASS_LABELS_PATH}")

    return combined


# ═════════════════════════════════════════════════════════════════════════════
# 8. PLOT TRAINING CURVES
# ═════════════════════════════════════════════════════════════════════════════

def plot_training_curves(history):
    """
    Plot accuracy and loss curves (training vs validation) side-by-side
    with a dark background style and save to ``results/training_curves.png``.

    Args:
        history: Combined history dictionary.
    """
    import os

    save_path = os.path.join(RESULTS_DIR, "training_curves.png")

    print("\n" + "=" * 70)
    print("  STEP 8 — Generating Training Curves")
    print("=" * 70)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    epochs_range = range(1, len(history["accuracy"]) + 1)

    # ── Accuracy subplot ─────────────────────────────────────────────────
    axes[0].plot(epochs_range, history["accuracy"], label="Train Accuracy",
                 linewidth=2, color="#00d2ff")
    axes[0].plot(epochs_range, history["val_accuracy"], label="Val Accuracy",
                 linewidth=2, color="#ff6f61")
    axes[0].set_title("Model Accuracy", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Accuracy", fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(alpha=0.3)

    # ── Loss subplot ─────────────────────────────────────────────────────
    axes[1].plot(epochs_range, history["loss"], label="Train Loss",
                 linewidth=2, color="#00d2ff")
    axes[1].plot(epochs_range, history["val_loss"], label="Val Loss",
                 linewidth=2, color="#ff6f61")
    axes[1].set_title("Model Loss", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Loss", fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(alpha=0.3)

    plt.suptitle("Plant Disease Classifier — Training Curves",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"  [+] Training curves saved → {save_path}")


# ═════════════════════════════════════════════════════════════════════════════
# 9. EVALUATION ON TEST SET
# ═════════════════════════════════════════════════════════════════════════════

def evaluate_model(model, test_ds):
    """
    Evaluate the trained model on the held-out test set:
      • Print & save a sklearn classification report
      • Generate & save a confusion-matrix heatmap (seaborn, dark style)

    Args:
        model: The trained Keras model.
        test_ds: The test tf.data.Dataset.
    """
    import os

    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")

    print("\n" + "=" * 70)
    print("  STEP 9 — Evaluating on Test Set")
    print("=" * 70)

    # ── model.evaluate for overall metrics ───────────────────────────────
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)
    print(f"\n  Test Loss     : {test_loss:.4f}")
    print(f"  Test Accuracy : {test_accuracy:.4f}")

    # ── Collect ground-truth labels and predictions ──────────────────────
    y_true = []
    y_pred = []

    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(predictions, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # ── Classification report ────────────────────────────────────────────
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, digits=4
    )
    print("\n  Classification Report:")
    print("  " + "-" * 66)
    for line in report.split("\n"):
        print(f"  {line}")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Plant Disease Classification — Test-Set Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Test Loss     : {test_loss:.4f}\n")
        f.write(f"Test Accuracy : {test_accuracy:.4f}\n\n")
        f.write(report)
    print(f"\n  [+] Classification report saved → {report_path}")

    # ── Confusion matrix heatmap ─────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(max(14, NUM_CLASSES), max(12, NUM_CLASSES - 2)))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="magma",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=13, labelpad=10)
    ax.set_ylabel("True Label", fontsize=13, labelpad=10)
    ax.set_title("Confusion Matrix — Test Set", fontsize=15, fontweight="bold", pad=15)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=200, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"  [+] Confusion matrix saved   → {cm_path}")

    return test_loss, test_accuracy


# ═════════════════════════════════════════════════════════════════════════════
# 10. MAIN ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def main():
    """Orchestrate the full training pipeline."""

    wall_start = time.time()

    print("\n" + "=" * 70)
    print("  [*] PLANT DISEASE CLASSIFICATION — TRAINING PIPELINE")
    print("=" * 70)
    print(f"  TensorFlow version : {tf.__version__}")
    print(f"  GPUs available     : {len(tf.config.list_physical_devices('GPU'))}")
    print(f"  Num classes        : {NUM_CLASSES}")

    # ── 1. Load data ─────────────────────────────────────────────────────
    train_ds, val_ds, test_ds = load_datasets()

    # ── 2. Build augmentation ────────────────────────────────────────────
    augmentation = build_augmentation_layer()

    # ── 3. Build model ───────────────────────────────────────────────────
    model, base_model = build_model(augmentation)

    # ── 4. Build callbacks ───────────────────────────────────────────────
    callbacks = build_callbacks()

    # ── 5. Phase 1 — feature extraction ──────────────────────────────────
    history_p1 = train_phase1(model, train_ds, val_ds, callbacks)

    # ── 6. Phase 2 — fine-tuning ─────────────────────────────────────────
    initial_epoch = len(history_p1.history["loss"])
    history_p2 = train_phase2(model, base_model, train_ds, val_ds,
                              callbacks, initial_epoch)

    # ── 7. Save artifacts ────────────────────────────────────────────────
    combined_history = save_training_artifacts(history_p1, history_p2)

    # ── 8. Plot curves ───────────────────────────────────────────────────
    plot_training_curves(combined_history)

    # ── 9. Evaluate on test set ──────────────────────────────────────────
    test_loss, test_accuracy = evaluate_model(model, test_ds)

    # ── 10. Summary ──────────────────────────────────────────────────────
    elapsed = time.time() - wall_start
    minutes, seconds = divmod(int(elapsed), 60)

    print("\n" + "=" * 70)
    print("  [OK] TRAINING PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Total wall time    : {minutes}m {seconds}s")
    print(f"  Final test loss    : {test_loss:.4f}")
    print(f"  Final test accuracy: {test_accuracy:.4f}")
    print(f"  Model saved to     : {MODEL_PATH}")
    print(f"  History saved to   : {HISTORY_PATH}")
    print(f"  Class labels       : {CLASS_LABELS_PATH}")
    print(f"  Training curves    : {RESULTS_DIR}/training_curves.png")
    print(f"  Confusion matrix   : {RESULTS_DIR}/confusion_matrix.png")
    print(f"  Report             : {RESULTS_DIR}/classification_report.txt")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
