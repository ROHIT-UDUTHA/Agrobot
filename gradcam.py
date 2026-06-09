"""
Grad-CAM Explainability Module for Plant Disease Classification.

Generates Gradient-weighted Class Activation Maps (Grad-CAM) to visualize
which regions of an input image most influenced the model's prediction.

Architecture assumption:
    Input → preprocess → augmentation → EfficientNetB0 (sub-model)
    → GlobalAvgPool → BN → Dropout → Dense → BN → Dropout → Dense(softmax)

The EfficientNetB0 backbone is embedded as a *layer* inside the outer
functional-API model, so helper functions navigate into that sub-model to
locate the last convolutional layer.
"""

import os
import logging
from typing import Dict, Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image
import cv2

from config import IMG_SIZE, GRADCAM_DIR

logger = logging.getLogger(__name__)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def get_last_conv_layer_name(model: tf.keras.Model) -> str:
    """Return the name of the last Conv2D layer inside the EfficientNetB0
    sub-model that is embedded within *model*.

    Strategy:
        1. Iterate over ``model.layers`` to find the EfficientNetB0 sub-model
           (its name starts with ``"efficientnet"``).
        2. Walk that sub-model's layers in reverse to find the first
           ``Conv2D`` layer (which is the *last* conv layer in forward order).
        3. Return ``"<efficientnet_name>/<conv_layer_name>"`` so that
           ``model.get_layer()`` can resolve it when the sub-model is nested.

    Parameters
    ----------
    model : tf.keras.Model
        The outer (top-level) Keras model.

    Returns
    -------
    str
        Fully-qualified layer name usable with the outer model.

    Raises
    ------
    ValueError
        If no EfficientNet sub-model or Conv2D layer is found.
    """
    # Step 1 – locate the EfficientNetB0 sub-model
    effnet_layer: Optional[tf.keras.Model] = None
    for layer in model.layers:
        if hasattr(layer, "layers") and "efficientnet" in layer.name.lower():
            effnet_layer = layer
            break

    if effnet_layer is None:
        raise ValueError(
            "Could not find an EfficientNet sub-model inside the provided model. "
            f"Available top-level layer names: {[l.name for l in model.layers]}"
        )

    # Step 2 – walk the sub-model in reverse for the last Conv2D
    for sub_layer in reversed(effnet_layer.layers):
        if isinstance(sub_layer, tf.keras.layers.Conv2D):
            logger.info(
                "Last conv layer: %s (inside %s)", sub_layer.name, effnet_layer.name
            )
            return sub_layer.name

    raise ValueError(
        f"No Conv2D layer found inside sub-model '{effnet_layer.name}'. "
        f"Layer types present: "
        f"{sorted({type(l).__name__ for l in effnet_layer.layers})}"
    )


# ─── Core Grad-CAM ───────────────────────────────────────────────────────────

def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: tf.keras.Model,
    last_conv_layer_name: str,
    pred_index: Optional[int] = None,
) -> np.ndarray:
    """Compute a Grad-CAM heatmap for *img_array*.

    Parameters
    ----------
    img_array : np.ndarray
        Preprocessed image batch of shape ``(1, 224, 224, 3)``.  The pixel
        values should be in the range the **model** expects at its input
        (typically 0-255 because the model has its own preprocessing layers).
    model : tf.keras.Model
        The full Keras model (outer functional-API model).
    last_conv_layer_name : str
        Name of the last convolutional layer **inside the EfficientNetB0
        sub-model**.
    pred_index : int, optional
        Class index to explain.  If *None*, the argmax prediction is used.

    Returns
    -------
    np.ndarray
        2-D heatmap normalised to ``[0, 1]`` with shape ``(H_conv, W_conv)``.
    """
    # ── Locate the EfficientNetB0 sub-model and the target conv layer ─────
    effnet_layer: Optional[tf.keras.Model] = None
    for layer in model.layers:
        if hasattr(layer, "layers") and "efficientnet" in layer.name.lower():
            effnet_layer = layer
            break

    if effnet_layer is None:
        raise ValueError("EfficientNet sub-model not found in the provided model.")

    target_conv_layer = effnet_layer.get_layer(last_conv_layer_name)

    # ── Build the inner gradient model ────────────────────────────────────
    inner_grad_model = tf.keras.Model(
        inputs=effnet_layer.inputs,
        outputs=[target_conv_layer.output, effnet_layer.output],
    )

    # ── Forward pass + gradient computation ───────────────────────────────
    img_tensor = tf.cast(img_array, tf.float32)

    with tf.GradientTape() as tape:
        # Helper to safely call a layer
        def call_layer(layer_fn, inputs):
            try:
                return layer_fn(inputs, training=False)
            except TypeError:
                return layer_fn(inputs)

        # 1. Forward pass up to the effnet layer
        x = img_tensor
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            if layer == effnet_layer:
                break
            x = call_layer(layer, x)

            
        # 2. Forward pass through the effnet layer
        conv_outputs, x = inner_grad_model(x, training=False)
        tape.watch(conv_outputs)
        
        # 3. Forward pass through the remaining layers (classifier head)
        found_effnet = False
        for layer in model.layers:
            if found_effnet:
                x = call_layer(layer, x)
            if layer == effnet_layer:
                found_effnet = True
                
        predictions = x
        
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    # Gradients of the predicted class w.r.t. the conv feature maps
    grads = tape.gradient(class_channel, conv_outputs)

    # ── Global-average-pool the gradients → per-filter weights ────────────
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # shape: (num_filters,)

    # ── Weighted combination of feature maps ──────────────────────────────
    conv_outputs = conv_outputs[0]  # remove batch dim → (H, W, C)
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]  # (H, W, 1)
    heatmap = tf.squeeze(heatmap)  # (H, W)

    # ReLU + normalise to [0, 1]
    heatmap = tf.nn.relu(heatmap)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val

    return heatmap.numpy()


# ─── High-Level API ──────────────────────────────────────────────────────────

def apply_gradcam(
    image_path: str,
    model: tf.keras.Model,
    class_labels: Optional[list] = None,
    alpha: float = 0.4,
) -> Dict:
    """Generate a Grad-CAM overlay for the image at *image_path*.

    The function:
        1. Loads the image and resizes it to ``IMG_SIZE``.
        2. Feeds it to the model (raw 0-255 range, because the model has
           built-in preprocessing).
        3. Computes the Grad-CAM heatmap.
        4. Resizes the heatmap to the original image dimensions.
        5. Applies the JET colourmap and superimposes on the original.

    Parameters
    ----------
    image_path : str
        Path to the source image file.
    model : tf.keras.Model
        The trained Keras model.
    class_labels : list of str, optional
        Ordered list of class names.  When provided the predicted class name
        is included in the result dict.
    alpha : float
        Blending weight for the heatmap overlay (0 = no heatmap, 1 = heatmap
        only).  Default ``0.4``.

    Returns
    -------
    dict
        Keys:
            - ``heatmap``       – raw 2-D heatmap (float32, 0-1)
            - ``overlay``       – BGR superimposed image (uint8)
            - ``prediction``    – predicted class name (str)
            - ``confidence``    – confidence percentage (float)
            - ``original_image``– original image resized to IMG_SIZE (uint8, RGB)
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # ── Load & prepare image ──────────────────────────────────────────────
    img = keras_image.load_img(image_path, target_size=IMG_SIZE)
    img_array = keras_image.img_to_array(img)  # (224, 224, 3) float32 0-255
    original_image = img_array.astype(np.uint8).copy()

    # Model expects raw pixels (it has its own preprocessing layers)
    img_batch = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)

    # ── Prediction ────────────────────────────────────────────────────────
    preds = model.predict(img_batch, verbose=0)
    pred_index = int(np.argmax(preds[0]))
    confidence = float(preds[0][pred_index]) * 100.0

    if class_labels is not None:
        prediction = class_labels[pred_index]
    else:
        prediction = str(pred_index)

    # ── Grad-CAM heatmap ──────────────────────────────────────────────────
    last_conv_name = get_last_conv_layer_name(model)
    heatmap = make_gradcam_heatmap(img_batch, model, last_conv_name, pred_index)

    # ── Resize heatmap to image dimensions ────────────────────────────────
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    # ── Apply JET colourmap and blend ─────────────────────────────────────
    jet_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)  # BGR
    # Convert original RGB → BGR for blending
    original_bgr = cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(original_bgr, 1.0 - alpha, jet_heatmap, alpha, 0)

    logger.info(
        "Grad-CAM complete — prediction: %s (%.2f%%)", prediction, confidence
    )

    return {
        "heatmap": heatmap,
        "overlay": overlay,
        "prediction": prediction,
        "confidence": confidence,
        "original_image": original_image,
    }


# ─── Save Utility ────────────────────────────────────────────────────────────

def save_gradcam(overlay: np.ndarray, save_path: str) -> None:
    """Persist a Grad-CAM overlay image to disk.

    Parameters
    ----------
    overlay : np.ndarray
        The BGR overlay image (as returned by :func:`apply_gradcam`).
    save_path : str
        Destination file path (e.g. ``results/gradcam/image_gradcam.png``).
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    success = cv2.imwrite(save_path, overlay)
    if success:
        logger.info("Grad-CAM overlay saved to %s", save_path)
    else:
        logger.error("Failed to save Grad-CAM overlay to %s", save_path)
        raise IOError(f"cv2.imwrite failed for path: {save_path}")
