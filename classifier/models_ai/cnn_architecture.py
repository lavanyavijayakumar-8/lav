"""
Class Activation Mapping (Grad-CAM) Visualizer for ONNX/NumPy Inference.
Computes exact spatial Grad-CAM heatmaps from CNN block5 activations
without requiring PyTorch at runtime.
"""

import numpy as np
from PIL import Image


def generate_gradcam_heatmap_numpy(activations, head_params, original_pil_image, target_class_idx=None):
    """
    Generates a Grad-CAM heatmap visualization from block5 activations [1, 512, H, W]
    and the exported classifier head parameters using pure NumPy.
    """
    try:
        act = activations[0]  # [512, H, W]
        pooled = np.mean(act, axis=(1, 2))  # [512]

        w1 = head_params['w1']              # [256, 512]
        b1 = head_params['b1']              # [256]
        gamma = head_params['bn_weight']    # [256]
        mean = head_params['bn_mean']       # [256]
        var = head_params['bn_var']         # [256]
        eps = float(head_params['bn_eps'][0])
        beta = head_params['bn_bias']       # [256]
        w2 = head_params['w2']              # [num_classes, 256]
        b2 = head_params['b2']              # [num_classes]

        bn_scale = gamma / np.sqrt(var + eps)
        h1 = w1 @ pooled + b1
        bn1 = bn_scale * (h1 - mean) + beta
        relu_mask = (bn1 > 0).astype(np.float32)

        if target_class_idx is None:
            logits = w2 @ np.maximum(bn1, 0.0) + b2
            target_class_idx = int(np.argmax(logits))

        # Backprop gradient from target_class_idx logit to pooled features
        d_bn1 = w2[target_class_idx] * relu_mask
        d_h1 = d_bn1 * bn_scale
        d_pooled = w1.T @ d_h1  # [512]

        # Weighted sum over channels + ReLU
        cam = np.sum(d_pooled[:, None, None] * act, axis=0)
        cam = np.maximum(cam, 0.0)

        cam_min, cam_max = float(np.min(cam)), float(np.max(cam))
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        orig_w, orig_h = original_pil_image.size
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (orig_w, orig_h), resample=Image.BILINEAR
        )
        cam_np = np.array(cam_img, dtype=np.float32) / 255.0

        heatmap = apply_colormap(cam_np)
        orig_np = np.array(original_pil_image.convert('RGB'), dtype=np.float32)
        overlay = (0.55 * orig_np + 0.45 * heatmap).clip(0, 255).astype(np.uint8)

        return Image.fromarray(overlay), Image.fromarray(heatmap.astype(np.uint8))

    except Exception as e:
        print(f"CAM generation error: {e}")
        return original_pil_image, original_pil_image


def apply_colormap(cam_norm):
    """
    Generates a vibrant jet/spectral RGB colormap from normalized [0, 1] 2D array.
    Implemented without external cv2 dependency for maximum portability.
    """
    r = np.clip(1.5 - np.abs(4.0 * cam_norm - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * cam_norm - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * cam_norm - 1.0), 0.0, 1.0)

    rgb = np.stack([r, g, b], axis=-1) * 255.0
    return rgb
