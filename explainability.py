"""Real Grad-CAM heatmaps and CNN feature-map extraction for model explainability."""

from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from src.model import CharacterCNN
from src.preprocessing import image_to_data_url


def _make_feature_grid(feature_tensor: torch.Tensor, max_maps: int = 16, cell_size: int = 44) -> str:
    """Render up to max_maps activation channels from a (1, C, H, W) tensor into a clean PNG grid."""
    fmap = feature_tensor.detach().cpu().numpy()[0]  # (C, H, W)
    # Pick channels with highest activation energy so the grid shows meaningful filters
    energies = np.mean(np.abs(fmap), axis=(1, 2))
    top_idx = np.argsort(-energies)[:max_maps]
    selected = fmap[top_idx]

    n = len(selected)
    cols = 8 if n > 8 else max(1, n)
    rows = int(np.ceil(n / cols))
    pad = 4
    canvas_h = rows * cell_size + (rows + 1) * pad
    canvas_w = cols * cell_size + (cols + 1) * pad
    canvas = np.full((canvas_h, canvas_w, 3), (11, 16, 32), dtype=np.uint8)

    for i, act in enumerate(selected):
        r, c = divmod(i, cols)
        a_min, a_max = float(act.min()), float(act.max())
        if a_max - a_min > 1e-6:
            norm = ((act - a_min) / (a_max - a_min) * 255.0).astype(np.uint8)
        else:
            norm = np.zeros_like(act, dtype=np.uint8)
        resized = cv2.resize(norm, (cell_size, cell_size), interpolation=cv2.INTER_NEAREST)
        colored = cv2.applyColorMap(resized, cv2.COLORMAP_VIRIDIS)
        colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        y0 = pad + r * (cell_size + pad)
        x0 = pad + c * (cell_size + pad)
        canvas[y0:y0 + cell_size, x0:x0 + cell_size] = colored_rgb

    return image_to_data_url(canvas)


def generate_gradcam_and_features(
    model: CharacterCNN,
    tensor_np: np.ndarray,  # (1, 28, 28) float32 normalized
    image_28x28: np.ndarray,  # (28, 28) uint8 white-on-black
    classes: List[str],
    device: torch.device,
    target_class: Optional[int] = None,
) -> Dict:
    """Compute genuine Grad-CAM heatmap on Conv Block 3 plus activation grids for Blocks 1-3."""
    model.eval()
    x = torch.from_numpy(tensor_np[np.newaxis, ...]).to(device)
    x.requires_grad_(False)

    # Register gradient hook on final conv activation (pre-pool block3 output)
    logits, feats = model.forward_with_features(x)
    target_feat = feats["block3"]
    target_feat.retain_grad()

    probs = torch.softmax(logits, dim=1)[0]
    pred_idx = int(torch.argmax(probs).item())
    chosen_idx = pred_idx if target_class is None else int(target_class)

    model.zero_grad(set_to_none=True)
    score = logits[0, chosen_idx]
    score.backward()

    grads = target_feat.grad[0].detach().cpu().numpy()  # (C, 7, 7)
    acts = target_feat[0].detach().cpu().numpy()  # (C, 7, 7)
    weights = np.mean(grads, axis=(1, 2))  # global average pooling of gradients
    cam = np.zeros(acts.shape[1:], dtype=np.float32)
    for k, w in enumerate(weights):
        cam += w * acts[k]
    cam = np.maximum(cam, 0.0)
    if cam.max() > 1e-6:
        cam = cam / cam.max()
    else:
        cam = np.zeros_like(cam)

    # Upsample CAM to display resolution (224x224) and blend with original 28x28
    disp_size = 224
    cam_resized = cv2.resize(cam, (disp_size, disp_size), interpolation=cv2.INTER_CUBIC)
    cam_u8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_INFERNO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    orig_up = cv2.resize(image_28x28, (disp_size, disp_size), interpolation=cv2.INTER_NEAREST)
    orig_rgb = cv2.cvtColor(orig_up, cv2.COLOR_GRAY2RGB)
    overlay_rgb = cv2.addWeighted(orig_rgb, 0.48, heatmap_rgb, 0.62, 0.0)

    top_k = torch.topk(probs, k=min(5, len(classes)))
    top5 = [
        {"label": classes[int(i)], "confidence": round(float(p), 5), "index": int(i)}
        for p, i in zip(top_k.values.detach().cpu().tolist(), top_k.indices.detach().cpu().tolist())
    ]

    return {
        "predicted_label": classes[pred_idx],
        "target_label": classes[chosen_idx],
        "confidence": round(float(probs[pred_idx].item()), 5),
        "top5": top5,
        "input_28x28": image_to_data_url(image_28x28, scale=8),
        "heatmap": image_to_data_url(heatmap_rgb),
        "overlay": image_to_data_url(overlay_rgb),
        "feature_maps": [
            {
                "layer": "Conv Block 1 (28×28)",
                "channels_total": int(feats["block1"].shape[1]),
                "channels_shown": min(16, int(feats["block1"].shape[1])),
                "description": "Low-level stroke edges, corners, and directional gradients.",
                "image": _make_feature_grid(feats["block1"], max_maps=16, cell_size=44),
            },
            {
                "layer": "Conv Block 2 (14×14)",
                "channels_total": int(feats["block2"].shape[1]),
                "channels_shown": min(16, int(feats["block2"].shape[1])),
                "description": "Mid-level loops, intersections, curves, and stroke junctions.",
                "image": _make_feature_grid(feats["block2"], max_maps=16, cell_size=44),
            },
            {
                "layer": "Conv Block 3 (7×7)",
                "channels_total": int(feats["block3"].shape[1]),
                "channels_shown": min(16, int(feats["block3"].shape[1])),
                "description": "High-level semantic shapes used by Grad-CAM and the classifier head.",
                "image": _make_feature_grid(feats["block3"], max_maps=16, cell_size=44),
            },
        ],
    }
