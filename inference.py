"""Model manager and real-time inference service for FastAPI."""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from src.constants import (
    CRNN_CHECKPOINT,
    CRNN_CLASSES,
    CRNN_METRICS_PATH,
    DATASET_STATS_PATH,
    MODEL_CONFIGS,
)
from src.crnn import CRNN, ctc_greedy_decode
from src.evaluate import load_trained_model
from src.explainability import generate_gradcam_and_features
from src.model import CharacterCNN, count_parameters, describe_architecture
from src.preprocessing import (
    image_to_data_url,
    preprocess_character,
    resize_word_for_crnn,
    segment_word,
)
from src.train import get_device


class ModelService:
    """Holds loaded PyTorch checkpoints and real evaluation reports in memory."""

    def __init__(self) -> None:
        self.device = get_device()
        self.models: Dict[str, CharacterCNN] = {}
        self.ckpts: Dict[str, Dict] = {}
        self.metrics_cache: Dict[str, Dict] = {}
        self.crnn_model: Optional[CRNN] = None
        self.crnn_ckpt: Optional[Dict] = None
        self.crnn_metrics: Optional[Dict] = None
        self.dataset_stats: Optional[Dict] = None

    def load_all(self) -> None:
        for name, cfg in MODEL_CONFIGS.items():
            if cfg["checkpoint"].exists():
                model, ckpt = load_trained_model(name, self.device)
                self.models[name] = model
                self.ckpts[name] = ckpt
            if cfg["metrics_path"].exists():
                self.metrics_cache[name] = json.loads(cfg["metrics_path"].read_text(encoding="utf-8"))

        if CRNN_CHECKPOINT.exists():
            ckpt = torch.load(CRNN_CHECKPOINT, map_location=self.device, weights_only=False)
            crnn = CRNN(num_classes=ckpt["num_classes"], hidden_size=ckpt["hidden_size"]).to(self.device)
            crnn.load_state_dict(ckpt["state_dict"])
            crnn.eval()
            self.crnn_model = crnn
            self.crnn_ckpt = ckpt

        if CRNN_METRICS_PATH.exists():
            self.crnn_metrics = json.loads(CRNN_METRICS_PATH.read_text(encoding="utf-8"))

        if DATASET_STATS_PATH.exists():
            self.dataset_stats = json.loads(DATASET_STATS_PATH.read_text(encoding="utf-8"))

    def resolve_model_key(self, mode: str) -> str:
        if mode in ("digits", "mnist"):
            return "mnist"
        if mode in ("characters", "emnist"):
            return "emnist"
        raise ValueError(f"Unknown model mode: {mode}")

    def ensure_loaded(self, model_key: str):
        if model_key not in self.models:
            raise RuntimeError(f"Model '{model_key}' checkpoint is not available yet. Run training first.")
        return self.models[model_key], self.ckpts[model_key]

    @torch.no_grad()
    def predict_character(
        self,
        gray: np.ndarray,
        mode: str = "digits",
        is_drawn: bool = True,
    ) -> Dict:
        model_key = self.resolve_model_key(mode)
        model, ckpt = self.ensure_loaded(model_key)
        classes: List[str] = list(ckpt["classes"])
        mean = float(ckpt["mean"])
        std = float(ckpt["std"])

        t0 = time.perf_counter()
        prep = preprocess_character(gray, mean=mean, std=std, is_drawn=is_drawn, capture_steps=True)
        x = torch.from_numpy(prep.tensor_np[np.newaxis, ...]).to(self.device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        top_k = torch.topk(probs, k=min(5, len(classes)))
        top5 = [
            {"label": classes[int(i)], "confidence": round(float(p), 5), "index": int(i)}
            for p, i in zip(top_k.values.cpu().tolist(), top_k.indices.cpu().tolist())
        ]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "mode": "digits" if model_key == "mnist" else "characters",
            "model_name": model_key,
            "predicted_label": top5[0]["label"],
            "confidence": top5[0]["confidence"],
            "latency_ms": latency_ms,
            "top5": top5,
            "preview_28x28": image_to_data_url(prep.image_28x28, scale=6),
            "preprocessing_steps": prep.steps,
        }

    def explain_character(
        self,
        gray: np.ndarray,
        mode: str = "digits",
        is_drawn: bool = True,
        target_class: Optional[int] = None,
    ) -> Dict:
        model_key = self.resolve_model_key(mode)
        model, ckpt = self.ensure_loaded(model_key)
        classes: List[str] = list(ckpt["classes"])
        mean = float(ckpt["mean"])
        std = float(ckpt["std"])

        if target_class is not None and target_class >= len(classes):
            raise ValueError(f"target_class {target_class} out of range for model '{model_key}' ({len(classes)} classes).")

        t0 = time.perf_counter()
        prep = preprocess_character(gray, mean=mean, std=std, is_drawn=is_drawn, capture_steps=False)
        result = generate_gradcam_and_features(
            model=model,
            tensor_np=prep.tensor_np,
            image_28x28=prep.image_28x28,
            classes=classes,
            device=self.device,
            target_class=target_class,
        )
        result["mode"] = "digits" if model_key == "mnist" else "characters"
        result["model_name"] = model_key
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return result

    @torch.no_grad()
    def predict_word_segmentation(self, gray: np.ndarray, is_drawn: bool = True) -> Dict:
        model, ckpt = self.ensure_loaded("emnist")
        classes: List[str] = list(ckpt["classes"])
        mean = float(ckpt["mean"])
        std = float(ckpt["std"])

        t0 = time.perf_counter()
        word_crop, segs = segment_word(gray, mean=mean, std=std, is_drawn=is_drawn)

        # Draw bounding box overlay on RGB word crop
        overlay = cv2.cvtColor(word_crop, cv2.COLOR_GRAY2RGB)
        batch = np.stack([s.tensor_np for s in segs], axis=0)  # (N, 1, 28, 28)
        x = torch.from_numpy(batch).to(self.device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

        chars_out = []
        word_pieces = []
        confs = []
        for idx, (seg, p_vec) in enumerate(zip(segs, probs)):
            top_indices = np.argsort(-p_vec)[:3]
            pred_idx = int(top_indices[0])
            pred_lbl = classes[pred_idx]
            pred_conf = float(p_vec[pred_idx])
            if seg.space_before:
                word_pieces.append(" ")
            word_pieces.append(pred_lbl)
            confs.append(pred_conf)

            bx, by, bw, bh = seg.bbox
            cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (34, 211, 238), 2)
            chars_out.append({
                "position": idx,
                "label": pred_lbl,
                "confidence": round(pred_conf, 4),
                "space_before": seg.space_before,
                "bbox": {"x": bx, "y": by, "w": bw, "h": bh},
                "crop_28x28": image_to_data_url(seg.crop_28x28, scale=4),
                "top3": [
                    {"label": classes[int(k)], "confidence": round(float(p_vec[k]), 4)}
                    for k in top_indices
                ],
            })

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "engine": "segmentation",
            "experimental": False,
            "predicted_text": "".join(word_pieces),
            "confidence": round(float(sum(confs) / max(1, len(confs))), 4),
            "latency_ms": latency_ms,
            "annotated_image": image_to_data_url(overlay),
            "characters": chars_out,
        }

    @torch.no_grad()
    def predict_word_crnn(self, gray: np.ndarray, is_drawn: bool = True) -> Dict:
        if self.crnn_model is None or self.crnn_ckpt is None:
            raise RuntimeError("Experimental CRNN + CTC model checkpoint is not available.")

        mean = float(self.crnn_ckpt["mean"])
        std = float(self.crnn_ckpt["std"])
        classes = list(self.crnn_ckpt.get("classes", CRNN_CLASSES))

        t0 = time.perf_counter()
        word_32 = resize_word_for_crnn(gray, target_height=32, max_width=384, is_drawn=is_drawn)
        # Ensure width >= 32 and divisible by 4 for CNN downsampling
        h, w = word_32.shape
        target_w = max(40, w if w % 4 == 0 else w + (4 - (w % 4)))
        padded = np.zeros((32, target_w), dtype=np.uint8)
        padded[:, :w] = word_32

        norm = (padded.astype(np.float32) / 255.0 - mean) / std
        x = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(self.device)
        logits = self.crnn_model(x)
        decoded_text, avg_conf = ctc_greedy_decode(logits, classes)[0]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "engine": "crnn",
            "experimental": True,
            "note": "Experimental model trained on synthetic EMNIST Balanced words. Segmentation mode is generally more reliable on real handwritten words.",
            "predicted_text": decoded_text,
            "confidence": round(float(avg_conf), 4),
            "latency_ms": latency_ms,
            "annotated_image": image_to_data_url(padded, scale=3),
            "timesteps": int(logits.shape[0]),
            "characters": [
                {"position": i, "label": ch, "confidence": round(float(avg_conf), 4), "space_before": False}
                for i, ch in enumerate(decoded_text)
            ],
        }

    def get_architecture_info(self) -> Dict:
        out = {}
        for name in ("mnist", "emnist"):
            if name in self.models:
                model = self.models[name]
                out[name] = {
                    "display_name": MODEL_CONFIGS[name]["display_name"],
                    "num_classes": model.num_classes,
                    "params": count_parameters(model),
                    "layers": describe_architecture(model),
                }
        if self.crnn_model is not None:
            out["crnn"] = {
                "display_name": "CRNN + CTC (Experimental)",
                "num_classes": self.crnn_model.num_classes,
                "params": count_parameters(self.crnn_model),
                "experimental": True,
                "layers": [
                    {"stage": "Input", "layers": "Grayscale word sequence", "output_shape": "(1, 32, W)", "params": "0"},
                    {"stage": "CNN Backbone", "layers": "4× [Conv2d(3×3) + BN + ReLU + MaxPool]", "output_shape": "(128, 1, W/4)", "params": f"{sum(p.numel() for p in self.crnn_model.cnn.parameters()):,}"},
                    {"stage": "Sequence Encoder", "layers": "2-layer Bidirectional GRU (hidden=128)", "output_shape": "(W/4, 256)", "params": f"{sum(p.numel() for p in self.crnn_model.rnn.parameters()):,}"},
                    {"stage": "CTC Head", "layers": "Linear(256 → 48 incl. blank)", "output_shape": "(W/4, 48)", "params": f"{sum(p.numel() for p in self.crnn_model.fc.parameters()):,}"},
                ],
            }
        return out
