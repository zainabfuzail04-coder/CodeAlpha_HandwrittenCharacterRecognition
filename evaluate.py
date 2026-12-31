"""Full test-set evaluation and JSON report generation for trained CharacterCNN models."""

from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.constants import MODEL_CONFIGS, REPORTS_DIR
from src.datasets import load_raw_arrays
from src.model import CharacterCNN, count_parameters, describe_architecture
from src.preprocessing import image_to_data_url
from src.train import get_device


def load_trained_model(dataset_name: str, device: torch.device | None = None):
    cfg = MODEL_CONFIGS[dataset_name]
    if device is None:
        device = get_device()
    ckpt = torch.load(cfg["checkpoint"], map_location=device, weights_only=False)
    mc = ckpt["model_config"]
    model = CharacterCNN(
        num_classes=mc["num_classes"],
        channels=tuple(mc["channels"]),
        hidden_dim=mc["hidden_dim"],
        conv_dropout=mc["conv_dropout"],
        fc_dropout=mc["fc_dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def evaluate_dataset(dataset_name: str, max_misclassified: int = 36) -> Dict:
    """Evaluate best checkpoint on the held-out official test set and save real metrics JSON."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    cfg = MODEL_CONFIGS[dataset_name]
    model, ckpt = load_trained_model(dataset_name, device)

    raw = load_raw_arrays(dataset_name, download=True)
    test_images = raw["test_images"]  # uint8 (N, 28, 28)
    test_labels = raw["test_labels"]  # int64 (N,)
    classes = list(ckpt["classes"])
    mean = float(ckpt["mean"])
    std = float(ckpt["std"])

    # Batched inference with latency tracking
    batch_size = 256
    all_preds: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    t0 = time.time()
    for start in range(0, len(test_images), batch_size):
        batch_u8 = test_images[start:start + batch_size]
        batch_f = ((batch_u8.astype(np.float32) / 255.0 - mean) / std)[:, np.newaxis, :, :]
        x = torch.from_numpy(batch_f).to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        all_probs.append(probs)
        all_preds.append(preds)
    infer_seconds = time.time() - t0

    y_true = test_labels
    y_pred = np.concatenate(all_preds, axis=0)
    probs_all = np.concatenate(all_probs, axis=0)

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    prec_c, rec_c, f1_c, supp_c = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))

    per_class = []
    for i, label in enumerate(classes):
        total_i = int(cm[i].sum())
        acc_i = float(cm[i, i] / total_i) if total_i > 0 else 0.0
        per_class.append({
            "index": i,
            "label": label,
            "accuracy": round(acc_i, 5),
            "precision": round(float(prec_c[i]), 5),
            "recall": round(float(rec_c[i]), 5),
            "f1": round(float(f1_c[i]), 5),
            "support": int(supp_c[i]),
            "correct": int(cm[i, i]),
            "errors": int(total_i - cm[i, i]),
        })

    # Top confused pairs (off-diagonal)
    confused_pairs = []
    n_cls = len(classes)
    for i in range(n_cls):
        for j in range(n_cls):
            if i != j and cm[i, j] > 0:
                confused_pairs.append({
                    "true_label": classes[i],
                    "pred_label": classes[j],
                    "count": int(cm[i, j]),
                    "rate": round(float(cm[i, j] / max(1, cm[i].sum())), 5),
                })
    confused_pairs.sort(key=lambda d: d["count"], reverse=True)
    top_confused = confused_pairs[:18]

    # Collect representative misclassified samples (high-confidence mistakes first for insight,
    # mixed with diverse true classes)
    wrong_idxs = np.where(y_true != y_pred)[0]
    wrong_confs = probs_all[wrong_idxs, y_pred[wrong_idxs]]
    order = np.argsort(-wrong_confs)
    misclassified = []
    seen_pairs = set()
    for pos in order:
        idx = int(wrong_idxs[pos])
        t_lbl = classes[int(y_true[idx])]
        p_lbl = classes[int(y_pred[idx])]
        pair = (t_lbl, p_lbl)
        if len(misclassified) < max_misclassified:
            if pair not in seen_pairs or len(misclassified) >= max_misclassified // 2:
                seen_pairs.add(pair)
                misclassified.append({
                    "index": idx,
                    "true_label": t_lbl,
                    "pred_label": p_lbl,
                    "confidence": round(float(probs_all[idx, y_pred[idx]]), 4),
                    "true_prob": round(float(probs_all[idx, y_true[idx]]), 4),
                    "image": image_to_data_url(test_images[idx], scale=3),
                })
        if len(misclassified) >= max_misclassified:
            break

    params = count_parameters(model)
    report = {
        "model_name": dataset_name,
        "display_name": cfg["display_name"],
        "classes": classes,
        "num_classes": len(classes),
        "normalization": {"mean": round(mean, 4), "std": round(std, 4)},
        "summary": {
            "accuracy": round(acc, 5),
            "precision_macro": round(float(prec_macro), 5),
            "recall_macro": round(float(rec_macro), 5),
            "f1_macro": round(float(f1_macro), 5),
            "precision_weighted": round(float(prec_weighted), 5),
            "recall_weighted": round(float(rec_weighted), 5),
            "f1_weighted": round(float(f1_weighted), 5),
            "test_samples": int(len(y_true)),
            "correct_samples": int((y_true == y_pred).sum()),
            "error_samples": int((y_true != y_pred).sum()),
            "best_val_acc": ckpt["best_val_acc"],
            "best_val_loss": ckpt["best_val_loss"],
            "best_epoch": ckpt["best_epoch"],
            "inference_ms_per_sample": round((infer_seconds / max(1, len(y_true))) * 1000.0, 4),
            "params_total": params["total"],
            "params_trainable": params["trainable"],
            "training_seconds": ckpt["train_meta"]["total_seconds"],
            "device": ckpt["train_meta"]["device"],
            "optimizer": ckpt["train_meta"]["optimizer"],
            "scheduler": ckpt["train_meta"]["scheduler"],
        },
        "architecture": describe_architecture(model),
        "model_config": ckpt["model_config"],
        "training_history": ckpt["history"],
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "most_confused_pairs": top_confused,
        "misclassified_samples": misclassified,
        "train_meta": ckpt["train_meta"],
    }

    out_path = cfg["metrics_path"]
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[{dataset_name.upper()} EVAL] Test Acc={acc*100:.2f}% | "
        f"Macro F1={f1_macro*100:.2f}% | Errors={int((y_true != y_pred).sum())}/{len(y_true)} | "
        f"Saved -> {out_path}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained CharacterCNN on test set")
    parser.add_argument("--dataset", choices=["mnist", "emnist", "all"], default="all")
    args = parser.parse_args()
    targets = ["mnist", "emnist"] if args.dataset == "all" else [args.dataset]
    for name in targets:
        evaluate_dataset(name)


if __name__ == "__main__":
    main()
