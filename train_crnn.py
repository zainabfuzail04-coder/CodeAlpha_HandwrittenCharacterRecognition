"""Training & evaluation script for the experimental CRNN + CTC word recognizer.

Uses synthetic variable-length word images stitched strictly from:
  - EMNIST Balanced TRAIN split -> training words
  - EMNIST Balanced VAL split   -> validation words
  - EMNIST Balanced TEST split  -> held-out test words (zero leakage)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from src.constants import (
    CRNN_BLANK_IDX,
    CRNN_CHECKPOINT,
    CRNN_CLASSES,
    CRNN_METRICS_PATH,
    EMNIST_BALANCED_CLASSES,
    MODELS_DIR,
    REPORTS_DIR,
    SEED,
)
from src.crnn import CRNN, ctc_greedy_decode, levenshtein_distance
from src.datasets import load_raw_arrays, set_seed
from src.model import count_parameters
from src.preprocessing import image_to_data_url
from src.train import get_device

TARGET_H = 32


def _tight_crop_char(img: np.ndarray) -> np.ndarray:
    coords = cv2.findNonZero((img > 20).astype(np.uint8))
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    x0, y0 = max(0, x - 1), max(0, y - 1)
    x1, y1 = min(img.shape[1], x + w + 1), min(img.shape[0], y + h + 1)
    return img[y0:y1, x0:x1]


def synthesize_word_image(
    images: np.ndarray,
    labels: np.ndarray,
    by_class: Dict[int, np.ndarray],
    rng: np.random.Generator,
    min_len: int = 2,
    max_len: int = 6,
    augment: bool = False,
) -> Tuple[np.ndarray, str, List[int]]:
    """Stitch random EMNIST characters into a realistic single-line word image (H=32)."""
    word_len = int(rng.integers(min_len, max_len + 1))
    cls_ids = rng.integers(0, len(EMNIST_BALANCED_CLASSES), size=word_len).tolist()
    pieces: List[np.ndarray] = []
    text_chars: List[str] = []
    ctc_targets: List[int] = []

    for cid in cls_ids:
        pool = by_class[cid]
        src_idx = int(pool[int(rng.integers(0, len(pool)))])
        ch_img = images[src_idx]
        cropped = _tight_crop_char(ch_img)
        ch_h, ch_w = cropped.shape
        # Slightly varied character scale & vertical baseline jitter
        scale_h = float(rng.uniform(20, 26)) if augment else 23.0
        scale = scale_h / float(max(1, ch_h))
        nw = max(6, min(28, int(round(ch_w * scale))))
        nh = max(12, min(30, int(round(ch_h * scale))))
        resized = cv2.resize(cropped, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)

        canvas = np.zeros((TARGET_H, nw), dtype=np.uint8)
        max_y = max(0, TARGET_H - nh)
        y_off = int(rng.integers(0, max_y + 1)) if augment else max_y // 2
        canvas[y_off:y_off + nh, 0:nw] = resized

        if augment and rng.random() < 0.35:
            angle = float(rng.uniform(-7, 7))
            mat = cv2.getRotationMatrix2D((nw / 2.0, TARGET_H / 2.0), angle, 1.0)
            canvas = cv2.warpAffine(canvas, mat, (nw, TARGET_H), borderValue=0)

        pieces.append(canvas)
        gap = int(rng.integers(1, 7)) if augment else 3
        if gap > 0:
            pieces.append(np.zeros((TARGET_H, gap), dtype=np.uint8))
        text_chars.append(EMNIST_BALANCED_CLASSES[cid])
        ctc_targets.append(cid + 1)  # shift by +1 because 0 is CTC blank

    # Pad left and right margins
    pad_l = np.zeros((TARGET_H, int(rng.integers(4, 10))), dtype=np.uint8)
    pad_r = np.zeros((TARGET_H, int(rng.integers(4, 10))), dtype=np.uint8)
    word = np.hstack([pad_l] + pieces[:-1] + [pad_r])
    return word, "".join(text_chars), ctc_targets


class SyntheticWordDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        num_samples: int,
        mean: float,
        std: float,
        seed: int = SEED,
        augment: bool = False,
        min_len: int = 2,
        max_len: int = 6,
    ) -> None:
        self.images = images
        self.labels = labels
        self.num_samples = num_samples
        self.mean = mean
        self.std = std
        self.seed = seed
        self.augment = augment
        self.min_len = min_len
        self.max_len = max_len
        self.by_class: Dict[int, np.ndarray] = {
            c: np.where(labels == c)[0] for c in range(len(EMNIST_BALANCED_CLASSES))
        }
        self._fixed_samples: List[Tuple[np.ndarray, str, List[int]]] | None = None
        if not augment:
            rng = np.random.default_rng(seed)
            self._fixed_samples = [
                synthesize_word_image(images, labels, self.by_class, rng, min_len, max_len, augment=False)
                for _ in range(num_samples)
            ]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        if self._fixed_samples is not None:
            word, text, targets = self._fixed_samples[idx]
        else:
            rng = np.random.default_rng(random.randint(0, 2**31 - 1))
            word, text, targets = synthesize_word_image(
                self.images, self.labels, self.by_class, rng, self.min_len, self.max_len, augment=True
            )
        norm = (word.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(norm).unsqueeze(0), torch.tensor(targets, dtype=torch.long), text, word


def collate_words(batch):
    imgs, targets, texts, raw_words = zip(*batch)
    max_w = max(img.shape[2] for img in imgs)
    # Ensure width is multiple of 4 and comfortably supports CTC sequence length
    max_w = max(max_w, 64)
    if max_w % 4 != 0:
        max_w += 4 - (max_w % 4)
    # Normalize with blank padding (min value of normalized tensor)
    padded = []
    for img in imgs:
        pad_val = float(img.min().item())
        w = img.shape[2]
        out = torch.full((1, TARGET_H, max_w), pad_val, dtype=torch.float32)
        out[:, :, :w] = img
        padded.append(out)
    batch_imgs = torch.stack(padded, dim=0)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    flat_targets = torch.cat(list(targets), dim=0)
    input_lengths = torch.full((len(batch),), max_w // 4, dtype=torch.long)
    return batch_imgs, flat_targets, input_lengths, target_lengths, list(texts), list(raw_words)


@torch.no_grad()
def evaluate_crnn(model: CRNN, loader, device: torch.device, collect_samples: int = 0) -> Dict:
    model.eval()
    ctc = nn.CTCLoss(blank=CRNN_BLANK_IDX, zero_infinity=True)
    total_loss = 0.0
    total_chars = 0
    total_edits = 0
    exact_matches = 0
    total_words = 0
    samples = []

    for imgs, flat_targets, in_lens, tgt_lens, texts, raw_words in loader:
        imgs = imgs.to(device)
        flat_targets = flat_targets.to(device)
        logits = model(imgs)
        log_probs = logits.log_softmax(dim=-1)
        loss = ctc(log_probs, flat_targets, in_lens, tgt_lens)
        total_loss += float(loss.item()) * len(texts)

        decoded = ctc_greedy_decode(logits, CRNN_CLASSES)
        for idx, (pred_text, conf) in enumerate(decoded):
            gt = texts[idx]
            edits = levenshtein_distance(pred_text, gt)
            total_edits += edits
            total_chars += len(gt)
            if pred_text == gt:
                exact_matches += 1
            total_words += 1
            if collect_samples and len(samples) < collect_samples:
                samples.append({
                    "ground_truth": gt,
                    "predicted": pred_text,
                    "correct": pred_text == gt,
                    "confidence": round(float(conf), 4),
                    "image": image_to_data_url(raw_words[idx], scale=2),
                })

    cer = total_edits / max(1, total_chars)
    word_acc = exact_matches / max(1, total_words)
    return {
        "loss": round(total_loss / max(1, total_words), 5),
        "cer": round(float(cer), 5),
        "char_accuracy": round(float(max(0.0, 1.0 - cer)), 5),
        "word_accuracy": round(float(word_acc), 5),
        "total_words": int(total_words),
        "exact_matches": int(exact_matches),
        "samples": samples,
    }


def train_crnn(epochs: int = 12, train_samples: int = 12000, batch_size: int = 64, lr: float = 1.5e-3) -> Dict:
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()

    raw = load_raw_arrays("emnist", download=True)
    mean = float(raw["mean"])
    std = float(raw["std"])

    train_ds = SyntheticWordDataset(
        raw["train_images"], raw["train_labels"], train_samples, mean, std, seed=SEED, augment=True, min_len=2, max_len=6
    )
    val_ds = SyntheticWordDataset(
        raw["val_images"], raw["val_labels"], 1200, mean, std, seed=SEED + 1, augment=False, min_len=2, max_len=6
    )
    test_ds = SyntheticWordDataset(
        raw["test_images"], raw["test_labels"], 1500, mean, std, seed=SEED + 2, augment=False, min_len=2, max_len=6
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_words)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate_words)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=collate_words)

    model = CRNN(num_classes=len(CRNN_CLASSES), hidden_size=128).to(device)
    params = count_parameters(model)
    print(f"\n[CRNN-CTC EXPERIMENTAL] Device={device} | Params={params['total']:,} | TrainWords={train_samples}")

    ctc = nn.CTCLoss(blank=CRNN_BLANK_IDX, zero_infinity=True)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    best_cer = float("inf")
    best_epoch = 0
    history = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        n_words = 0
        for imgs, flat_targets, in_lens, tgt_lens, texts, _ in train_loader:
            imgs = imgs.to(device)
            flat_targets = flat_targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            log_probs = logits.log_softmax(dim=-1)
            loss = ctc(log_probs, flat_targets, in_lens, tgt_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(texts)
            n_words += len(texts)

        train_loss = running_loss / max(1, n_words)
        val_metrics = evaluate_crnn(model, val_loader, device)
        scheduler.step()
        ep_time = time.time() - ep_t0

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": val_metrics["loss"],
            "val_cer": val_metrics["cer"],
            "val_word_accuracy": val_metrics["word_accuracy"],
            "seconds": round(ep_time, 2),
        })

        marker = ""
        if val_metrics["cer"] < best_cer:
            best_cer = val_metrics["cer"]
            best_epoch = epoch
            torch.save(
                {
                    "model_name": "crnn_ctc",
                    "experimental": True,
                    "num_classes": len(CRNN_CLASSES),
                    "hidden_size": 128,
                    "classes": CRNN_CLASSES,
                    "mean": round(mean, 4),
                    "std": round(std, 4),
                    "state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_cer": best_cer,
                    "params": params,
                    "history": history,
                },
                CRNN_CHECKPOINT,
            )
            marker = " *BEST*"

        print(
            f"  Epoch {epoch:02d}/{epochs:02d} ({ep_time:5.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_CER={val_metrics['cer']*100:5.2f}% | word_acc={val_metrics['word_accuracy']*100:5.2f}%{marker}",
            flush=True,
        )

    total_time = round(time.time() - t_start, 2)
    # Load best checkpoint and evaluate on held-out synthetic EMNIST test words
    ckpt = torch.load(CRNN_CHECKPOINT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics = evaluate_crnn(model, test_loader, device, collect_samples=12)

    report = {
        "model_name": "crnn_ctc",
        "display_name": "CRNN + CTC Word Reader (Experimental)",
        "experimental": True,
        "note": "Trained on synthetic variable-length words stitched from EMNIST Balanced training characters only; real-world cursive or tightly connected words may perform worse than segmented CNN mode.",
        "summary": {
            "cer": test_metrics["cer"],
            "char_accuracy": test_metrics["char_accuracy"],
            "word_accuracy": test_metrics["word_accuracy"],
            "test_words": test_metrics["total_words"],
            "exact_matches": test_metrics["exact_matches"],
            "best_epoch": best_epoch,
            "params_total": params["total"],
            "training_seconds": total_time,
            "train_words_per_epoch": train_samples,
            "epochs": epochs,
            "device": str(device),
        },
        "normalization": {"mean": round(mean, 4), "std": round(std, 4)},
        "training_history": history,
        "sample_predictions": test_metrics["samples"],
    }
    CRNN_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[CRNN-CTC EVAL] Test Word Acc={test_metrics['word_accuracy']*100:.2f}% | "
        f"CER={test_metrics['cer']*100:.2f}% | Saved -> {CRNN_METRICS_PATH}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train experimental CRNN+CTC on synthetic EMNIST words")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--train-samples", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    args = parser.parse_args()
    train_crnn(epochs=args.epochs, train_samples=args.train_samples, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
