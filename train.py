"""Training script for MNIST Digits CNN and EMNIST Balanced CNN."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.constants import MODEL_CONFIGS, MODELS_DIR, SEED
from src.datasets import get_dataloaders, set_seed
from src.model import CharacterCNN, count_parameters


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * y.size(0)
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(y.size(0))
    return {
        "loss": total_loss / max(1, total),
        "accuracy": correct / max(1, total),
    }


def train_model(
    dataset_name: str,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    patience: int = 4,
    label_smoothing: float = 0.0,
    channels: tuple[int, int, int] = (32, 64, 128),
    hidden_dim: int = 256,
    seed: int = SEED,
) -> Dict:
    """Train a CharacterCNN with AdamW, cosine LR decay, early stopping, and best checkpointing."""
    set_seed(seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    cfg = MODEL_CONFIGS[dataset_name]

    train_loader, val_loader, test_loader, data_meta = get_dataloaders(
        dataset_name=dataset_name,
        batch_size=batch_size,
        num_workers=0,
        download=True,
    )

    model = CharacterCNN(
        num_classes=cfg["num_classes"],
        channels=channels,
        hidden_dim=hidden_dim,
        conv_dropout=0.12 if dataset_name == "mnist" else 0.15,
        fc_dropout=0.35 if dataset_name == "mnist" else 0.40,
    ).to(device)

    params = count_parameters(model)
    print(f"\n[{dataset_name.upper()}] Device={device} | Params={params['total']:,} | Train={data_meta['train_count']} | Val={data_meta['val_count']} | Test={data_meta['test_count']}")

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    history: List[Dict] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    start_time = time.time()

    ckpt_path: Path = cfg["checkpoint"]

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * y.size(0)
            preds = logits.argmax(dim=1)
            running_correct += int((preds == y).sum().item())
            running_total += int(y.size(0))

        train_loss = running_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)
        val_stats = evaluate_loader(model, val_loader, val_criterion, device)
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        ep_time = time.time() - ep_t0
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_stats["loss"], 5),
            "train_acc": round(train_acc, 5),
            "val_acc": round(val_stats["accuracy"], 5),
            "lr": round(current_lr, 7),
            "seconds": round(ep_time, 2),
        }
        history.append(record)

        improved = (val_stats["accuracy"] > best_val_acc + 1e-4) or (
            abs(val_stats["accuracy"] - best_val_acc) <= 1e-4 and val_stats["loss"] < best_val_loss
        )
        marker = ""
        if improved:
            best_val_acc = val_stats["accuracy"]
            best_val_loss = val_stats["loss"]
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "dataset": dataset_name,
                    "model_config": model.config_dict(),
                    "state_dict": model.state_dict(),
                    "classes": data_meta["classes"],
                    "mean": data_meta["mean"],
                    "std": data_meta["std"],
                    "best_epoch": best_epoch,
                    "best_val_acc": round(best_val_acc, 5),
                    "best_val_loss": round(best_val_loss, 5),
                    "params": params,
                    "history": history,
                    "train_meta": {
                        "epochs_requested": epochs,
                        "batch_size": batch_size,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "label_smoothing": label_smoothing,
                        "seed": seed,
                        "device": str(device),
                        "optimizer": "AdamW",
                        "scheduler": "CosineAnnealingLR",
                        "total_seconds": round(time.time() - start_time, 2),
                        "data_meta": data_meta,
                    },
                },
                ckpt_path,
            )
            marker = " *BEST*"
        else:
            epochs_without_improve += 1

        print(
            f"  Epoch {epoch:02d}/{epochs:02d} ({ep_time:5.1f}s) | "
            f"train_loss={train_loss:.4f} acc={train_acc*100:5.2f}% | "
            f"val_loss={val_stats['loss']:.4f} acc={val_stats['accuracy']*100:5.2f}% | "
            f"lr={current_lr:.5f}{marker}",
            flush=True,
        )

        if epochs_without_improve >= patience:
            print(f"  Early stopping triggered at epoch {epoch} (no improvement for {patience} epochs).", flush=True)
            break

    total_time = round(time.time() - start_time, 2)
    # Persist updated total training duration and final history inside best checkpoint
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved["history"] = history
    saved["train_meta"]["total_seconds"] = total_time
    saved["train_meta"]["epochs_completed"] = len(history)
    torch.save(saved, ckpt_path)

    print(f"[{dataset_name.upper()}] Finished in {total_time:.1f}s | Best Epoch={best_epoch} | Best Val Acc={best_val_acc*100:.2f}%")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CharacterCNN on MNIST or EMNIST Balanced")
    parser.add_argument("--dataset", choices=["mnist", "emnist"], required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    args = parser.parse_args()

    if args.dataset == "emnist":
        channels = (32, 64, 128)
        hidden_dim = 256
    else:
        channels = (24, 48, 96)
        hidden_dim = 192

    train_model(
        dataset_name=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        label_smoothing=args.label_smoothing,
        channels=channels,
        hidden_dim=hidden_dim,
    )


if __name__ == "__main__":
    main()
