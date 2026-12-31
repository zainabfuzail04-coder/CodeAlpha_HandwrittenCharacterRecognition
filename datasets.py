"""Dataset loading, EMNIST orientation fix, deterministic splits, and verification plots."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from src.constants import (
    DATA_DIR,
    DATASET_STATS_PATH,
    EMNIST_BALANCED_CLASSES,
    EMNIST_MEAN,
    EMNIST_STD,
    MNIST_CLASSES,
    MNIST_MEAN,
    MNIST_STD,
    REPORTS_DIR,
    SEED,
)


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fix_emnist_orientation(img: Image.Image) -> Image.Image:
    """Fix EMNIST's rotated/flipped storage orientation.

    EMNIST images in torchvision are stored transposed (90 deg rotated + flipped horizontally).
    Transposing the pixel array (W <-> H) restores upright, left-to-right characters.
    Equivalently: np.transpose(arr, (1, 0)).
    """
    arr = np.array(img, dtype=np.uint8)
    fixed = np.transpose(arr, (1, 0))
    return Image.fromarray(fixed, mode="L")


def fix_emnist_tensor(t: torch.Tensor) -> torch.Tensor:
    """Fix orientation for a (..., H, W) EMNIST tensor via last-two-dim transpose."""
    return t.transpose(-2, -1)


class TransformedSubset(Dataset):
    """Wrap a Subset or Dataset with a deterministic or augmenting transform."""

    def __init__(self, base: Dataset, indices: np.ndarray, transform=None) -> None:
        self.base = base
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        img, target = self.base[int(self.indices[idx])]
        if self.transform is not None:
            img = self.transform(img)
        return img, int(target)


class TensorMemoryDataset(Dataset):
    """Fast in-memory tensor dataset that applies optional augmentation per sample.

    Preloading 28x28 uint8 arrays into RAM dramatically accelerates CPU training
    while keeping augmentation genuinely stochastic every epoch.
    """

    def __init__(
        self,
        images: np.ndarray,  # (N, 28, 28) uint8
        labels: np.ndarray,  # (N,) int64
        mean: float,
        std: float,
        augment: bool = False,
    ) -> None:
        self.images = images
        self.labels = labels
        self.mean = mean
        self.std = std
        self.augment = augment
        self.aug_transform = transforms.Compose([
            transforms.RandomAffine(
                degrees=12,
                translate=(0.08, 0.08),
                scale=(0.90, 1.10),
                shear=10,
                fill=0,
            ),
        ]) if augment else None

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        arr = self.images[idx]
        if self.aug_transform is not None:
            pil = Image.fromarray(arr, mode="L")
            pil = self.aug_transform(pil)
            arr = np.array(pil, dtype=np.uint8)
        x = (arr.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(x).unsqueeze(0), int(self.labels[idx])


def _stratified_split_indices(labels: np.ndarray, val_ratio: float = 0.1, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically split indices into stratified train and validation sets."""
    rng = np.random.default_rng(seed)
    train_idx = []
    val_idx = []
    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_ratio)))
        val_idx.append(cls_idx[:n_val])
        train_idx.append(cls_idx[n_val:])
    train_arr = np.concatenate(train_idx)
    val_arr = np.concatenate(val_idx)
    rng.shuffle(train_arr)
    rng.shuffle(val_arr)
    return train_arr, val_arr


def load_raw_arrays(dataset_name: str, download: bool = True) -> Dict[str, np.ndarray]:
    """Load MNIST or orientation-corrected EMNIST Balanced as raw uint8 numpy arrays."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    name = dataset_name.lower()
    if name == "mnist":
        tr_ds = datasets.MNIST(root=str(DATA_DIR), train=True, download=download)
        te_ds = datasets.MNIST(root=str(DATA_DIR), train=False, download=download)
        tr_imgs = tr_ds.data.numpy().astype(np.uint8)
        tr_lbls = tr_ds.targets.numpy().astype(np.int64)
        te_imgs = te_ds.data.numpy().astype(np.uint8)
        te_lbls = te_ds.targets.numpy().astype(np.int64)
        classes = MNIST_CLASSES
        mean, std = MNIST_MEAN[0], MNIST_STD[0]
    elif name == "emnist":
        tr_ds = datasets.EMNIST(root=str(DATA_DIR), split="balanced", train=True, download=download)
        te_ds = datasets.EMNIST(root=str(DATA_DIR), split="balanced", train=False, download=download)
        # Critical EMNIST orientation fix: transpose (H, W) per image
        tr_imgs = np.transpose(tr_ds.data.numpy(), (0, 2, 1)).copy().astype(np.uint8)
        tr_lbls = tr_ds.targets.numpy().astype(np.int64)
        te_imgs = np.transpose(te_ds.data.numpy(), (0, 2, 1)).copy().astype(np.uint8)
        te_lbls = te_ds.targets.numpy().astype(np.int64)
        classes = EMNIST_BALANCED_CLASSES
        # Compute real stats from training split (no leakage from test)
        mean = float((tr_imgs.astype(np.float32) / 255.0).mean())
        std = float((tr_imgs.astype(np.float32) / 255.0).std())
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    train_idx, val_idx = _stratified_split_indices(tr_lbls, val_ratio=0.10, seed=SEED)
    return {
        "train_images": tr_imgs[train_idx],
        "train_labels": tr_lbls[train_idx],
        "val_images": tr_imgs[val_idx],
        "val_labels": tr_lbls[val_idx],
        "test_images": te_imgs,
        "test_labels": te_lbls,
        "raw_emnist_sample": tr_ds.data.numpy()[:16].copy() if name == "emnist" else tr_ds.data.numpy()[:16].copy(),
        "raw_emnist_labels": tr_ds.targets.numpy()[:16].copy(),
        "classes": np.array(classes),
        "mean": np.array(mean, dtype=np.float32),
        "std": np.array(std, dtype=np.float32),
    }


def get_dataloaders(
    dataset_name: str,
    batch_size: int = 128,
    num_workers: int = 0,
    val_ratio: float = 0.10,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """Return train/val/test DataLoaders and metadata dictionary."""
    data = load_raw_arrays(dataset_name, download=download)
    mean = float(data["mean"])
    std = float(data["std"])
    classes = list(data["classes"])

    train_ds = TensorMemoryDataset(data["train_images"], data["train_labels"], mean=mean, std=std, augment=True)
    val_ds = TensorMemoryDataset(data["val_images"], data["val_labels"], mean=mean, std=std, augment=False)
    test_ds = TensorMemoryDataset(data["test_images"], data["test_labels"], mean=mean, std=std, augment=False)

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=g)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=num_workers)

    meta = {
        "name": dataset_name.lower(),
        "classes": classes,
        "num_classes": len(classes),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "train_count": int(len(train_ds)),
        "val_count": int(len(val_ds)),
        "test_count": int(len(test_ds)),
        "total_count": int(len(train_ds) + len(val_ds) + len(test_ds)),
        "image_shape": [1, 28, 28],
    }
    return train_loader, val_loader, test_loader, meta


def save_emnist_orientation_verification(
    output_path: Path = REPORTS_DIR / "emnist_orientation_check.png",
) -> Path:
    """Save a before-vs-after visual verification sheet for EMNIST orientation."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ds = datasets.EMNIST(root=str(DATA_DIR), split="balanced", train=True, download=True)
    # Pick 12 distinct classes including asymmetric characters (F, G, J, L, N, P, Q, R, a, e, g, 7)
    target_chars = ["2", "4", "7", "F", "G", "J", "L", "N", "P", "R", "e", "g"]
    target_ids = [EMNIST_BALANCED_CLASSES.index(ch) for ch in target_chars]

    samples = []
    targets = ds.targets.numpy()
    raw_all = ds.data.numpy()
    for ch, cid in zip(target_chars, target_ids):
        idx = int(np.where(targets == cid)[0][0])
        samples.append((ch, raw_all[idx]))

    fig, axes = plt.subplots(2, len(samples), figsize=(15, 3.6), facecolor="#0B1020")
    fig.suptitle(
        "EMNIST Balanced Orientation Fix Verification  (Top: Raw Torchvision  |  Bottom: Transposed Upright)",
        color="#F1F5F9",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    for col, (ch, raw_img) in enumerate(samples):
        fixed_img = np.transpose(raw_img, (1, 0))
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        ax_top.imshow(raw_img, cmap="gray")
        ax_top.set_title(f"raw '{ch}'", color="#FB7185", fontsize=9)
        ax_top.axis("off")

        ax_bot.imshow(fixed_img, cmap="gray")
        ax_bot.set_title(f"fixed '{ch}'", color="#34D399", fontsize=9)
        ax_bot.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(output_path, dpi=150, facecolor="#0B1020")
    plt.close(fig)
    return output_path


def save_mnist_samples_sheet(output_path: Path = REPORTS_DIR / "mnist_samples.png") -> Path:
    """Save a small grid of MNIST training digits for visual verification and README."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ds = datasets.MNIST(root=str(DATA_DIR), train=True, download=True)
    imgs = ds.data.numpy()
    lbls = ds.targets.numpy()

    fig, axes = plt.subplots(2, 10, figsize=(12, 2.8), facecolor="#0B1020")
    fig.suptitle("MNIST Digits — Sample Images (0–9)", color="#F1F5F9", fontsize=11, fontweight="bold", y=0.97)
    for d in range(10):
        idxs = np.where(lbls == d)[0][:2]
        for r in range(2):
            ax = axes[r, d]
            ax.imshow(imgs[idxs[r]], cmap="gray")
            if r == 0:
                ax.set_title(str(d), color="#22D3EE", fontsize=10, fontweight="bold")
            ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(output_path, dpi=140, facecolor="#0B1020")
    plt.close(fig)
    return output_path


def prepare_and_verify_datasets() -> Dict:
    """Download both datasets, compute real stats, save verification PNGs and dataset_stats.json."""
    set_seed(SEED)
    mnist_data = load_raw_arrays("mnist", download=True)
    emnist_data = load_raw_arrays("emnist", download=True)

    # Check class balance and missing/corrupt values
    def _audit(data: Dict[str, np.ndarray], name: str) -> Dict:
        tr_imgs = data["train_images"]
        te_imgs = data["test_images"]
        tr_lbls = data["train_labels"]
        va_lbls = data["val_labels"]
        te_lbls = data["test_labels"]
        counts_tr = np.bincount(tr_lbls, minlength=len(data["classes"])).tolist()
        return {
            "name": name,
            "num_classes": int(len(data["classes"])),
            "classes": list(data["classes"]),
            "train_count": int(len(tr_lbls)),
            "val_count": int(len(va_lbls)),
            "test_count": int(len(te_lbls)),
            "total_count": int(len(tr_lbls) + len(va_lbls) + len(te_lbls)),
            "mean": round(float(data["mean"]), 4),
            "std": round(float(data["std"]), 4),
            "null_pixels": int(np.isnan(tr_imgs).sum() + np.isnan(te_imgs).sum()),
            "min_class_count_train": int(min(counts_tr)),
            "max_class_count_train": int(max(counts_tr)),
            "class_counts_train": counts_tr,
        }

    stats = {
        "mnist": _audit(mnist_data, "MNIST Digits"),
        "emnist": _audit(emnist_data, "EMNIST Balanced"),
        "emnist_orientation_fix": "np.transpose(img, (1, 0))",
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    save_emnist_orientation_verification()
    save_mnist_samples_sheet()
    return stats


if __name__ == "__main__":
    result = prepare_and_verify_datasets()
    print(json.dumps({
        "mnist": {k: v for k, v in result["mnist"].items() if k != "class_counts_train"},
        "emnist": {k: v for k, v in result["emnist"].items() if k != "class_counts_train"},
    }, indent=2))
    print("Saved verification plots to reports/emnist_orientation_check.png and reports/mnist_samples.png")
