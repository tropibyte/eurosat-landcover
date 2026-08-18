"""EuroSAT data access, class-count verification, and stratified splitting.

The dataset ships as a single flat ImageFolder tree with no train/test split,
so the split is constructed here and persisted to disk for reproducibility.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split
from torchvision.datasets import EuroSAT

# Fixed for every run and reported in the README. Changing this changes the split.
SEED = 42

# train / val / test. Val is carved out of the post-test remainder.
TEST_FRACTION = 0.15
VAL_FRACTION = 0.15

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
SPLIT_PATH = Path(__file__).resolve().parent.parent / "splits" / "split_seed42.json"


def load_dataset(root: Path = DATA_ROOT, download: bool = True) -> EuroSAT:
    """Load EuroSAT, downloading on first use.

    Primary source is the torchvision downloader. If it fails, see the README
    for the Zenodo and phelber/EuroSAT fallbacks -- both produce the same
    ``2750/<class>/`` tree that this function expects, so a manual unpack into
    ``data/eurosat/`` lets you call this with download=False.
    """
    return EuroSAT(root=str(root), download=download)


def class_counts(dataset: EuroSAT) -> dict[str, int]:
    """Actual per-class image counts, verified at load time rather than assumed."""
    counts = Counter(dataset.targets)
    return {dataset.classes[idx]: counts[idx] for idx in range(len(dataset.classes))}


def stratified_split(
    dataset: EuroSAT,
    seed: int = SEED,
    test_fraction: float = TEST_FRACTION,
    val_fraction: float = VAL_FRACTION,
) -> dict[str, list[int]]:
    """Split indices three ways, preserving class proportions in each split.

    Stratifying matters here because the classes are imbalanced (see
    class_counts); a uniform random split would let the ratios drift between
    train and test and make the test score harder to interpret.
    """
    indices = list(range(len(dataset)))
    labels = list(dataset.targets)

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_fraction,
        random_state=seed,
        stratify=labels,
    )

    # Re-scale the val fraction so it is that share of the *whole* dataset,
    # not of the remainder.
    train_val_labels = [labels[i] for i in train_val_idx]
    val_share = val_fraction / (1.0 - test_fraction)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_share,
        random_state=seed,
        stratify=train_val_labels,
    )

    return {"train": sorted(train_idx), "val": sorted(val_idx), "test": sorted(test_idx)}


def save_split(split: dict[str, list[int]], dataset: EuroSAT, path: Path = SPLIT_PATH) -> None:
    """Persist indices plus the parameters that produced them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": SEED,
        "test_fraction": TEST_FRACTION,
        "val_fraction": VAL_FRACTION,
        "classes": dataset.classes,
        "total_images": len(dataset),
        "indices": split,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_split(path: Path = SPLIT_PATH) -> dict[str, list[int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["indices"]


def split_class_distribution(
    dataset: EuroSAT, split: dict[str, list[int]]
) -> dict[str, dict[str, int]]:
    """Per-class counts within each split, to confirm stratification held."""
    out: dict[str, dict[str, int]] = {}
    for name, idxs in split.items():
        counts = Counter(dataset.targets[i] for i in idxs)
        out[name] = {dataset.classes[c]: counts[c] for c in range(len(dataset.classes))}
    return out
