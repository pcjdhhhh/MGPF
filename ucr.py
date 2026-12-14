from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Dataset:
    name: str
    train: Path
    test: Path


def split_file(folder: Path, split: str) -> Path | None:
    stem = f"{folder.name}_{split}"
    return next((folder / f"{stem}{suffix}" for suffix in ("", ".tsv", ".csv", ".txt")
                 if (folder / f"{stem}{suffix}").is_file()), None)


def select_datasets(root: Path, holdout_file: Path, split: str, names: list[str]) -> list[Dataset]:
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}. See the README for the expected layout.")
    available = {}
    for folder in sorted(root.iterdir()):
        if folder.is_dir():
            train, test = split_file(folder, "TRAIN"), split_file(folder, "TEST")
            if train is not None and test is not None:
                available[folder.name] = Dataset(folder.name, train, test)

    if names:
        chosen = list(dict.fromkeys(names))
    elif split == "holdout":
        chosen = holdout_file.read_text(encoding="utf-8").split()
        if len(chosen) != 88 or len(set(chosen)) != 88:
            raise ValueError("The holdout manifest must list 88 unique dataset names.")
    else:
        chosen = sorted(available)
    missing = sorted(set(chosen) - set(available))
    if missing:
        raise ValueError(f"Missing TRAIN or TEST files under {root}: {', '.join(missing)}")
    if not chosen:
        raise ValueError(f"No datasets with TRAIN and TEST files found under {root}.")
    return [available[name] for name in chosen]


def read_split(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8-sig") as stream:
        first_line = next((line for line in stream if line.strip()), "")
        if not first_line:
            raise ValueError(f"Empty dataset file: {path}")
        delimiter = "," if "," in first_line else None
        stream.seek(0)
        records = np.loadtxt(stream, delimiter=delimiter, ndmin=2)
    if records.shape[1] < 2 or not np.isfinite(records).all():
        raise ValueError(f"Expected a finite label and fixed-length numeric series on each row of {path}.")
    return records


def load_dataset(dataset: Dataset) -> tuple[np.ndarray, np.ndarray, int]:
    train, test = read_split(dataset.train), read_split(dataset.test)
    if train.shape[1] != test.shape[1]:
        raise ValueError(f"TRAIN and TEST series lengths differ for {dataset.name}.")
    records = np.concatenate((train, test))
    classes, labels = np.unique(records[:, 0], return_inverse=True)
    return np.ascontiguousarray(records[:, 1:]), labels, len(classes)
