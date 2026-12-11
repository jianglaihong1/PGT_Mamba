"""Archived subject-disjoint splits and within-recording K=10 windows."""
import json
from pathlib import Path
import re
import numpy as np
import torch
from torch.utils.data import Dataset
from .augment import augment_sequence


def load_splits(path):
    splits = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(splits, dict):
        raise ValueError("The split manifest must be an object.")
    for key in ("dataset", "channel"):
        if not isinstance(splits.get(key), str) or not splits[key].strip():
            raise ValueError(f"The split manifest needs a nonempty {key}.")
    if splits.get("sample_rate") != 100 or splits.get("sequence_epochs") != 10:
        raise ValueError("The released pipeline requires 100 Hz and K=10.")
    recordings, folds = splits.get("recordings"), splits.get("folds")
    if not isinstance(recordings, list) or not recordings:
        raise ValueError("The split manifest needs a nonempty recording list.")
    names, subjects, epochs, targets = set(), set(), 0, 0
    for record in recordings:
        if not isinstance(record, dict):
            raise ValueError("Each recording must specify file, subject and epochs.")
        name, subject, count = record.get("file"), record.get("subject"), record.get("epochs")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.npz", name):
            raise ValueError(f"Recording filenames must be safe .npz basenames: {name!r}.")
        if name in names:
            raise ValueError(f"Duplicate recording filename: {name}.")
        if type(subject) is not int or subject < 0:
            raise ValueError(f"{name}: subject must be a nonnegative integer.")
        if type(count) is not int or count < 10:
            raise ValueError(f"{name}: expected at least ten epochs.")
        names.add(name)
        subjects.add(subject)
        epochs += count
        targets += count - 9
    for key, total in (("expected_epochs", epochs), ("expected_targets", targets)):
        if type(splits.get(key)) is not int or splits[key] != total:
            raise ValueError(f"{key} must equal the recording total {total}.")
    if not isinstance(folds, list) or not folds:
        raise ValueError("The split manifest needs a nonempty fold list.")
    tested = []
    for number, fold in enumerate(folds, 1):
        if not isinstance(fold, dict):
            raise ValueError(f"Fold {number} must specify train, val and test subjects.")
        groups = []
        for subset in ("train", "val", "test"):
            group = fold.get(subset)
            if (not isinstance(group, list) or not group
                    or any(type(subject) is not int for subject in group)
                    or len(set(group)) != len(group)):
                raise ValueError(f"Fold {number}: {subset} needs distinct subject IDs.")
            groups.append(set(group))
        train, val, test = groups
        if train & val or train & test or val & test:
            raise ValueError(f"Fold {number}: train, val and test subjects overlap.")
        if train | val | test != subjects:
            raise ValueError(f"Fold {number}: subjects must partition the complete dataset.")
        tested.extend(fold["test"])
    if sorted(tested) != sorted(subjects):
        raise ValueError("Each subject must appear in the test partition exactly once.")
    return splits


def recording_names(splits, fold, subset):
    if type(fold) is not int or fold not in range(1, len(splits["folds"]) + 1):
        raise ValueError(f"fold must be in 1..{len(splits['folds'])}.")
    if subset not in ("train", "val", "test"):
        raise ValueError("subset must be train, val or test.")
    subjects = set(splits["folds"][fold - 1][subset])
    # Preserve the archived recording order; it also determines window order.
    return [record["file"] for record in splits["recordings"] if record["subject"] in subjects]


class EEGDataset(Dataset):
    def __init__(self, root, splits, fold, subset, pretrain=False):
        self.augment = pretrain and subset == "train"
        self.names = recording_names(splits, fold, subset)
        expected = {record["file"]: record["epochs"] for record in splits["recordings"]}
        self.signals, self.labels, self.windows = [], [], []
        for record, name in enumerate(self.names):
            with np.load(Path(root) / name, allow_pickle=False) as data:
                x, y = data["x"], data["y"]
            if y.ndim != 1 or x.shape != (len(y), 3000) or len(y) < 10:
                raise ValueError(f"{name}: expected x=[epochs,3000], y=[epochs], >=10 epochs.")
            if len(y) != expected[name]:
                raise ValueError(f"{name}: expected {expected[name]} epochs from the manifest; found {len(y)}.")
            if not np.isfinite(x).all() or not np.isin(y, np.arange(5)).all():
                raise ValueError(f"{name}: invalid signal or label.")
            if x.dtype != np.float32 or not np.issubdtype(y.dtype, np.integer):
                raise ValueError(f"{name}: expected float32 physical microvolts and integer labels.")
            self.signals.append(x)
            self.labels.append(y)
            self.windows.extend((record, start) for start in range(len(y) - 9))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        record, start = self.windows[index]
        x = self.signals[record][start:start + 10]
        y = torch.tensor(int(self.labels[record][start + 9]), dtype=torch.long)
        if self.augment:
            views = [augment_sequence(x), augment_sequence(x)]
            return [torch.from_numpy(view.reshape(1, 30000)).float() for view in views], y
        return torch.from_numpy(x.reshape(1, 30000)).float(), y
