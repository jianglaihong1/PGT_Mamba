"""Standalone implementation of the archived three-stage training protocol."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .data import EEGDataset, load_splits
from .losses import confuse_n2w, supcon
from .model import PGTMamba, canonical_state

STAGES = ("pretrain", "finetune", "refine")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@contextmanager
def preserve_rng():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng():
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def read_config(path):
    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    if "base" in config:
        if set(config) != {"name", "splits", "base"}:
            raise ValueError("Dataset configurations contain only name, splits and base.")
        protocol = json.loads((path.parent / config["base"]).read_text(encoding="utf-8"))
        config = {**protocol, "name": config["name"], "splits": config["splits"]}
    if config["model"]["sequence_epochs"] != 10 or config["model"]["sample_rate"] != 100:
        raise ValueError("This release implements the final 100 Hz, K=10 pipeline.")
    splits = load_splits(path.parent / config["splits"])
    if splits["sample_rate"] != config["model"]["sample_rate"] or splits["sequence_epochs"] != config["model"]["sequence_epochs"]:
        raise ValueError("Model and dataset sampling/window settings differ.")
    return config, splits


def parse_folds(value, count):
    if value == "all":
        return list(range(1, count + 1))
    folds = []
    for token in value.split(","):
        if "-" in token:
            start, end = map(int, token.split("-"))
            if start > end:
                raise ValueError("Fold ranges must be ascending.")
            folds.extend(range(start, end + 1))
        else:
            folds.append(int(token))
    if not folds or len(set(folds)) != len(folds) or any(f not in range(1, count + 1) for f in folds):
        raise ValueError(f"Use distinct folds in 1..{count}, e.g. all or 1,3,6.")
    return folds


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_weights(model, path, from_pretrain=False):
    state = canonical_state(torch.load(path, map_location="cpu", weights_only=True))
    if not from_pretrain:
        model.load_state_dict(state, strict=True)
        return
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected_missing = {key for key in model.state_dict() if key.startswith("backbone.seq_attn.")}
    expected_extra = {"proj.0.weight", "proj.0.bias", "proj.2.weight", "proj.2.bias"}
    if set(missing) != expected_missing or set(unexpected) != expected_extra:
        raise ValueError(f"Unexpected pretrain transfer: missing={missing}, unexpected={unexpected}")


def objective(output, labels, stage, settings, training=False):
    if stage == "pretrain":
        if training:
            first, second = torch.split(output, [labels.size(0), labels.size(0)], dim=0)
            features = torch.cat([first.unsqueeze(1), second.unsqueeze(1)], dim=1)
        else:
            features = output.unsqueeze(1).repeat(1, 2, 1)
        return supcon(features, labels, settings["temperature"])
    if stage == "finetune":
        return confuse_n2w(output, labels, settings["gamma"], settings["coefficient"], settings["true_boost"])
    return F.cross_entropy(output, labels)


def metrics(confusion):
    confusion = np.asarray(confusion, dtype=np.int64)
    count = int(confusion.sum())
    if count == 0:
        raise ValueError("No evaluated targets.")
    actual, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    diagonal = confusion.diagonal()
    f1 = np.divide(2.0 * diagonal, actual + predicted,
                   out=np.zeros(5, dtype=float), where=(actual + predicted) != 0)
    accuracy = float(diagonal.sum() / count)
    expected = float(np.dot(actual.astype(float), predicted) / count ** 2)
    return {"samples": count, "correct": int(diagonal.sum()), "accuracy_percent": accuracy * 100,
            "macro_f1_percent": float(f1.mean() * 100),
            "kappa": (accuracy - expected) / (1 - expected) if expected != 1 else None,
            "per_class_f1_percent": (f1 * 100).tolist(), "confusion_matrix": confusion.tolist()}


@torch.no_grad()
def validate(model, loader, stage, settings):
    model.eval()
    loss_sum, total, correct = 0.0, 0, 0
    for inputs, labels in loader:
        labels = labels.cuda()
        output = model(inputs.cuda())
        loss_sum += objective(output, labels, stage, settings).item()
        total += labels.numel()
        if stage != "pretrain":
            correct += (output.argmax(1) == labels).sum().item()
    if not total or not math.isfinite(loss_sum):
        raise RuntimeError("Empty or non-finite validation.")
    # Preserve the historical sum of batch-mean losses (not a sample-weighted mean).
    return {"loss": loss_sum, "accuracy": 100.0 * correct / total if stage != "pretrain" else None,
            "samples": total}


class Selection:
    def __init__(self, settings):
        self.settings, self.best, self.bad = settings, None, 0

    def update(self, report):
        score = report["accuracy"] if self.settings["select"] == "accuracy" else -report["loss"]
        if not math.isfinite(score):
            raise ValueError("Non-finite checkpoint selection score.")
        # With delta=0, equal scores count as improvements in the original pipeline.
        improved = self.best is None or score >= self.best + self.settings["delta"]
        if improved:
            self.best, self.bad = score, 0
        else:
            self.bad += 1
        return improved

    @property
    def stopped(self):
        return self.bad >= self.settings["patience"]


class StageTrainer:
    """Own one fold/stage: initialize, fit, select, then reload and validate.

    Construction order is deliberate: seed, initialize/transfer the model,
    construct loaders, configure trainable modules, and finally construct Adam.
    Dataset iteration and validation retain the archived random-number sequence.
    """

    def __init__(self, config, splits, data, output, fold, stage):
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU with mamba-ssm is required.")
        seed_everything(config["seed"])
        self.config, self.splits = config, splits
        self.fold, self.stage = fold, stage
        self.settings, self.common = config["stages"][stage], config["training"]
        self.directory = Path(output) / f"fold{fold:02d}"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.directory / f"{stage}.pt"
        self.journal = self.directory / f"{stage}.jsonl"
        if self.checkpoint.exists() or self.journal.exists():
            raise FileExistsError(f"Existing stage output: {self.directory}/{stage}.*; use a new output directory.")
        self.source = (None if stage == "pretrain" else
                       self.directory / f"{STAGES[STAGES.index(stage) - 1]}.pt")
        self.model = self.build_model()
        self.train_loader, self.validation_loader = self.build_loaders(data)
        self.configure_training()
        self.optimizer = torch.optim.Adam(
            [parameter for parameter in self.model.parameters() if parameter.requires_grad],
            lr=self.settings["lr"], weight_decay=self.common["weight_decay"])
        self.selection = Selection(self.settings)
        self.step, self.epoch, self.selected = 0, -1, None

    def build_model(self):
        model = PGTMamba(self.config["model"], pretrain=self.stage == "pretrain")
        if self.source is not None:
            load_weights(model, self.source, from_pretrain=self.stage == "finetune")
        model.cuda()
        return model

    def build_loaders(self, data):
        args = {"batch_size": self.common["batch_size"],
                "num_workers": self.common["num_workers"], "pin_memory": True}
        pretrain = self.stage == "pretrain"
        train = DataLoader(EEGDataset(data, self.splits, self.fold, "train", pretrain),
                           shuffle=True, **args)
        validation = DataLoader(EEGDataset(data, self.splits, self.fold, "val", pretrain),
                                shuffle=pretrain, **args)
        return train, validation

    def configure_training(self):
        if self.stage == "pretrain":
            self.model.train()
        else:
            self.model.finetune_mode(self.common["unfreeze_last_layers"])

    def record_validation(self):
        report = validate(self.model, self.validation_loader, self.stage, self.settings)
        improved = self.selection.update(report)
        entry = {"fold": self.fold, "stage": self.stage, "epoch": self.epoch,
                 "step": self.step, **report, "selected": improved,
                 "patience_used": self.selection.bad,
                 "learning_rate": self.optimizer.param_groups[0]["lr"]}
        if improved:
            temporary = self.checkpoint.with_suffix(".tmp")
            torch.save(self.model.state_dict(), temporary)
            temporary.replace(self.checkpoint)
            self.selected = entry
        with self.journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
        print(json.dumps(entry), flush=True)
        self.configure_training()

    def set_epoch_learning_rate(self):
        if "cosine_min_ratio" in self.settings:
            progress = self.epoch / max(1, self.settings["epochs"] - 1)
            minimum = self.settings["cosine_min_ratio"]
            factor = minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2
            for group in self.optimizer.param_groups:
                group["lr"] = self.settings["lr"] * factor

    def train_epoch(self):
        self.configure_training()
        self.set_epoch_learning_rate()
        for inputs, labels in self.train_loader:
            labels = labels.cuda()
            if self.stage == "pretrain":
                inputs = torch.cat([inputs[0], inputs[1]], dim=0)
            loss = objective(self.model(inputs.cuda()), labels, self.stage,
                             self.settings, training=True)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at fold {self.fold}, stage {self.stage}, step {self.step}.")
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.step += 1
            if self.step % self.settings["validate_every"] == 0:
                self.record_validation()
                if self.selection.stopped:
                    break

    def finalize(self):
        if not self.checkpoint.exists():
            # Preserve the fallback when no periodic validation was reached.
            torch.save(self.model.state_dict(), self.checkpoint)
        load_weights(self.model, self.checkpoint)
        final_validation = validate(self.model, self.validation_loader, self.stage, self.settings)
        report = {"completed": True, "fold": self.fold, "stage": self.stage,
                  "optimizer_steps": self.step, "selected": self.selected,
                  "validation": final_validation, "checkpoint_sha256": sha256(self.checkpoint),
                  "source_sha256": sha256(self.source) if self.source else None,
                  "config": self.config, "splits": self.splits}
        write_json(self.directory / f"{self.stage}.json", report)
        return report

    def run(self):
        if self.settings.get("initial_validation"):
            with preserve_rng():
                self.record_validation()
        for self.epoch in range(self.settings["epochs"]):
            self.train_epoch()
            print(f"fold={self.fold} stage={self.stage} epoch={self.epoch} steps={self.step}", flush=True)
            if self.selection.stopped:
                break
        return self.finalize()


def run_stage(config, splits, data, output, fold, stage):
    """Compatibility entry point shared by the CLI and reproducibility checks."""
    return StageTrainer(config, splits, data, output, fold, stage).run()
