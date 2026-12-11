"""Evaluate final checkpoints; pool every held-out last-epoch prediction."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from pgtmamba.data import EEGDataset
from pgtmamba.engine import load_weights, metrics, parse_folds, read_config, seed_everything, sha256, write_json
from pgtmamba.model import PGTMamba


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--pattern", default="fold{fold:02d}/refine.pt",
                        help="Relative checkpoint pattern; legacy: ckpt_fold-{fold:02d}.pth")
    parser.add_argument("--folds", default="all")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")
    report_path = Path(args.report)
    if report_path.exists():
        raise FileExistsError(f"Refusing to replace {report_path}.")
    config, splits = read_config(args.config)
    seed_everything(config["seed"])
    model = PGTMamba(config["model"]).cuda().eval()
    pooled = np.zeros((5, 5), dtype=np.int64)
    folds = []
    for fold in parse_folds(args.folds, len(splits["folds"])):
        checkpoint = Path(args.checkpoints) / args.pattern.format(fold=fold)
        before = sha256(checkpoint)
        load_weights(model, checkpoint)
        dataset = EEGDataset(args.data, splits, fold, "test")
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        confusion = np.zeros((5, 5), dtype=np.int64)
        for inputs, labels in loader:
            predicted = model(inputs.cuda()).argmax(1).cpu().numpy()
            confusion += np.bincount(5 * labels.numpy() + predicted, minlength=25).reshape(5, 5)
        if sha256(checkpoint) != before:
            raise RuntimeError("Checkpoint changed during evaluation.")
        pooled += confusion
        folds.append({"fold": fold, "test_subjects": splits["folds"][fold - 1]["test"],
                      "recordings": dataset.names, "checkpoint_sha256": before, **metrics(confusion)})
        print(f"fold={fold:02d} accuracy={folds[-1]['accuracy_percent']:.4f}% samples={len(dataset)}", flush=True)
    if len(folds) == len(splits["folds"]) and int(pooled.sum()) != splits["expected_targets"]:
        raise ValueError(f"Expected {splits['expected_targets']} targets; found {int(pooled.sum())}. Check preprocessing.")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"dataset": splits["dataset"], "config": config, "splits": splits,
              "aggregation": "pooled held-out predictions (not the mean of fold metrics)",
              "classes": ["W", "N1", "N2", "N3", "REM"], "folds": folds, **metrics(pooled)}
    write_json(report_path, report)
    print(f"accuracy={report['accuracy_percent']:.8f}% macro-F1={report['macro_f1_percent']:.8f}% kappa={report['kappa']:.8f}")


if __name__ == "__main__":
    main()
