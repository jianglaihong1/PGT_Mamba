"""CPU checks for subject leakage, target alignment, objectives and selection."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from pgtmamba.data import EEGDataset, load_splits, recording_names
from pgtmamba.engine import Selection, metrics, parse_folds, read_config
from pgtmamba.losses import confuse_n2w, supcon
from pgtmamba.model import PGTMamba, canonical_state

ROOT = Path(__file__).resolve().parents[1]


def synthetic_manifest():
    return {
        "dataset": "synthetic", "channel": "test", "sample_rate": 100, "sequence_epochs": 10,
        "expected_epochs": 48, "expected_targets": 12,
        "recordings": [
            {"file": "night-z.npz", "subject": 10, "epochs": 12},
            {"file": "night-a.npz", "subject": 10, "epochs": 12},
            {"file": "second.npz", "subject": 20, "epochs": 12},
            {"file": "third.npz", "subject": 30, "epochs": 12},
        ],
        "folds": [
            {"train": [30], "val": [20], "test": [10]},
            {"train": [10], "val": [30], "test": [20]},
            {"train": [20], "val": [10], "test": [30]},
        ],
    }


def validate_manifest(manifest):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "split.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return load_splits(path)


class Contracts(unittest.TestCase):
    def test_all_three_archived_manifests_are_subject_disjoint_and_complete(self):
        expected = {"edf20": (20, 39, 20, 43869), "edf78": (10, 153, 78, 197975),
                    "isruc3": (10, 10, 10, 8799)}
        for name, (fold_count, record_count, subject_count, targets) in expected.items():
            with self.subTest(dataset=name):
                splits = load_splits(ROOT / f"splits/{name}.json")
                by_name = {r["file"]: r for r in splits["recordings"]}
                self.assertEqual(len(splits["folds"]), fold_count)
                self.assertEqual(len(by_name), record_count)
                self.assertEqual(len({r["subject"] for r in by_name.values()}), subject_count)
                self.assertEqual(splits["expected_targets"], targets)
                covered = []
                for fold in range(1, fold_count + 1):
                    groups = [recording_names(splits, fold, subset) for subset in ("train", "val", "test")]
                    subjects = [{by_name[file]["subject"] for file in group} for group in groups]
                    self.assertFalse(subjects[0] & subjects[1] or subjects[0] & subjects[2]
                                     or subjects[1] & subjects[2])
                    self.assertEqual(set.union(*subjects), {r["subject"] for r in by_name.values()})
                    covered.extend(groups[2])
                self.assertCountEqual(covered, by_name)
                self.assertEqual(sum(by_name[file]["epochs"] - 9 for file in covered), targets)

    def test_reordered_folds_follow_explicit_subjects_and_preserve_record_order(self):
        splits = synthetic_manifest()
        splits["folds"] = [splits["folds"][2], splits["folds"][0], splits["folds"][1]]
        splits = validate_manifest(splits)
        self.assertEqual(recording_names(splits, 1, "test"), ["third.npz"])
        self.assertEqual(recording_names(splits, 2, "test"), ["night-z.npz", "night-a.npz"])

    def test_split_manifest_rejects_leakage_missing_subjects_and_duplicate_folds(self):
        base = synthetic_manifest()
        bad = deepcopy(base)
        bad["folds"][0]["train"] = [20, 30]
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_manifest(bad)
        bad = deepcopy(base)
        bad["folds"][0]["train"] = [40]
        with self.assertRaisesRegex(ValueError, "partition"):
            validate_manifest(bad)
        bad = deepcopy(base)
        bad["folds"][0]["train"] = [30, 30]
        with self.assertRaisesRegex(ValueError, "distinct"):
            validate_manifest(bad)
        bad = deepcopy(base)
        bad["folds"][1] = deepcopy(bad["folds"][0])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            validate_manifest(bad)

    def test_manifest_rejects_unsafe_duplicate_filenames_and_wrong_totals(self):
        base = synthetic_manifest()
        for name in ("../escape.npz", r"..\escape.npz", "/absolute.npz", "C:escape.npz", "array.npy"):
            with self.subTest(filename=name):
                bad = deepcopy(base)
                bad["recordings"][0]["file"] = name
                with self.assertRaisesRegex(ValueError, "basename"):
                    validate_manifest(bad)
        bad = deepcopy(base)
        bad["recordings"][1]["file"] = bad["recordings"][0]["file"]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_manifest(bad)
        for key in ("expected_epochs", "expected_targets"):
            bad = deepcopy(base)
            bad[key] += 1
            with self.assertRaisesRegex(ValueError, key):
                validate_manifest(bad)
        bad = deepcopy(base)
        bad["recordings"][0]["epochs"] = 9
        with self.assertRaisesRegex(ValueError, "ten epochs"):
            validate_manifest(bad)

    def test_windows_stay_inside_recording_and_label_last_epoch(self):
        split = validate_manifest(synthetic_manifest())
        with tempfile.TemporaryDirectory() as directory:
            for i, name in enumerate(recording_names(split, 1, "test")):
                x = np.repeat((np.arange(12) + i * 100)[:, None], 3000, axis=1).astype(np.float32)
                np.savez(Path(directory) / name, x=x, y=np.arange(12, dtype=np.int32) % 5)
            dataset = EEGDataset(directory, split, 1, "test")
            self.assertEqual(len(dataset), 6)
            for i in range(6):
                signal, label = dataset[i]
                self.assertEqual(signal.shape, (1, 30000))
                self.assertEqual(signal[0, 0].item(), (i // 3) * 100 + i % 3)
                self.assertEqual(signal[0, -1].item() - signal[0, 0].item(), 9)
                self.assertEqual(label.item(), (i % 3 + 9) % 5)

    def test_data_must_match_archived_recording_length(self):
        split = validate_manifest(synthetic_manifest())
        with tempfile.TemporaryDirectory() as directory:
            np.savez(Path(directory) / "night-z.npz", x=np.zeros((11, 3000), dtype=np.float32),
                     y=np.zeros(11, dtype=np.int32))
            with self.assertRaisesRegex(ValueError, "expected 12 epochs.*found 11"):
                EEGDataset(directory, split, 1, "test")

    def test_supcon_matches_explicit_positive_pairs(self):
        x = torch.tensor([[[1., 0.], [.8, .6]], [[0., 1.], [.6, .8]], [[.8, .6], [1., 0.]]], requires_grad=True)
        labels = torch.tensor([0, 1, 0])
        features = torch.cat([x[:, 0], x[:, 1]])
        targets = labels.repeat(2)
        terms = []
        for i in range(6):
            choices = [j for j in range(6) if j != i]
            logp = torch.log_softmax(torch.stack([(features[i] * features[j]).sum() / .07 for j in choices]), 0)
            terms.append(-torch.stack([logp[k] for k,j in enumerate(choices) if targets[j] == targets[i]]).mean())
        self.assertTrue(torch.allclose(supcon(x, labels), torch.stack(terms).mean(), atol=1e-6))
        supcon(x, labels).backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_n2_wake_penalty_only_applies_to_n2(self):
        logits = torch.zeros(2, 5, requires_grad=True)
        labels = torch.tensor([2, 0])
        without = confuse_n2w(logits, labels, coefficient=0)
        with_penalty = confuse_n2w(logits, labels, coefficient=2)
        self.assertAlmostEqual((with_penalty - without).item(), .2, places=6)
        with_penalty.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_selection_preserves_refinement_source_on_ties(self):
        tracker = Selection({"select": "accuracy", "delta": 1e-8, "patience": 2})
        self.assertTrue(tracker.update({"accuracy": 80}))
        self.assertFalse(tracker.update({"accuracy": 80}))
        self.assertFalse(tracker.update({"accuracy": 79}))
        self.assertTrue(tracker.stopped)
        loss_tracker = Selection({"select": "loss", "delta": 0, "patience": 2})
        self.assertTrue(loss_tracker.update({"loss": 2}))
        self.assertTrue(loss_tracker.update({"loss": 2}))

    def test_checkpoint_alias_conflicts_fail(self):
        state = {"module.backbone.band_prior.k_bias": torch.tensor(1.),
                 "module.backbone.phys_prior.k_bias": torch.tensor(2.)}
        with self.assertRaises(ValueError):
            canonical_state(state)

    def test_pooled_reference_metrics(self):
        cm = [[9064,535,141,18,88], [475,1278,602,14,435], [385,382,15768,640,624],
              [40,13,613,5033,4], [102,330,819,3,6463]]
        result = metrics(cm)
        self.assertEqual(result["samples"], 43869)
        self.assertAlmostEqual(result["accuracy_percent"], 85.72340377031617)
        self.assertAlmostEqual(result["macro_f1_percent"], 79.92922327498805)
        self.assertAlmostEqual(result["kappa"], .804806474989793)

    def test_only_intended_finetune_parameters_train(self):
        config, _ = read_config(ROOT / "configs/edf20.json")
        model = PGTMamba(config["model"])
        model.finetune_mode(2)
        self.assertFalse(any(p.requires_grad for p in model.backbone.phys_prior.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.backbone.trunk[3].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.backbone.trunk[4].parameters()))
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 2879629)
        self.assertFalse(model.backbone.ms_fuse.training)
        self.assertTrue(model.backbone.seq_attn.training)

    def test_fold_parser_rejects_duplicate_or_out_of_range(self):
        self.assertEqual(parse_folds("1-3,5", 10), [1,2,3,5])
        for value in ["0", "11", "1,1", "2-1", "2-1,3", "1-0,2"]:
            with self.assertRaises(ValueError):
                parse_folds(value, 10)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA selective scan requires a GPU")
    def test_cuda_forward_and_backward_on_one_window(self):
        config, _ = read_config(ROOT / "configs/edf20.json")
        model = PGTMamba(config["model"]).cuda()
        model.finetune_mode(config["training"]["unfreeze_last_layers"])
        window = torch.randn(1, 10, 3000, device="cuda")
        logits = model(window)
        self.assertEqual(tuple(logits.shape), (1, 5))
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([2], device="cuda"))
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        for parameter in model.backbone.head.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())


if __name__ == "__main__":
    unittest.main()
