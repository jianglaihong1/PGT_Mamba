# PGT-Mamba

Implementation of **Physiology-Guided Temporal Dynamics Mamba for Single-Channel EEG Sleep Staging: A Controlled Evaluation of Spindle–Slow-Wave Priors**.

PGT-Mamba uses twelve spindle-band and slow-wave descriptors to condition the Mamba step size within and across 30-second EEG epochs. A window contains ten consecutive retained epochs from one recording. The classifier predicts the stage of the last epoch in the window. The implementation of the descriptors, the step-size calculation and the two scan directions is in [`pgtmamba/model.py`](pgtmamba/model.py) (`EventPrior`, `DeltaGenerator`, `GuidedMamba` and `BiMambaBlock`).

## Reference results

The table gives the paper's full-model results at seed 42. Each dataset has its own model weights. Metrics pool held-out predictions across all folds.

| Dataset | Lead | Subject-disjoint folds | Scored epochs | ACC (%) | Macro-F1 (%) | Cohen's κ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sleep-EDF-20 | Fpz-Cz | 20 | 43,869 | 85.72 | 79.93 | 0.805 |
| Sleep-EDF-78 | Fpz-Cz | 10 | 197,975 | 82.3 | 75.5 | 0.753 |
| ISRUC-Sleep-III | C3-A2, expert 1 | 10 | 8,799 | 76.70 | 75.37 | 0.701 |

## Install

The original experiments used Linux, Python 3.11, PyTorch 2.5.0, CUDA 12.4 and an NVIDIA A100. Training and inference use the CUDA selective scan. Building its extensions from source requires a compatible CUDA toolkit and C++ compiler. Run the commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install packaging ninja setuptools wheel
python -m pip install --no-build-isolation causal-conv1d==1.6.1 mamba-ssm==2.3.1
python -m unittest discover -s tests -v
```

On CPU the tests cover the data partitions, sequence targets, training objectives, parameter freezing and metrics. On CUDA the suite also runs a forward and backward pass on a ten-epoch window.

## Prepare one dataset

For EDF-20 and EDF-78, download the paired PSG and Hypnogram EDF files from the `sleep-cassette` directory. The included split manifest selects the recordings for each dataset. The 39 EDF-20 recordings also belong to EDF-78. [Sleep-EDF Expanded on PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/)

For ISRUC, extract subgroup III with one directory per subject, for example `1/1.rec` and `1/1_1.txt`. The `_1.txt` file contains the first expert's labels. [ISRUC-Sleep dataset portal](https://sleeptight.isr.uc.pt/?page_id=48)

```bash
python prepare_data.py --dataset edf20 --raw /path/to/sleep-cassette --output data/edf20
python prepare_data.py --dataset edf78 --raw /path/to/sleep-cassette --output data/edf78
python prepare_data.py --dataset isruc3 --raw /path/to/subgroup-III --output data/isruc3
```

Prepared recordings can also be used directly. Each NPZ contains `x` of shape `[epochs, 3000]` in physical microvolts at 100 Hz and integer `y` of shape `[epochs]` (`W=0`, `N1=1`, `N2=2`, `N3=3`, `REM=4`). Filenames and lengths must match [`splits/`](splits/). EDF preprocessing keeps up to 30 minutes of wake on each sleep-period edge and removes movement/unknown epochs. ISRUC uses the original waking epochs and resamples EEG from 200 Hz. The first nine retained epochs of each recording supply context and have no prediction.

## Train and evaluate

The smallest complete experiment is one fold. These commands run all three training stages for EDF-20 fold 1, then evaluate its validation-selected classifier on the held-out subject.

```bash
dataset=edf20
folds=1
python train.py --config configs/${dataset}.json --data data/${dataset} \
    --output runs/${dataset} --folds ${folds}
python evaluate.py --config configs/${dataset}.json --data data/${dataset} \
    --checkpoints runs/${dataset} --folds ${folds} --report runs/${dataset}/test_${folds}.json
```

To reproduce a paper result from scratch, set `folds=all` before running both commands. Use `edf78` or `isruc3` as the dataset ID for the other cohorts. If EDF-20 fold 1 has already completed, train `--folds 2-20` in the same output directory, then set `folds=all` and run the evaluation command. The JSON report gives the pooled confusion matrix (true stages in rows), accuracy, per-class F1, macro-F1 and κ.

| Stage | Objective and updated modules | Checkpoint criterion |
| --- | --- | --- |
| `pretrain` | Supervised contrastive loss on two augmented views. The encoder uses two sequence Mamba blocks. | Lowest validation loss |
| `finetune` | Add sequence attention and partially unfreeze the encoder. Use the focal objective with an N2-to-wake penalty. | Lowest validation loss |
| `refine` | Reset Adam and train the same modules with cross-entropy. | Highest validation accuracy, including the initial weights as a candidate |

[`configs/protocol.json`](configs/protocol.json) defines the architecture, stage schedules, seed and batch size. Each dataset config points to that protocol and its fixed subject partitions. The batch size of 64 determines the contrastive batch used for the paper. Stage checkpoints are stored under `runs/<dataset>/fold01/` as `pretrain.pt`, `finetune.pt` and `refine.pt`. Use `--stage finetune` or `--stage refine` to start from a completed preceding stage. To evaluate an existing final checkpoint, supply its directory to `--checkpoints`; `--pattern 'ckpt_fold-{fold:02d}.pth'` accepts the original archive filenames.

## Release verification

The three resolved configurations and the 40 subject partitions matched the seed-42 experiment snapshot. The EDF-20 fold-1 final checkpoint loaded with all 394 state entries accounted for. On a synthetic ten-epoch window, the extracted model and the snapshot gave identical projection vectors and classifier logits using the same CPU reference scan. The accuracy values above come from the archived full-fold experiments.

## License

Project additions use the [MIT license](LICENSE). The data providers distribute the EEG recordings separately. This source release contains code and fold definitions. Adapted components and their upstream licenses are listed in [Third-party notices](THIRD_PARTY_NOTICES.md).
