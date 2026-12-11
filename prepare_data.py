"""Prepare archived single-channel protocols from the original recordings.

Sleep-EDF retains 30 minutes around non-wake annotations and removes movement
and unknown epochs. EDF20 uses the verified pyEDFlib path adapted from SleePyCo
(MIT); EDF78 preserves its archived MNE conversion. ISRUC uses full raw C3-A2
recordings, scorer 1, and 200-to-100 Hz anti-alias resampling. Values remain µV.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

LABELS = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
          "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4,
          "Sleep stage ?": 6, "Movement time": 5}
MICROVOLTS = ("uV", "µV", "μV")


def convert_edf_recording(psg_path, annotation_path):
    """Return the historical filtered-record sequence in physical microvolts."""
    import pyedflib
    with pyedflib.EdfReader(str(psg_path)) as psg, pyedflib.EdfReader(str(annotation_path)) as ann:
        if psg.getStartdatetime() != ann.getStartdatetime():
            raise ValueError("Signal and annotation start times differ.")
        channel = psg.getSignalLabels().index("EEG Fpz-Cz")
        if psg.getSampleFrequency(channel) != 100.0:
            raise ValueError("The archived Sleep-EDF protocol requires the original 100 Hz signal.")
        if psg.getPhysicalDimension(channel).strip() not in MICROVOLTS:
            raise ValueError("Expected EDF physical values in microvolts.")
        duration = psg.datarecord_duration
        if duration not in (30, 60):
            raise ValueError(f"Unexpected EDF data-record duration: {duration}")
        signal = psg.readSignal(channel).reshape(-1, 3000)
        if len(signal) != psg.datarecords_in_file * int(duration / 30):
            raise ValueError("Signal length does not match EDF metadata.")
        labels, total = [], 0
        onsets, durations, stages = ann.readAnnotations()
        for onset, interval, stage in zip(onsets, durations, stages):
            if onset != total or interval % 30 != 0:
                raise ValueError("Annotations must be contiguous and aligned to 30-second epochs.")
            labels.append(np.full(int(interval / 30), LABELS[str(stage)], dtype=np.int32))
            total += interval
        labels = np.concatenate(labels)[:len(signal)]
        if len(labels) != len(signal):
            raise ValueError("Annotations shorter than signal.")
        x, y = signal.astype(np.float32), labels.astype(np.int32)
        non_wake = np.where(y != 0)[0]
        if not len(non_wake):
            raise ValueError("No non-wake annotation.")
        start, end = max(0, non_wake[0] - 60), min(len(y) - 1, non_wake[-1] + 60)
        x, y = x[start:end + 1], y[start:end + 1]
        # Preserve joins across removed epochs; windows never join recordings.
        keep = (y != 5) & (y != 6)
        return x[keep], y[keep]


def convert_isruc_recording(record_path, annotation_path):
    """Resample the full C3-A2 night before constructing 30-second epochs."""
    import pyedflib
    from scipy.signal import resample_poly
    labels = np.array([int(value) for value in Path(annotation_path).read_text(
        encoding="utf-8-sig").split()], dtype=np.int64)
    if not np.isin(labels, [0, 1, 2, 3, 5]).all():
        raise ValueError("ISRUC scorer-1 labels must be 0, 1, 2, 3 or 5.")
    y = np.where(labels == 5, 4, labels)
    with pyedflib.EdfReader(str(record_path)) as edf:
        channels = [name.strip() for name in edf.getSignalLabels()]
        if channels.count("C3-A2") != 1:
            raise ValueError("Expected exactly one C3-A2 channel.")
        channel = channels.index("C3-A2")
        if edf.getSampleFrequency(channel) != 200.0:
            raise ValueError("ISRUC reproduction requires the original 200 Hz recording.")
        if edf.getPhysicalDimension(channel).strip() not in MICROVOLTS:
            raise ValueError("Expected ISRUC physical values in microvolts.")
        signal = edf.readSignal(channel)
        if len(signal) != len(y) * 6000 or edf.getFileDuration() != len(y) * 30:
            raise ValueError("Raw ISRUC recording and scorer-1 annotations do not align.")
    x = resample_poly(signal, 1, 2).reshape(len(y), 3000).astype(np.float32)
    if np.any(x.std(axis=1) == 0):
        raise ValueError("Constant raw ISRUC epoch requires inspection.")
    return x, y


def convert_edf78_recording(psg_path, annotation_path):
    """Preserve the archived MNE readout, volts-to-µV conversion and label timing."""
    import mne
    probe = mne.io.read_raw_edf(str(psg_path), preload=False, verbose=False)
    candidates = ("EEG Fpz-Cz", "Fpz-Cz", "EEG EEG Fpz-Cz")
    channel = next((name for name in candidates if name in probe.ch_names), None)
    probe.close()
    if channel is None:
        raise ValueError("Fpz-Cz channel not found.")
    raw = mne.io.read_raw_edf(str(psg_path), preload=True, verbose=False, include=[channel])
    try:
        if abs(raw.info["sfreq"] - 100.0) > 1e-6:
            raw.resample(100.0, npad="auto")
        signal = raw.get_data()[0].astype(np.float64) * 1e6
    finally:
        raw.close()
    annotations = mne.read_annotations(str(annotation_path))
    epochs = int(len(signal) // 3000)
    y = np.full(epochs, 6, dtype=np.int32)
    for onset, duration, description in zip(annotations.onset, annotations.duration,
                                            annotations.description):
        if description not in LABELS:
            continue
        start = int(round(onset / 30.0))
        end = min(start + int(round(duration / 30.0)), epochs)
        if start < epochs and end > start:
            y[start:end] = LABELS[description]
    x = signal[:epochs * 3000].reshape(epochs, 3000).astype(np.float32)
    non_wake = np.where(y != 0)[0]
    if not len(non_wake):
        raise ValueError("No non-wake annotation.")
    start, end = max(0, int(non_wake[0]) - 60), min(len(y) - 1, int(non_wake[-1]) + 60)
    x, y = x[start:end + 1], y[start:end + 1]
    keep = ~np.isin(y, [5, 6])
    return x[keep], y[keep].astype(np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("edf20", "edf78", "isruc3"), required=True)
    parser.add_argument("--raw", required=True,
                        help="Sleep-EDF sleep-cassette directory, or ISRUC root with folders 1..10")
    parser.add_argument("--output", required=True, help="Destination for prepared NPZ recordings")
    args = parser.parse_args()
    protocol_path = Path(__file__).resolve().parent / "splits" / f"{args.dataset}.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    raw, output = Path(args.raw), Path(args.output)
    pairs = []
    # Preflight all paths before writing anything; never overwrite previous data.
    if (output / "preprocessing.json").exists():
        raise FileExistsError(f"Refusing to overwrite {output / 'preprocessing.json'}.")
    for record in protocol["recordings"]:
        name, subject = record["file"], record["subject"]
        if args.dataset == "isruc3":
            signal = raw / str(subject) / f"{subject}.rec"
            annotation = raw / str(subject) / f"{subject}_1.txt"
        else:
            signal = raw / (Path(name).stem + "-PSG.edf")
            annotations = sorted(raw.glob(name[:6] + "*Hypnogram.edf"))
            if len(annotations) != 1:
                raise FileNotFoundError(f"Expected exactly one hypnogram for {name}.")
            annotation = annotations[0]
        if not signal.is_file() or not annotation.is_file():
            raise FileNotFoundError(f"Missing signal or annotation for {name}.")
        if (output / name).exists():
            raise FileExistsError(f"Refusing to overwrite {output / name}.")
        pairs.append((record, signal, annotation))
    output.mkdir(parents=True, exist_ok=True)
    records = []
    converter = {"edf20": convert_edf_recording, "edf78": convert_edf78_recording,
                 "isruc3": convert_isruc_recording}[args.dataset]
    for record, signal, annotation in pairs:
        x, y = converter(signal, annotation)
        if (x.shape != (record["epochs"], 3000) or y.shape != (record["epochs"],)
                or not np.isfinite(x).all() or not np.isin(y, np.arange(5)).all()):
            raise ValueError(f"{record['file']}: signal or labels differ from the archived protocol.")
        metadata = {"fs": np.float64(100), "epoch_duration": 30,
                    "ch_label": "C3-A2" if args.dataset == "isruc3" else "EEG Fpz-Cz"}
        if args.dataset == "isruc3":
            metadata.update(subject_id=np.int64(record["subject"]),
                            epoch_index=np.arange(len(y)), scorer=np.int64(1), units="uV")
        elif args.dataset == "edf78":
            metadata["n_epochs"] = len(y)
        save = np.savez_compressed if args.dataset == "isruc3" else np.savez
        save(output / record["file"], x=x, y=y, **metadata)
        records.append({"recording": record["file"], "subject": record["subject"],
                        "epochs": len(y), "targets": len(y) - 9,
                        "x_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                        "y_sha256": hashlib.sha256(y.tobytes()).hexdigest()})
        print(f"{record['file']}: {len(y)} epochs, {len(y) - 9} K=10 targets", flush=True)
    epochs, targets = sum(r["epochs"] for r in records), sum(r["targets"] for r in records)
    if (epochs, targets) != (protocol["expected_epochs"], protocol["expected_targets"]):
        raise ValueError(f"Global count mismatch: {epochs} epochs, {targets} targets.")
    report = {"dataset": protocol["dataset"], "channel": protocol["channel"],
              "epochs": epochs, "targets": targets, "records": records}
    (output / "preprocessing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
