"""Read labeled radiographs and preserve the requested order for inference."""
import csv
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


CLASSES = ("normal", "bacteria", "virus", "COVID-19")


def _read_rows(table, image_dir, labeled):
    names, labels, seen = [], [], set()
    with Path(table).open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        required = {"new_filename", *CLASSES} if labeled else {"new_filename"}
        fields = rows.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"Duplicate column names in {table}")
        missing = required.difference(fields)
        if missing:
            raise ValueError(f"Missing CSV columns in {table}: {sorted(missing)}")
        for line, row in enumerate(rows, 2):
            name = row["new_filename"]
            if not name or Path(name).name != name or "\\" in name or name in seen:
                raise ValueError(f"{table}, row {line}: invalid or repeated image name {name!r}")
            if not (image_dir / name).is_file():
                raise FileNotFoundError(image_dir / name)
            seen.add(name)
            names.append(name)
            if labeled:
                flags = [row[cls] for cls in CLASSES]
                if flags.count("1") != 1 or any(flag not in ("0", "1") for flag in flags):
                    raise ValueError(f"{table}, row {line}: expected exactly one positive class")
                labels.append(flags.index("1"))
    if not names:
        raise ValueError(f"Empty image list: {table}")
    return names, np.asarray(labels, dtype=np.int64)


def read_split(data_dir, split):
    if split not in ("train", "val"):
        raise ValueError(f"Unknown labeled split: {split}")
    data_dir = Path(data_dir)
    return _read_rows(data_dir / f"{split}_data.csv", data_dir / f"{split}_images", True)


def read_order(table, image_dir):
    names, _ = _read_rows(table, Path(image_dir), False)
    return names


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def atomic_output(path, mode, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode=mode, delete=False, **kwargs) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.flush()
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def save_json(path, obj):
    with atomic_output(path, "w", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def save_csv(path, names, probabilities):
    p = np.asarray(probabilities)
    if p.shape != (len(names), len(CLASSES)) or not np.isfinite(p).all():
        raise ValueError("Expected one finite four-class prediction per image")
    with atomic_output(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("new_filename", *CLASSES))
        for name, label in zip(names, p.argmax(1)):
            writer.writerow([name, *(int(i == label) for i in range(len(CLASSES)))])


def validation_metrics(labels, probabilities):
    labels = np.asarray(labels)
    counts = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    np.add.at(counts, (labels, np.asarray(probabilities).argmax(axis=1)), 1)
    denominator = counts.sum(axis=0) + counts.sum(axis=1)
    f1 = np.divide(2 * counts.diagonal(), denominator, out=np.zeros(len(CLASSES)), where=denominator > 0)
    return {"split": "validation", "n": len(labels), "class_order": list(CLASSES),
            "accuracy": float(np.trace(counts) / len(labels)), "macro_f1": float(f1.mean()),
            "class_f1": dict(zip(CLASSES, f1.tolist())), "confusion_matrix": counts.tolist()}
