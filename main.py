"""Train, validate and apply a four-class chest radiograph classifier."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from data_io import (CLASSES, atomic_output, read_order, read_split, save_csv,
                     save_json, sha256, validation_metrics)


ROOT = Path(__file__).resolve().parent


def environment(cnn_device, retrieval_device):
    import torch

    packages = ("torch", "torchvision", "numpy", "Pillow", "transformers",
                "huggingface-hub", "tokenizers", "safetensors")
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in packages},
        "cnn_device": cnn_device, "retrieval_device": retrieval_device,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }


def devices(args):
    import torch

    cuda = torch.cuda.is_available()
    mps = torch.backends.mps.is_available()
    cnn_device = ("cuda" if cuda else "cpu") if args.device == "auto" else args.device
    retrieval_device = args.retrieval_device
    if retrieval_device == "auto":
        retrieval_device = "cuda" if cuda else ("mps" if mps else "cpu")
    if not cuda and "cuda" in (cnn_device, retrieval_device):
        raise RuntimeError("CUDA was requested but is unavailable")
    if retrieval_device == "mps" and not mps:
        raise RuntimeError("Metal was requested but is unavailable")
    return cnn_device, retrieval_device


def splits(data):
    train_names, train_y = read_split(data, "train")
    val_names, val_y = read_split(data, "val")
    if set(train_names).intersection(val_names):
        raise ValueError("An image filename occurs in both labeled splits")
    return train_names, train_y, val_names, val_y


def code_hashes():
    files = ("cnn.py", "data_io.py", "fusion.py", "retrieval.py", "config/cnns.json")
    return {name: sha256(ROOT / name) for name in files}


def split_manifest(data, split, names):
    folder = data / f"{split}_images"
    images = hashlib.sha256()
    for name in names:
        images.update(name.encode("utf-8") + b"\0")
        images.update(bytes.fromhex(sha256(folder / name)))
    return {"count": len(names), "csv_sha256": sha256(data / f"{split}_data.csv"),
            "ordered_images_sha256": images.hexdigest()}


@contextmanager
def model_lock(work, fitting):
    if fitting:
        work.mkdir(parents=True, exist_ok=True)
    path = work / ".model.lock"
    with path.open("a" if fitting else "r") as stream:
        try:
            flag = fcntl.LOCK_EX if fitting else fcntl.LOCK_SH
            fcntl.flock(stream, flag | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is using the model directory: {work}") from exc
        yield


def check(args, cnn_device, retrieval_device):
    import torch
    from torchvision.models import get_model_weights
    from transformers import Dinov2Model

    info = environment(cnn_device, retrieval_device)
    info["encoders"] = [get_model_weights("efficientnet_v2_s").__name__, Dinov2Model.__name__]
    for device in sorted({cnn_device, retrieval_device}):
        x = torch.ones((2, 2), device=device, requires_grad=True)
        (x @ x).sum().backward()
        if x.grad is None or not torch.isfinite(x.grad).all():
            raise RuntimeError(f"Backward check failed on {device}")
    if args.data:
        _, train_y, _, val_y = splits(args.data)
        info["class_counts"] = {split: dict(zip(CLASSES, np.bincount(y, minlength=4).tolist()))
                                for split, y in (("train", train_y), ("val", val_y))}
    print(json.dumps(info, indent=2))
    print("Environment check passed.")


def fit(args, cnn_device, retrieval_device):
    import cnn
    import fusion
    from retrieval import fit_retrieval

    work, data = args.work, args.data
    train_names, train_y, val_names, val_y = splits(data)
    env = environment(cnn_device, retrieval_device)
    binding = {"code": code_hashes(), "environment": env,
               "training": split_manifest(data, "train", train_names),
               "validation": split_manifest(data, "val", val_names)}
    with model_lock(work, fitting=True):
        manifest = work / "fit_manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != binding:
                raise ValueError("Data, code, or environment changed. Use a separate --work directory.")
        elif any(p.name != ".model.lock" for p in work.iterdir()):
            raise ValueError("Choose an empty --work directory for a new fit.")
        else:
            save_json(manifest, binding)
        complete = work / "validation.json"
        if complete.is_file():
            print(complete.read_text().strip())
            return
        print("Training the CNN ensemble", flush=True)
        views = cnn.fit(data, work / "cnn", cnn_device)
        calibration = fusion.fit_calibration(views)
        print("Fitting the radiograph retrieval model", flush=True)
        opinions = fit_retrieval(data / "train_images", train_names, train_y,
                                 data / "val_images", val_names, val_y,
                                 work / "retrieval", args.rad_weights, retrieval_device)
        probabilities = fusion.predict(views, calibration, *opinions)
        metrics = validation_metrics(val_y, probabilities)
        save_json(work / "calibration.json", calibration)
        save_csv(work / "validation_predictions.csv", val_names, probabilities)
        with atomic_output(work / "validation_probabilities.npz", "wb") as stream:
            np.savez_compressed(stream, names=val_names, labels=val_y, probabilities=probabilities)
        save_json(complete, metrics)
        print(json.dumps(metrics, indent=2))


def predict(args, cnn_device, retrieval_device):
    import cnn
    import fusion
    from retrieval import predict_retrieval

    work = args.work
    if not (work / "validation.json").is_file():
        raise ValueError(f"No completed model at {work}. Run fit first.")
    names = read_order(args.order, args.images)
    if args.output.resolve() == args.order.resolve():
        raise ValueError("The output and input CSV paths must differ.")
    with model_lock(work, fitting=False):
        manifest = json.loads((work / "fit_manifest.json").read_text())
        if manifest["code"] != code_hashes():
            raise ValueError("The fitted model uses a different version of the code or configuration.")
        calibration = json.loads((work / "calibration.json").read_text())
        views = cnn.predict(args.images, names, work / "cnn", cnn_device)
        opinions = predict_retrieval(args.images, names, work / "retrieval",
                                     args.rad_weights, retrieval_device)
        save_csv(args.output, names, fusion.predict(views, calibration, *opinions))
    print(f"Wrote {len(names)} predictions to {args.output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("check", help="Check the environment and optionally the labeled dataset")
    training = commands.add_parser("fit", help="Fit the model and report validation macro-F1")
    inference = commands.add_parser("predict", help="Write one prediction per image in CSV order")
    for command in (inspect, training, inference):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                             help="CNN device (default: CUDA when available)")
        command.add_argument("--retrieval-device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
                             help="RAD-DINO device (default: CUDA, then Metal, then CPU)")
    inspect.add_argument("--data", type=Path)
    training.add_argument("--data", required=True, type=Path)
    for command in (training, inference):
        command.add_argument("--work", required=True, type=Path, help="Model artifact directory")
        command.add_argument("--rad-weights", type=Path, help="Local directory with RAD-DINO model files")
    inference.add_argument("--images", required=True, type=Path)
    inference.add_argument("--order", required=True, type=Path, help="CSV with a new_filename column")
    inference.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cnn_device, retrieval_device = devices(args)
    {"check": check, "fit": fit, "predict": predict}[args.command](args, cnn_device, retrieval_device)


if __name__ == "__main__":
    main()
