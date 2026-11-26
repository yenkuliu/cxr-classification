"""Frozen RAD-DINO features and class-conditional radiograph retrieval."""

import hashlib
import os
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F


ENCODER = "microsoft/rad-dino"
REVISION = "110cbc18d5133582e320b43d53bf5c44e410c936"
ENCODER_FILES = {
    "config.json": "89daf9751d9576d586dedf9543c1083211611fa3a36908db7a799b3ce7c68ede",
    "model.safetensors": "dbfb9f54459c38773505de64a6ab7807bdcb392610fe1e697166342e43fb91ae",
}
IMAGE_SIZE = 280
PATCH_SIZE = 14
PCA_DIM = 64
PCA_SEED = 315554


@contextmanager
def retrieval_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        yield
    finally:
        torch.set_num_threads(previous)


def load_encoder(weights=None, device="cpu"):
    from transformers import Dinov2Model

    if weights is None:
        from huggingface_hub import snapshot_download

        weights = snapshot_download(ENCODER, revision=REVISION, allow_patterns=list(ENCODER_FILES))
    for name, expected in ENCODER_FILES.items():
        digest = hashlib.sha256()
        with (Path(weights) / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected RAD-DINO asset: {name}")
    model, info = Dinov2Model.from_pretrained(
        weights, local_files_only=True, attn_implementation="eager", output_loading_info=True
    )
    if any(info.values()):
        raise RuntimeError(f"Incomplete RAD-DINO checkpoint: {info}")
    model.eval().requires_grad_(False)
    # Interpolate the original positional grid once on CPU before moving the encoder.
    grid_size = IMAGE_SIZE // PATCH_SIZE
    grid = torch.zeros(1, 1 + grid_size**2, model.config.hidden_size)
    positions = model.embeddings.interpolate_pos_encoding(grid, IMAGE_SIZE, IMAGE_SIZE)
    model.embeddings.position_embeddings = torch.nn.Parameter(positions, requires_grad=False)
    return model.to(device)


def read_radiograph(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        digest = hashlib.sha256(str(rgb.size).encode())
        digest.update(rgb.tobytes())
        framed = ImageOps.pad(image.convert("L"), (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC, color=0)
        pixels = np.asarray(framed, dtype=np.float32) / 255.0
    values = torch.from_numpy((pixels - 0.5307) / 0.2583)
    return values.unsqueeze(0).expand(3, -1, -1), digest.hexdigest()


@torch.inference_mode()
def extract_features(model, folder, names, device):
    """Return three CLS tokens per image and hashes of its original decoded pixels."""
    features, hashes = [], []
    for start in range(0, len(names), 8):
        batch = [read_radiograph(Path(folder) / name) for name in names[start:start + 8]]
        images = torch.stack([image for image, _ in batch]).to(device)
        output = model(images, output_hidden_states=True)
        tokens = [model.layernorm(output.hidden_states[depth])[:, 0] for depth in (6, 9)]
        tokens.append(output.last_hidden_state[:, 0])
        # Frozen activations are stored at half precision; projection and scoring use float32.
        features.append(torch.cat(tokens, dim=1).half().cpu().numpy())
        hashes.extend(digest for _, digest in batch)
    if not features:
        raise ValueError("No radiographs supplied")
    return np.concatenate(features), np.array(hashes)


def fit_projection(features):
    x = torch.as_tensor(features, dtype=torch.float32)
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(0.025)
    z = ((x - mean) / scale).clamp(-6, 6)
    if len(z) < PCA_DIM:
        raise ValueError(f"At least {PCA_DIM} training radiographs are needed to fit the projection")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(PCA_SEED)
        _, singular, basis = torch.pca_lowrank(z, q=PCA_DIM, center=False, niter=3)
    basis = basis / (singular / (len(z) - 1)**0.5).clamp_min(0.08).sqrt()
    return {"mean": mean.numpy(), "scale": scale.numpy(), "basis": basis.numpy()}


def project(features, state):
    x = torch.as_tensor(features, dtype=torch.float32)
    z = ((x - torch.from_numpy(state["mean"])) / torch.from_numpy(state["scale"])).clamp(-6, 6)
    return F.normalize(z @ torch.from_numpy(state["basis"]), dim=1)


def neighbor_scores(query, query_hashes, state):
    """Highest cosine similarities by class, excluding exact decoded-pixel matches."""
    gallery = torch.from_numpy(state["vectors"])
    labels = state["labels"]
    width = min(24, int(np.bincount(labels, minlength=4).min()))
    if not width:
        raise ValueError("The training gallery must include each of the four classes")
    chunks = []
    for start in range(0, len(query), 256):
        similarities = query[start:start + 256] @ gallery.T
        duplicates = query_hashes[start:start + 256, None] == state["pixel_hashes"][None, :]
        similarities.masked_fill_(torch.from_numpy(duplicates), -torch.inf)
        top = [similarities[:, labels == c].topk(width, dim=1).values for c in range(4)]
        chunks.append(torch.stack(top, dim=1).numpy())
    return np.concatenate(chunks)


def softmax(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def density_scores(similarities, prior, rule):
    k, temperature, prior_weight = rule
    k = int(k)
    if k > similarities.shape[2] or not np.isfinite(similarities[:, :, k - 1]).all():
        raise ValueError(f"The gallery needs {k} distinct eligible neighbors per class")
    logits = np.logaddexp.reduce(similarities[:, :, :k] / temperature, axis=2) - np.log(k)
    logits += prior_weight * np.log(prior)
    return softmax(logits).astype(np.float32), softmax(logits[:, 1:3])[:, 0].astype(np.float32)


def metric_key(y, pred, loss, n_classes):
    cm = np.bincount(n_classes * y + pred, minlength=n_classes**2).reshape(n_classes, n_classes)
    f1 = 2 * cm.diagonal() / (cm.sum(1) + cm.sum(0)).clip(1)
    return float(f1.mean()), -float(loss)


def calibrate(similarities, prior, labels):
    """Select each reader by validation macro-F1, breaking ties by log loss."""
    labels = np.asarray(labels, dtype=int)
    sub = np.isin(labels, [1, 2])
    y_sub = labels[sub] - 1
    if len(np.unique(y_sub)) != 2:
        raise ValueError("Validation requires both pneumonia subtypes")
    eligible = [k for k in range(1, similarities.shape[2] + 1) if np.isfinite(similarities[:, :, k-1]).all()]
    multi = []
    for rule in product((1, 3, 8, 16), (0.035, 0.08, 0.18), (0.0, 0.35, 0.7)):
        if rule[0] in eligible:
            p, _ = density_scores(similarities, prior, rule)
            loss = -np.log(p[np.arange(len(labels)), labels].clip(1e-10)).mean()
            multi.append((metric_key(labels, p.argmax(1), loss, 4), rule))
    binary = []
    for rule in product((1, 2, 4, 8, 16, 24), (0.015, 0.035, 0.08, 0.18),
                        (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)):
        if rule[0] in eligible:
            _, b = density_scores(similarities, prior, rule)
            b = np.asarray(b[sub], dtype=np.float64).clip(1e-9, 1-1e-9)
            loss = -np.where(y_sub == 0, np.log(b), np.log1p(-b)).mean()
            binary.append((metric_key(y_sub, (b < 0.5).astype(int), loss, 2), rule))
    if not multi or not binary:
        raise ValueError("Insufficient distinct gallery images for validation calibration")
    return {"class_rule": np.array(max(multi)[1]),
            "subtype_rule": np.array(max(binary, key=lambda item: item[0])[1])}


def reader_outputs(similarities, state):
    p, b = density_scores(similarities, state["prior"], state["class_rule"])
    _, specialist = density_scores(similarities, state["prior"], state["subtype_rule"])
    return p, b, specialist


def fit_gallery(train_features, train_labels, train_hashes, val_features, val_labels, val_hashes):
    state = fit_projection(train_features)
    labels = np.asarray(train_labels, dtype=np.int64)
    state.update(vectors=project(train_features, state).numpy(), labels=labels,
                 pixel_hashes=np.asarray(train_hashes), prior=np.bincount(labels, minlength=4) / len(labels))
    similarities = neighbor_scores(project(val_features, state), np.asarray(val_hashes), state)
    state.update(calibrate(similarities, state["prior"], val_labels))
    return state, reader_outputs(similarities, state)


def save_gallery(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            np.savez_compressed(tmp, **state)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


@retrieval_threads()
def fit_retrieval(train_dir, train_names, train_labels, val_dir, val_names, val_labels,
                  work_dir, weights=None, device="cpu"):
    """Fit the image gallery and return the two readers' validation predictions."""
    model = load_encoder(weights, device)
    train_x, train_hashes = extract_features(model, train_dir, train_names, device)
    val_x, val_hashes = extract_features(model, val_dir, val_names, device)
    state, predictions = fit_gallery(train_x, train_labels, train_hashes, val_x, val_labels, val_hashes)
    save_gallery(Path(work_dir) / "gallery.npz", state)
    return predictions


@retrieval_threads()
def predict_retrieval(images_dir, names, work_dir, weights=None, device="cpu"):
    """Predict in input order using the fitted gallery and validation-calibrated rules."""
    with np.load(Path(work_dir) / "gallery.npz", allow_pickle=False) as data:
        state = dict(data)
    model = load_encoder(weights, device)
    features, hashes = extract_features(model, images_dir, names, device)
    similarities = neighbor_scores(project(features, state), hashes, state)
    return reader_outputs(similarities, state)
