"""Train image classifiers and return their ordered four-class probability vectors."""
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

from data_io import CLASSES, atomic_output, read_split, save_json, validation_metrics


CONFIG = Path(__file__).resolve().parent / "config" / "cnns.json"
WEIGHTS = {
    "densenet121": models.DenseNet121_Weights.IMAGENET1K_V1,
    "densenet201": models.DenseNet201_Weights.IMAGENET1K_V1,
    "convnext_tiny": models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
    "efficientnet_b3": models.EfficientNet_B3_Weights.IMAGENET1K_V1,
    "efficientnet_v2_s": models.EfficientNet_V2_S_Weights.IMAGENET1K_V1,
}


def recipes():
    cfg = json.loads(CONFIG.read_text())
    return {key: {**cfg["defaults"], **values} for key, values in cfg["models"].items()}


def _seed(seed, threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


class Radiographs(Dataset):
    def __init__(self, folder, names, labels, size):
        self.folder = Path(folder)
        self.names = list(names)
        self.labels = labels
        self.transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=InterpolationMode.BILINEAR, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        with Image.open(self.folder / self.names[i]) as image:
            tensor = self.transform(image.convert("RGB"))
        label = int(self.labels[i]) if self.labels is not None else -1
        return tensor, label


def _loader(data, cfg, training=False, epoch=0):
    generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
    sampler = None
    if training and epoch >= cfg["balance_start_epoch"]:
        counts = np.bincount(data.labels, minlength=len(CLASSES))
        weights = np.power(counts.astype(float), -1.0)[data.labels]
        sampler = WeightedRandomSampler(torch.as_tensor(weights), len(data), replacement=True, generator=generator)
    return DataLoader(data, batch_size=cfg["batch_size"], shuffle=training and sampler is None,
                      sampler=sampler, num_workers=cfg["workers"], generator=generator,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=_seed_worker)


def _model(cfg, initialize):
    name = cfg["model"]
    weights = WEIGHTS[name] if initialize and cfg["pretrained"] else None
    net = getattr(models, name)(weights=weights)
    if name.startswith("densenet"):
        net.classifier = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(net.classifier.in_features, len(CLASSES)))
    else:
        features = net.classifier[-1].in_features
        if name.startswith("efficientnet"):
            net.classifier[0] = nn.Identity()
        net.classifier[-1] = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(features, len(CLASSES)))
    return net


def _training_stage(net, epoch, cfg):
    warmup = epoch <= cfg["warmup_epochs"]
    net.requires_grad_(not warmup)
    net.classifier.requires_grad_(True)
    net.train()
    if warmup or cfg["freeze_batchnorm"]:
        for layer in net.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.eval()


def _metrics(labels, probabilities):
    scores = validation_metrics(labels, probabilities)
    return {key: scores[key] for key in ("accuracy", "macro_f1", "class_f1", "confusion_matrix")}


@torch.inference_mode()
def _evaluate(net, batches, device, hflip=False):
    net.eval()
    probabilities = []
    loss = 0.0
    for images, labels in batches:
        images = images.to(device)
        prob = net(images).softmax(dim=1)
        if hflip:
            prob = (prob + net(images.flip(-1)).softmax(dim=1)) / 2
        if batches.dataset.labels is not None:
            loss += float(F.nll_loss(prob.clamp_min(1e-8).log(), labels.to(device), reduction="sum"))
        probabilities.append(prob.cpu().numpy())
    return np.concatenate(probabilities), loss / len(batches.dataset)


def _train_epoch(net, batches, device, cfg, optimizer, scaler):
    probabilities, labels_seen = [], []
    total_loss = 0.0
    accumulation = cfg["accumulation_steps"]
    optimizer.zero_grad(set_to_none=True)
    for step, (images, labels) in enumerate(batches):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            logits = net(images)
            logp = F.log_softmax(logits, dim=1).gather(1, labels[:, None]).squeeze(1)
            loss = (-(1 - logp.exp()).pow(cfg["focal_gamma"]) * logp).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite focal loss")
        # The last window can contain fewer images than a full optimizer step.
        start = (step // accumulation) * accumulation
        end = min(start + accumulation, len(batches))
        count = min(end * batches.batch_size, len(batches.dataset)) - start * batches.batch_size
        scaler.scale(loss * (len(labels) / count)).backward()
        if step + 1 == end:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(net.parameters(), cfg["gradient_clip"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        probabilities.append(logits.detach().float().softmax(dim=1).cpu().numpy())
        labels_seen.append(labels.cpu().numpy())
        total_loss += float(loss.detach()) * len(labels)
    return {**_metrics(np.concatenate(labels_seen), np.concatenate(probabilities)),
            "loss": total_loss / len(batches.dataset)}


def _checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _train_member(cfg, train_data, val_data, dest, device):
    _seed(cfg["seed"], cfg["threads"])
    last = dest / "last.pt"
    state = _checkpoint(last) if last.exists() else None
    if state is not None and state["config"] != cfg:
        raise ValueError(f"Configuration changed in {dest}")
    if state is not None and state["finished"]:
        save_json(dest / "history.json", state["history"])
        return

    net = _model(cfg, initialize=state is None).to(device)
    head_ids = {id(p) for p in net.classifier.parameters()}
    optimizer = torch.optim.AdamW([
        {"params": [p for p in net.parameters() if id(p) not in head_ids], "lr": cfg["lr"]},
        {"params": list(net.classifier.parameters()), "lr": cfg["head_lr"]},
    ], weight_decay=cfg["weight_decay"], foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and device.type == "cuda")
    history = []
    best_key = (-1.0, float("-inf"))
    best_epoch = 0
    if state is not None:
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        best_key, best_epoch = tuple(state["best_key"]), state["best_epoch"]
        del state

    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        _seed(cfg["seed"] + epoch, cfg["threads"])
        _training_stage(net, epoch, cfg)
        rates = [group["lr"] for group in optimizer.param_groups]
        train = _train_epoch(net, _loader(train_data, cfg, training=True, epoch=epoch), device, cfg, optimizer, scaler)
        prob, val_loss = _evaluate(net, _loader(val_data, cfg), device)
        val = {**_metrics(val_data.labels, prob), "loss": val_loss}
        key = (val["macro_f1"], -val["loss"])
        if key > best_key:
            best_key, best_epoch = key, epoch
            selected = dict(epoch=epoch, model=net.state_dict(), config=cfg, validation=val)
            with atomic_output(dest / "best.pt", "wb") as stream:
                torch.save(selected, stream)
        history.append(dict(epoch=epoch, train=train, validation=val, backbone_lr=rates[0], head_lr=rates[1]))
        scheduler.step()
        finished = epoch == cfg["epochs"] or (epoch >= cfg["min_epochs"] and epoch - best_epoch >= cfg["patience"])
        state = dict(history=history, config=cfg, best_key=list(best_key), best_epoch=best_epoch, finished=finished)
        if not finished:
            state.update(model=net.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         scaler=scaler.state_dict())
        with atomic_output(last, "wb") as stream:
            torch.save(state, stream)
        save_json(dest / "history.json", history)
        print(f"{dest.name}  {epoch:02d}/{cfg['epochs']:02d}  validation macro-F1 {val['macro_f1']:.5f}", flush=True)
        if finished:
            break


def _probabilities(cfg, directory, dataset, device):
    saved = _checkpoint(directory / "best.pt")
    if cfg != saved["config"]:
        raise ValueError(f"Model settings differ from {directory / 'best.pt'}")
    _seed(cfg["seed"], cfg["threads"])
    net = _model(cfg, initialize=False).to(device)
    net.load_state_dict(saved["model"])
    result = {"none": _evaluate(net, _loader(dataset, cfg), device)[0]}
    if cfg["hflip"]:
        result["hflip"] = _evaluate(net, _loader(dataset, cfg), device, hflip=True)[0]
    return result


def fit(data_dir, output_dir, device):
    """Train the ensemble and return validation probabilities in CSV order."""
    data_dir, output_dir, device = Path(data_dir), Path(output_dir), torch.device(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_names, train_labels = read_split(data_dir, "train")
    val_names, val_labels = read_split(data_dir, "val")
    if set(train_names) & set(val_names):
        raise ValueError("Training and validation filenames overlap")
    if np.any(np.bincount(train_labels, minlength=4) == 0):
        raise ValueError("All four training classes are required")
    result = {}
    for key, cfg in recipes().items():
        dest = output_dir / key
        dest.mkdir(exist_ok=True)
        binding = dest / "config.json"
        if binding.exists() and json.loads(binding.read_text()) != cfg:
            raise ValueError(f"Model settings changed in {dest}")
        save_json(binding, cfg)
        train_data = Radiographs(data_dir / "train_images", train_names, train_labels, cfg["image_size"])
        val_data = Radiographs(data_dir / "val_images", val_names, val_labels, cfg["image_size"])
        _train_member(cfg, train_data, val_data, dest, device)
        saved = dest / "validation.npz"
        if saved.is_file():
            with np.load(saved, allow_pickle=False) as arrays:
                if arrays["names"].tolist() != val_names or not np.array_equal(arrays["labels"], val_labels):
                    raise ValueError(f"Validation split differs from {saved}")
                views = ("none", "hflip") if cfg["hflip"] else ("none",)
                outputs = {view: arrays[view] for view in views}
        else:
            outputs = _probabilities(cfg, dest, val_data, device)
            with atomic_output(saved, "wb") as stream:
                np.savez_compressed(stream, names=np.asarray(val_names), labels=val_labels, **outputs)
        result.update({f"{key}/{view}": array for view, array in outputs.items()})
    return result


def predict(image_dir, names, output_dir, device):
    """Return one probability array per trained model and inference view."""
    result = {}
    for key, cfg in recipes().items():
        dest = Path(output_dir) / key
        data = Radiographs(image_dir, names, None, cfg["image_size"])
        outputs = _probabilities(cfg, dest, data, torch.device(device))
        result.update({f"{key}/{view}": array for view, array in outputs.items()})
    return result
