#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据划分、训练循环、早停与学习率调度。"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models import build_model, count_parameters

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"

SEED = 42
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
CLASS_NAMES_CN = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )


def eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )


def prepare_datasets(val_ratio: float = 0.2, seed: int = SEED):
    """从官方训练集中分层划分训练/验证，官方测试集仅用于最终评估。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_train = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True, transform=None)
    raw_test = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True, transform=None)
    targets = np.array(raw_train.targets)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))
    return raw_train, raw_test, train_idx.tolist(), val_idx.tolist()


class TransformSubset(torch.utils.data.Dataset):
    def __init__(self, base: datasets.CIFAR10, indices: list[int], transform) -> None:
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img, label = self.base[self.indices[i]]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def make_loaders(
    batch_size: int = 128,
    val_ratio: float = 0.2,
    seed: int = SEED,
    use_aug: bool = True,
    num_workers: int = 2,
):
    raw_train, raw_test, train_idx, val_idx = prepare_datasets(val_ratio=val_ratio, seed=seed)
    tf_train = train_transform() if use_aug else eval_transform()
    tf_eval = eval_transform()
    train_ds = TransformSubset(raw_train, train_idx, tf_train)
    val_ds = TransformSubset(raw_train, val_idx, tf_eval)
    test_ds = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False, transform=tf_eval)
    loader_kw: dict[str, Any] = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=False,
    )
    if num_workers > 0:
        loader_kw["persistent_workers"] = True
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kw)
    meta = {
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
        "train_idx": train_idx,
        "val_idx": val_idx,
    }
    return train_loader, val_loader, test_loader, meta


@dataclass
class TrainConfig:
    name: str
    model: str
    use_aug: bool = True
    epochs: int = 18
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 5e-4
    optimizer: str = "adamw"
    momentum: float = 0.9
    scheduler: str = "cosine"
    patience: int = 6
    label_smoothing: float = 0.1
    seed: int = SEED
    num_workers: int = 2
    pretrained: bool = True


def _make_optimizer(model: nn.Module, cfg: TrainConfig):
    if cfg.optimizer.lower() == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
            nesterov=True,
        )
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def _make_scheduler(optimizer, cfg: TrainConfig):
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    if cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(cfg.epochs // 3, 4), gamma=0.2)
    if cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    return None


def train_one_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_pred = []
    all_true = []
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        all_pred.append(pred.cpu().numpy())
        all_true.append(labels.cpu().numpy())
    preds = np.concatenate(all_pred)
    trues = np.concatenate(all_true)
    return total_loss / total, correct / total, preds, trues


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10) -> list[float]:
    accs = []
    for c in range(n_classes):
        mask = y_true == c
        accs.append(float((y_pred[mask] == y_true[mask]).mean()) if mask.any() else 0.0)
    return accs


def fit(cfg: TrainConfig) -> dict[str, Any]:
    set_seed(cfg.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"[{cfg.name}] device={device} model={cfg.model} aug={cfg.use_aug} epochs={cfg.epochs}")

    train_loader, val_loader, test_loader, meta = make_loaders(
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        use_aug=cfg.use_aug,
        num_workers=cfg.num_workers,
    )

    model_kwargs: dict[str, Any] = {}
    if cfg.model in {"resnet18", "resnet"}:
        model_kwargs["pretrained"] = cfg.pretrained
    model = build_model(cfg.model, **model_kwargs).to(device)
    n_params = count_parameters(model)
    print(f"[{cfg.name}] parameters={n_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = _make_optimizer(model, cfg)
    scheduler = _make_scheduler(optimizer, cfg)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "epoch_seconds": [],
    }
    best_val = -1.0
    best_epoch = 0
    stale = 0
    ckpt_path = OUT_DIR / f"{cfg.name}_best.pth"
    t0 = time.time()

    for epoch in range(1, cfg.epochs + 1):
        t_epoch = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, _, _ = evaluate_loader(model, val_loader, criterion, device)
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            if cfg.scheduler == "plateau":
                scheduler.step(va_acc)
            else:
                scheduler.step()
        elapsed = time.time() - t_epoch
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["lr"].append(lr_now)
        history["epoch_seconds"].append(elapsed)
        improved = va_acc > best_val + 1e-4
        if improved:
            best_val = va_acc
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": va_acc,
                    "config": asdict(cfg),
                    "n_params": n_params,
                },
                ckpt_path,
            )
        else:
            stale += 1
        flag = "*" if improved else " "
        print(
            f"[{cfg.name}] epoch {epoch:02d}/{cfg.epochs}{flag}  "
            f"train {tr_acc*100:.2f}% loss {tr_loss:.4f}  "
            f"val {va_acc*100:.2f}% loss {va_loss:.4f}  "
            f"lr {lr_now:.2e}  {elapsed:.1f}s"
        )
        log_path = OUT_DIR / f"{cfg.name}_history.json"
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        if stale >= cfg.patience:
            print(f"[{cfg.name}] early stop at epoch {epoch}, best val={best_val*100:.2f}% @ {best_epoch}")
            break

    train_seconds = time.time() - t0
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    # 最终评估使用无平滑的交叉熵，便于与准确率一起解读
    eval_crit = nn.CrossEntropyLoss()
    te_loss, te_acc, te_pred, te_true = evaluate_loader(model, test_loader, eval_crit, device)
    va_loss, va_acc, va_pred, va_true = evaluate_loader(model, val_loader, eval_crit, device)
    class_acc = per_class_accuracy(te_true, te_pred)
    result = {
        "name": cfg.name,
        "config": asdict(cfg),
        "device": str(device),
        "n_params": n_params,
        "n_train": meta["n_train"],
        "n_val": meta["n_val"],
        "n_test": meta["n_test"],
        "best_epoch": best_epoch,
        "best_val_acc": best_val,
        "final_val_acc": va_acc,
        "final_val_loss": va_loss,
        "test_acc": te_acc,
        "test_loss": te_loss,
        "per_class_acc": class_acc,
        "train_seconds": train_seconds,
        "epochs_ran": len(history["val_acc"]),
        "history": history,
        "ckpt": str(ckpt_path),
    }
    (OUT_DIR / f"{cfg.name}_result.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "history"} | {"history": history}, indent=2),
        encoding="utf-8",
    )
    np.savez_compressed(
        OUT_DIR / f"{cfg.name}_test_preds.npz",
        y_true=te_true,
        y_pred=te_pred,
    )
    print(
        f"[{cfg.name}] DONE  best_val={best_val*100:.2f}% @ epoch {best_epoch}  "
        f"test={te_acc*100:.2f}%  time={train_seconds/60:.1f} min"
    )
    return result
