#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从训练日志与预测结果生成曲线、混淆矩阵、每类准确率与误分类图。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from torchvision import datasets, transforms

from train import CIFAR_MEAN, CIFAR_STD, CLASS_NAMES, CLASS_NAMES_CN, DATA_DIR, FIG_DIR, OUT_DIR

# macOS / Linux 中文字体
plt.rcParams["font.sans-serif"] = [
    "Songti SC",
    "PingFang SC",
    "STSong",
    "Heiti SC",
    "Noto Sans CJK SC",
    "Noto Serif CJK SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["savefig.pad_inches"] = 0.08


def _style_ax(ax) -> None:
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_curves(history: dict, title: str, out_path: Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    axes[0].plot(epochs, history["train_loss"], label="训练", color="#2B6CB0", linewidth=1.8)
    axes[0].plot(epochs, history["val_loss"], label="验证", color="#C05621", linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("损失曲线")
    axes[0].legend(frameon=False)
    _style_ax(axes[0])
    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], label="训练", color="#2B6CB0", linewidth=1.8)
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]], label="验证", color="#C05621", linewidth=1.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("准确率 (%)")
    axes[1].set_title("准确率曲线")
    axes[1].legend(frameon=False)
    _style_ax(axes[1])
    fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_curve_compare(results: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    colors = ["#2B6CB0", "#C05621", "#2F855A"]
    for i, res in enumerate(results):
        hist = res["history"]
        epochs = np.arange(1, len(hist["val_acc"]) + 1)
        c = colors[i % len(colors)]
        axes[0].plot(epochs, hist["val_loss"], label=res["label"], color=c, linewidth=1.8)
        axes[1].plot(epochs, [a * 100 for a in hist["val_acc"]], label=res["label"], color=c, linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("验证损失")
    axes[0].set_title("验证损失对比")
    axes[0].legend(frameon=False)
    _style_ax(axes[0])
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("验证准确率 (%)")
    axes[1].set_title("验证准确率对比")
    axes[1].legend(frameon=False)
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(10), CLASS_NAMES_CN, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(10), CLASS_NAMES_CN, fontsize=8)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    thresh = cm.max() / 2
    for i in range(10):
        for j in range(10):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if cm[i, j] > thresh else "#1A202C",
            )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_per_class(acc_dict: dict[str, list[float]], out_path: Path) -> None:
    labels = list(acc_dict.keys())
    x = np.arange(10)
    n = len(labels)
    width = 0.8 / n
    colors = ["#2B6CB0", "#C05621", "#2F855A"]
    fig, ax = plt.subplots(figsize=(9.6, 3.5))
    for i, name in enumerate(labels):
        acc = [a * 100 for a in acc_dict[name]]
        ax.bar(x + (i - (n - 1) / 2) * width, acc, width, label=name, color=colors[i % len(colors)])
    ax.set_xticks(x, CLASS_NAMES_CN)
    ax.set_ylabel("准确率 (%)")
    ax.set_ylim(0, 100)
    ax.set_title("各类别测试准确率")
    ax.legend(frameon=False)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _denormalize(img: np.ndarray) -> np.ndarray:
    mean = np.array(CIFAR_MEAN).reshape(3, 1, 1)
    std = np.array(CIFAR_STD).reshape(3, 1, 1)
    x = img * std + mean
    return np.clip(x.transpose(1, 2, 0), 0, 1)


def plot_misclassified(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path, n: int = 16, seed: int = 42) -> None:
    raw = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False, transform=transforms.ToTensor())
    wrong = np.where(y_true != y_pred)[0]
    rng = np.random.RandomState(seed)
    pick = rng.choice(wrong, size=min(n, len(wrong)), replace=False)
    cols = 8
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.35, rows * 1.7))
    axes = np.atleast_2d(axes)
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k >= len(pick):
            continue
        idx = int(pick[k])
        img, _ = raw[idx]
        ax.imshow(img.permute(1, 2, 0).numpy())
        t = CLASS_NAMES_CN[int(y_true[idx])]
        p = CLASS_NAMES_CN[int(y_pred[idx])]
        ax.set_title(f"真:{t}\n预:{p}", fontsize=7.5, color="#C53030")
    fig.suptitle("官方测试集误分类样本示例", fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def load_result(name: str) -> dict:
    path = OUT_DIR / f"{name}_result.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_preds(name: str) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(OUT_DIR / f"{name}_test_preds.npz")
    return data["y_true"], data["y_pred"]


def generate_all_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = []
    for cand in ("custom_aug", "custom_noaug", "resnet18"):
        if (OUT_DIR / f"{cand}_result.json").exists():
            names.append(cand)

    label_map = {
        "custom_aug": "自建 CNN（含增强）",
        "custom_noaug": "自建 CNN（无增强）",
        "resnet18": "ResNet18 微调",
    }
    results_for_cmp = []
    acc_dict = {}
    for name in names:
        res = load_result(name)
        label = label_map.get(name, name)
        plot_curves(res["history"], f"{label} 训练过程", FIG_DIR / f"curves_{name}.png")
        y_true, y_pred = load_preds(name)
        plot_confusion(y_true, y_pred, f"{label} 测试集混淆矩阵", FIG_DIR / f"confusion_{name}.png")
        results_for_cmp.append({"label": label, "history": res["history"]})
        acc_dict[label] = res["per_class_acc"]

    if results_for_cmp:
        plot_curve_compare(results_for_cmp, FIG_DIR / "curves_compare.png")
    if acc_dict:
        plot_per_class(acc_dict, FIG_DIR / "per_class_acc.png")

    # 误分类图用主模型（优先 ResNet）
    main = "resnet18" if "resnet18" in names else names[-1]
    y_true, y_pred = load_preds(main)
    plot_misclassified(y_true, y_pred, FIG_DIR / "misclassified.png")
    print(f"figures written to {FIG_DIR}")


if __name__ == "__main__":
    generate_all_figures()
