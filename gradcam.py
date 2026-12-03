#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""简易 Grad-CAM，用于展示模型在正确/错误样本上的关注区域。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

from models import build_model, last_conv_resnet
from train import (
    CIFAR_MEAN,
    CIFAR_STD,
    CLASS_NAMES_CN,
    DATA_DIR,
    FIG_DIR,
    OUT_DIR,
    get_device,
    set_seed,
)

plt.rcParams["font.sans-serif"] = [
    "Songti SC",
    "PingFang SC",
    "STSong",
    "Heiti SC",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.activations = None
        self.gradients = None
        self._fh = target_layer.register_forward_hook(self._on_forward)
        self._bh = target_layer.register_full_backward_hook(self._on_backward)

    def _on_forward(self, module, inp, out) -> None:
        self.activations = out.detach()

    def __call__(self, *args, **kwargs):
        raise RuntimeError("use generate()")

    def _on_backward(self, module, grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def close(self) -> None:
        self._fh.remove()
        self._bh.remove()

    def generate(self, logits: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        score = logits[0, class_idx]
        score.backward(retain_graph=True)
        grads = self.gradients  # [1, C, H, W]
        acts = self.activations
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        vmin, vmax = cam.min(), cam.max()
        if vmax - vmin > 1e-8:
            cam = (cam - vmin) / (vmax - vmin)
        else:
            cam = np.zeros_like(cam)
        return cam


def _denorm(img: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(3, 1, 1)
    x = (img.cpu() * std + mean).clamp(0, 1)
    return x.permute(1, 2, 0).numpy()


def _overlay(img: np.ndarray, cam: np.ndarray) -> np.ndarray:
    cmap = plt.get_cmap("jet")
    heat = cmap(cam)[..., :3]
    return np.clip(0.45 * img + 0.55 * heat, 0, 1)


def load_model(name: str, device: torch.device):
    ckpt = torch.load(OUT_DIR / f"{name}_best.pth", map_location=device, weights_only=False)
    if name.startswith("custom"):
        model = build_model("custom")
        target = model.last_conv_layer()
    else:
        model = build_model("resnet18", pretrained=False)
        target = last_conv_resnet(model)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, target


def generate_gradcam_figure(name: str = "resnet18", n_correct: int = 4, n_wrong: int = 4, seed: int = 42) -> Path:
    set_seed(seed)
    device = get_device()
    model, target_layer = load_model(name, device)
    cam_engine = GradCAM(model, target_layer)

    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    raw = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False, transform=transforms.ToTensor())
    normed = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False, transform=tf)

    preds = np.load(OUT_DIR / f"{name}_test_preds.npz")
    y_true, y_pred = preds["y_true"], preds["y_pred"]
    correct_idx = np.where(y_true == y_pred)[0]
    wrong_idx = np.where(y_true != y_pred)[0]
    rng = np.random.RandomState(seed)
    # 尽量覆盖不同类别
    def pick_diverse(indices, k):
        chosen = []
        used = set()
        shuffled = rng.permutation(indices)
        for i in shuffled:
            c = int(y_true[i])
            if c not in used or len(chosen) >= 10:
                used.add(c)
                chosen.append(int(i))
            if len(chosen) >= k:
                break
        return chosen

    sel = pick_diverse(correct_idx, n_correct) + pick_diverse(wrong_idx, n_wrong)
    n = len(sel)
    fig, axes = plt.subplots(2, n, figsize=(n * 1.45, 3.6))
    for col, idx in enumerate(sel):
        img_n, _ = normed[idx]
        img_raw, _ = raw[idx]
        tensor = img_n.unsqueeze(0).to(device)
        tensor.requires_grad_(True)
        logits = model(tensor)
        pred = int(logits.argmax(dim=1).item())
        cam = cam_engine.generate(logits, pred)
        rgb = img_raw.permute(1, 2, 0).numpy()
        axes[0, col].imshow(rgb)
        axes[0, col].axis("off")
        axes[1, col].imshow(_overlay(rgb, cam))
        axes[1, col].axis("off")
        t = CLASS_NAMES_CN[int(y_true[idx])]
        p = CLASS_NAMES_CN[pred]
        ok = pred == int(y_true[idx])
        color = "#2F855A" if ok else "#C53030"
        tag = "正确" if ok else "误判"
        axes[0, col].set_title(f"{tag}\n真:{t} 预:{p}", fontsize=7, color=color)

    axes[0, 0].set_ylabel("原图", fontsize=8)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=8)
    title = "ResNet18 微调" if name == "resnet18" else "自建 CNN"
    fig.suptitle(f"{title} 的 Grad-CAM 可视化", fontsize=11, y=1.02)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"gradcam_{name}.png"
    fig.savefig(out)
    plt.close(fig)
    cam_engine.close()
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    for name in ("resnet18", "custom_aug"):
        if (OUT_DIR / f"{name}_best.pth").exists():
            generate_gradcam_figure(name)
