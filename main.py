#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验三入口：下载 CIFAR-10、训练、评估并生成图表。

用法：
  python main.py                  # 依次训练全部设定并出图
  python main.py --only custom_aug
  python main.py --only custom_noaug
  python main.py --only resnet18
  python main.py --figures        # 仅根据已有结果生成图表
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from train import OUT_DIR, TrainConfig, fit, get_device, prepare_datasets, set_seed

ROOT = Path(__file__).resolve().parent


def configs() -> dict[str, TrainConfig]:
    return {
        "custom_aug": TrainConfig(
            name="custom_aug",
            model="custom",
            use_aug=True,
            epochs=18,
            batch_size=128,
            lr=1e-3,
            weight_decay=5e-4,
            optimizer="adamw",
            scheduler="cosine",
            patience=6,
            label_smoothing=0.1,
        ),
        "custom_noaug": TrainConfig(
            name="custom_noaug",
            model="custom",
            use_aug=False,
            epochs=12,
            batch_size=128,
            lr=1e-3,
            weight_decay=5e-4,
            optimizer="adamw",
            scheduler="cosine",
            patience=5,
            label_smoothing=0.1,
        ),
        "resnet18": TrainConfig(
            name="resnet18",
            model="resnet18",
            use_aug=True,
            epochs=15,
            batch_size=128,
            lr=0.01,
            weight_decay=5e-4,
            optimizer="sgd",
            momentum=0.9,
            scheduler="cosine",
            patience=5,
            label_smoothing=0.1,
            pretrained=True,
        ),
    }


def write_summary(names: list[str]) -> Path:
    summary = {
        "seed": 42,
        "dataset": "CIFAR-10",
        "split": "official train 50k -> stratified 8:2 train/val, official 10k test held out",
        "normalize_mean": [0.4914, 0.4822, 0.4465],
        "normalize_std": [0.2023, 0.1994, 0.2010],
        "device": str(get_device()),
        "runs": {},
    }
    for name in names:
        path = OUT_DIR / f"{name}_result.json"
        if path.exists():
            summary["runs"][name] = json.loads(path.read_text(encoding="utf-8"))
    out = OUT_DIR / "experiment_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")
    return out


def run_figures() -> None:
    from evaluate import generate_all_figures
    from gradcam import generate_gradcam_figure

    generate_all_figures()
    for name in ("resnet18", "custom_aug"):
        if (OUT_DIR / f"{name}_best.pth").exists() and (OUT_DIR / f"{name}_test_preds.npz").exists():
            try:
                generate_gradcam_figure(name)
            except Exception as exc:
                print(f"[warn] Grad-CAM failed for {name}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ECNU 当代人工智能 实验三：CIFAR-10 图像分类")
    parser.add_argument("--only", choices=["custom_aug", "custom_noaug", "resnet18"], default=None)
    parser.add_argument("--figures", action="store_true", help="只生成图表，不训练")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"device = {device}")

    if args.download_only:
        prepare_datasets()
        return
    if args.figures:
        write_summary(["custom_aug", "custom_noaug", "resnet18"])
        run_figures()
        return

    all_cfgs = configs()
    order = [args.only] if args.only else ["custom_aug", "custom_noaug", "resnet18"]
    t0 = time.time()
    # 先下载数据，避免第一次训练时卡住
    prepare_datasets()
    for name in order:
        print("=" * 64)
        fit(all_cfgs[name])
    write_summary(["custom_aug", "custom_noaug", "resnet18"])
    run_figures()
    print(f"all done in {(time.time() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()
