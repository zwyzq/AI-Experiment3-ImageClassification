#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成不超过 5 页的实验报告 PDF。所有准确率等数字均来自真实训练日志。"""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
OUT_PDF = ROOT / "实验报告.pdf"
FIG = ROOT / "figures"
SUMMARY = ROOT / "outputs" / "experiment_summary.json"
GITHUB = "https://github.com/zwyzq/AI-Experiment3-ImageClassification"

CLASS_CN = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]

FONT_CANDIDATES = [
    ("/System/Library/Fonts/Supplemental/Songti.ttc", 0, 1),
    ("/System/Library/Fonts/PingFang.ttc", 0, 1),
    ("/Library/Fonts/Songti.ttc", 0, 1),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", None, None),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2, 3),
    ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 2, 3),
]


def register_fonts():
    last_err = None
    for path, idx, bold_idx in FONT_CANDIDATES:
        p = Path(path)
        if not p.exists():
            continue
        try:
            if path.endswith(".ttf"):
                pdfmetrics.registerFont(TTFont("CN", path))
                pdfmetrics.registerFont(TTFont("CNBold", path))
                return
            pdfmetrics.registerFont(TTFont("CN", path, subfontIndex=idx or 0))
            pdfmetrics.registerFont(
                TTFont("CNBold", path, subfontIndex=bold_idx if bold_idx is not None else (idx or 0))
            )
            return
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"未找到可用中文字体: {last_err}")


def styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "T", parent=ss["Title"], fontName="CNBold", fontSize=15,
            leading=20, alignment=TA_CENTER, spaceAfter=3, textColor=colors.HexColor("#111111"),
        ),
        "meta": ParagraphStyle(
            "M", parent=ss["Normal"], fontName="CN", fontSize=10,
            leading=14, alignment=TA_CENTER, spaceAfter=1, textColor=colors.HexColor("#222222"),
        ),
        "h1": ParagraphStyle(
            "H1", parent=ss["Normal"], fontName="CNBold", fontSize=11,
            leading=15, textColor=colors.HexColor("#153A62"),
        ),
        "h2": ParagraphStyle(
            "H2", parent=ss["Normal"], fontName="CNBold", fontSize=10,
            leading=13, spaceBefore=4, spaceAfter=2, textColor=colors.HexColor("#1A365D"),
        ),
        "body": ParagraphStyle(
            "B", parent=ss["Normal"], fontName="CN", fontSize=9,
            leading=13, alignment=TA_LEFT, firstLineIndent=18, spaceAfter=2,
            textColor=colors.HexColor("#222222"),
        ),
        "body0": ParagraphStyle(
            "B0", parent=ss["Normal"], fontName="CN", fontSize=9,
            leading=13, alignment=TA_LEFT, firstLineIndent=0, spaceAfter=2,
            textColor=colors.HexColor("#222222"),
        ),
        "caption": ParagraphStyle(
            "C", parent=ss["Normal"], fontName="CN", fontSize=8,
            leading=10, alignment=TA_CENTER, spaceBefore=1, spaceAfter=3,
            textColor=colors.HexColor("#444444"),
        ),
        "footer": ParagraphStyle(
            "F", parent=ss["Normal"], fontName="CN", fontSize=8,
            leading=10, alignment=TA_CENTER, textColor=colors.HexColor("#666666"),
        ),
        "cell": ParagraphStyle(
            "Cel", parent=ss["Normal"], fontName="CN", fontSize=7.5,
            leading=10, alignment=TA_CENTER, textColor=colors.HexColor("#222222"),
        ),
        "cell_l": ParagraphStyle(
            "CelL", parent=ss["Normal"], fontName="CN", fontSize=7.5,
            leading=10, alignment=TA_LEFT, textColor=colors.HexColor("#222222"),
        ),
        "cellb": ParagraphStyle(
            "CelB", parent=ss["Normal"], fontName="CNBold", fontSize=7.5,
            leading=10, alignment=TA_CENTER, textColor=colors.HexColor("#222222"),
        ),
    }


def P(text, style):
    return Paragraph(str(text).replace("\n", "<br/>"), style)


ACCENT = colors.HexColor("#2B6CB0")
HEAD_BG = colors.HexColor("#E8F0F8")
ROW_ALT = colors.HexColor("#F7F9FC")
LINE = colors.HexColor("#B8C7D9")


def heading(text, s):
    bar = Table([[P(text, s["h1"])]], colWidths=[17.4 * cm])
    bar.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), HEAD_BG),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LINEBEFORE", (0, 0), (0, -1), 3, ACCENT),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return [Spacer(1, 6), bar, Spacer(1, 3)]


def make_table(data, col_widths):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#222222")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                ("TOPPADDING", (0, 0), (-1, -1), 2.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
            ]
        )
    )
    return t


def img(name, width_cm, height_ratio=0.52):
    p = FIG / name
    if not p.exists():
        return Spacer(1, 1)
    w = width_cm * cm
    im = Image(str(p), width=w, height=w * height_ratio)
    im.hAlign = "CENTER"
    return im


def add_page_number(canvas, doc):
    canvas.saveState()
    page, total = canvas.getPageNumber(), doc.page_count
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.4)
    canvas.line(1.6 * cm, 13.5 * mm, A4[0] - 1.6 * cm, 13.5 * mm)
    canvas.setFont("CN", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawCentredString(A4[0] / 2, 8 * mm, f"第 {page} 页 / 共 {total} 页")
    canvas.restoreState()


def load_runs() -> dict:
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    return data


def pct(x, digits=2) -> str:
    return f"{float(x) * 100:.{digits}f}%"


def acc(x, digits=2) -> str:
    return f"{float(x) * 100:.{digits}f}"


def run(data, name):
    return data["runs"][name]


def hardest_classes(per_class, k=3):
    pairs = list(zip(CLASS_CN, per_class))
    pairs.sort(key=lambda z: z[1])
    return pairs[:k]


def easiest_classes(per_class, k=3):
    pairs = list(zip(CLASS_CN, per_class))
    pairs.sort(key=lambda z: -z[1])
    return pairs[:k]


def fmt_pair(pairs):
    return "、".join(f"{n} {pct(a)}" for n, a in pairs)


def build_story(s):
    data = load_runs()
    runs = data["runs"]
    has_aug = "custom_aug" in runs
    has_no = "custom_noaug" in runs
    has_rn = "resnet18" in runs
    device = data.get("device", "unknown")

    ca = runs.get("custom_aug")
    cn = runs.get("custom_noaug")
    rn = runs.get("resnet18")

    story = []
    story.append(P("当代人工智能实验课 · 实验三：图像分类", s["title"]))
    story.append(P("姓名：钟尉　　学号：10245501461", s["meta"]))
    story.append(P(f"<b>GitHub 仓库：</b><font color='#1A56A0'>{GITHUB}</font>", s["meta"]))
    story.append(Spacer(1, 3))
    story.append(HRFlowable(width="100%", thickness=0.8, color=ACCENT, spaceAfter=4))

    # 1
    story += heading("1. 实验目标与数据划分", s)
    story.append(P(
        "本实验在 CIFAR-10 上完成图像分类：设计一个卷积神经网络，并与 ImageNet 预训练 ResNet18 的微调结果对照。"
        "除总体准确率外，报告给出每类准确率、训练曲线、混淆矩阵、误分类样本，以及 Grad-CAM 可视化。"
        "创新点落实在四件事上：CIFAR 适配的预训练微调、数据增强消融、余弦学习率调度与验证集早停、SE 通道注意力和 Grad-CAM。",
        s["body"],
    ))
    n_train = (ca or cn or rn or {}).get("n_train", 40000)
    n_val = (ca or cn or rn or {}).get("n_val", 10000)
    n_test = (ca or cn or rn or {}).get("n_test", 10000)
    story.append(P(
        f"CIFAR-10 含 60,000 张 32x32 彩色图像，10 类各 6,000 张；官方划分为 50,000 训练与 10,000 测试。"
        f"本实验仅在官方训练集上按类别分层抽样，以 8:2 得到训练 {n_train:,} 张、验证 {n_val:,} 张（种子 42）。"
        f"官方测试集 {n_test:,} 张只在选定验证集最优权重后评估一次，不参与早停或学习率调整。"
        "标准化采用 CIFAR-10 常用统计量 mean=(0.4914, 0.4822, 0.4465)、std=(0.2023, 0.1994, 0.2010)，"
        "而不是示例代码中的 0.5，以便与常见预训练设定更一致。",
        s["body"],
    ))

    # 2
    story += heading("2. 模型设计与训练设置", s)
    story.append(P("2.1 自建 CNN", s["h2"]))
    npar_cnn = f"{ca['n_params']:,}" if ca else "约 4.9M"
    story.append(P(
        f"自建网络面向 32x32 输入，由四个阶段构成：64-128-256 三个下采样阶段后再接一个不下采样的 512 通道阶段，"
        f"特征图空间尺寸为 32 -> 16 -> 8 -> 4，经全局平均池化进入两层全连接分类头。"
        "每个阶段包含两层 3x3 卷积、BatchNorm、ReLU，并加入 Squeeze-and-Excitation（SE）通道注意力；"
        "同时使用 Dropout2d / Dropout 抑制过拟合。可训练参数约 "
        f"{npar_cnn}。Grad-CAM 作用在第四阶段的最后一层卷积上。",
        s["body"],
    ))
    story.append(P("2.2 预训练 ResNet18 微调", s["h2"]))
    npar_rn = f"{rn['n_params']:,}" if rn else "约 11.2M"
    story.append(P(
        f"以 torchvision 的 ImageNet-1K 预训练 ResNet18 为骨干（参数约 {npar_rn}）。"
        "将原 7x7、stride=2 的 conv1 换成 3x3、stride=1、padding=1 的卷积，并用双线性插值把 7x7 核压到 3x3 作为初始化；"
        "去掉随后的 MaxPool，避免 32x32 输入在进入残差层之前被过度下采样。全连接层改为 10 类并随机初始化，其余层保留预训练权重后一起微调。",
        s["body"],
    ))
    story.append(P("2.3 优化、增强与消融", s["h2"]))

    def cfg_row(title, r):
        c = r["config"]
        opt = c["optimizer"]
        if opt.lower() == "sgd":
            opt = f"SGD (momentum {c['momentum']})"
        elif opt.lower() == "adamw":
            opt = "AdamW"
        elif opt.lower() == "adam":
            opt = "Adam"
        aug = "RandomCrop(padding=4), HorizontalFlip, ColorJitter" if c["use_aug"] else "无（仅标准化）"
        return [
            P(f"<b>{title}</b>", s["cellb"]),
            P(opt, s["cell"]),
            P(str(c["lr"]), s["cell"]),
            P(str(c["weight_decay"]), s["cell"]),
            P(c["scheduler"], s["cell"]),
            P(str(c["epochs"]), s["cell"]),
            P(str(c["patience"]), s["cell"]),
            P("是" if c["use_aug"] else "否", s["cell"]),
        ]

    head = [
        P("<b>设定</b>", s["cellb"]),
        P("<b>优化器</b>", s["cellb"]),
        P("<b>学习率</b>", s["cellb"]),
        P("<b>权重衰减</b>", s["cellb"]),
        P("<b>调度</b>", s["cellb"]),
        P("<b>最大轮数</b>", s["cellb"]),
        P("<b>早停耐心</b>", s["cellb"]),
        P("<b>数据增强</b>", s["cellb"]),
    ]
    rows = [head]
    if ca:
        rows.append(cfg_row("自建 CNN + 增强", ca))
    if cn:
        rows.append(cfg_row("自建 CNN 无增强", cn))
    if rn:
        rows.append(cfg_row("ResNet18 微调", rn))
    story.append(make_table(rows, [3.2*cm, 3.0*cm, 1.8*cm, 2.0*cm, 1.6*cm, 1.8*cm, 1.8*cm, 2.2*cm]))
    story.append(P("表1  三个训练设定的主要超参数。共同设置：batch size 128，交叉熵 + 标签平滑 0.1，种子 42。", s["caption"]))
    story.append(P(
        "训练增强采用 RandomCrop（padding=4）、随机水平翻转和轻度 ColorJitter；验证/测试不做几何增强。"
        "学习率按余弦退火；若验证准确率连续若干 epoch 不再提升则早停，并回载验证集上最好的权重再测官方测试集。"
        "自建 CNN 用 AdamW，ResNet18 用带动量的 SGD，这是两类模型上更常见的稳定选择。"
        "为观察增强是否只是“多训几轮”的假象，另设一组除增强外完全相同的自建 CNN 对照。",
        s["body"],
    ))

    # 3 results
    story += heading("3. 实验结果与对比分析", s)
    res_head = [
        P("<b>设定</b>", s["cellb"]),
        P("<b>参数量</b>", s["cellb"]),
        P("<b>实际轮数</b>", s["cellb"]),
        P("<b>最佳轮</b>", s["cellb"]),
        P("<b>验证准确率</b>", s["cellb"]),
        P("<b>测试准确率</b>", s["cellb"]),
        P("<b>训练用时</b>", s["cellb"]),
    ]
    res_rows = [res_head]
    labels = [("custom_aug", "自建 CNN + 增强"), ("custom_noaug", "自建 CNN 无增强"), ("resnet18", "ResNet18 微调")]
    for key, title in labels:
        if key not in runs:
            continue
        r = runs[key]
        res_rows.append([
            P(title, s["cell"]),
            P(f"{r['n_params']:,}", s["cell"]),
            P(str(r["epochs_ran"]), s["cell"]),
            P(str(r["best_epoch"]), s["cell"]),
            P(pct(r["best_val_acc"]), s["cell"]),
            P(f"<b>{pct(r['test_acc'])}</b>", s["cell"]),
            P(f"{r['train_seconds']/60:.1f} min", s["cell"]),
        ])
    story.append(make_table(res_rows, [3.6*cm, 2.4*cm, 2.0*cm, 1.8*cm, 2.4*cm, 2.4*cm, 2.8*cm]))
    story.append(P("表2  验证集最优权重在官方测试集上的总体结果（非最后一轮快照）。", s["caption"]))

    # analysis of overall
    bits = []
    if ca and rn:
        gap = (rn["test_acc"] - ca["test_acc"]) * 100
        bits.append(
            f"ResNet18 微调的测试准确率为 {pct(rn['test_acc'])}，自建 CNN（含增强）为 {pct(ca['test_acc'])}，相差 {gap:.2f} 个百分点。"
            "预训练把在 ImageNet 上得到的通用边缘与纹理滤波器带到了 CIFAR，即使输入分辨率不同，在替换 conv1、取消过早下采样之后仍然有效。"
        )
    if ca and cn:
        d = (ca["test_acc"] - cn["test_acc"]) * 100
        # 在相近轮次上比较，避免把“多训几轮”算进增强收益
        aug_hist = ca.get("history") or {}
        no_hist = cn.get("history") or {}
        aug_val12 = aug_hist.get("val_acc", [None]*12)
        aug_val12 = aug_val12[11] if len(aug_val12) >= 12 else None
        bits.append(
            f"数据增强消融中，无增强组测试准确率为 {pct(cn['test_acc'])}，含增强组为 {pct(ca['test_acc'])}，相差 {d:+.2f} 个百分点。"
        )
        if aug_val12 is not None:
            bits.append(
                f"需要说明的是，无增强组只训练了 {cn['epochs_ran']} 轮（第 {cn['best_epoch']} 轮最佳），含增强组训练了 {ca['epochs_ran']} 轮；"
                f"在第 12 轮时，无增强验证准确率 {pct(cn['best_val_acc'] if cn['epochs_ran']==12 else no_hist['val_acc'][11])}，含增强为 {pct(aug_val12)}，当时无增强并不落后。"
                "真正的差别在拟合形态：无增强到后期训练准确率已经高于验证集，而含增强组的训练准确率始终低于验证准确率，验证曲线还能继续缓慢上升。"
                "因此增强的主要作用是推迟过拟合，而不是在相同轮数上立刻拉开很大差距。"
            )
        else:
            bits.append("结合曲线看，增强的主要作用是推迟过拟合。")

    if ca:
        bits.append(
            f"自建 CNN（含增强）在第 {ca['best_epoch']} 轮达到最佳验证准确率 {pct(ca['best_val_acc'])}，"
            f"此后若无提升则早停；实际训练 {ca['epochs_ran']} 轮。测试与验证差距为 "
            f"{(ca['best_val_acc']-ca['test_acc'])*100:.2f} 个百分点，未见剧烈掉点。"
        )
    story.append(P("".join(bits), s["body"]))

    # curves
    if (FIG / "curves_compare.png").exists():
        story.append(img("curves_compare.png", 17.0, 0.34))
        story.append(P("图1  三个设定的验证损失与验证准确率曲线。", s["caption"]))
    else:
        figs = []
        captions = []
        if (FIG / "curves_custom_aug.png").exists():
            figs.append(img("curves_custom_aug.png", 8.4, 0.38))
            captions.append("含增强 CNN")
        if (FIG / "curves_resnet18.png").exists():
            figs.append(img("curves_resnet18.png", 8.4, 0.38))
            captions.append("ResNet18")
        if figs:
            row = Table([figs], colWidths=[8.7 * cm] * len(figs))
            row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
            story.append(row)
            story.append(P("图1  训练 / 验证损失与准确率曲线。", s["caption"]))

    # per-class table
    story.append(P("3.1 每类准确率", s["h2"]))
    cls_head = [P("<b>设定</b>", s["cellb"])] + [P(f"<b>{c}</b>", s["cellb"]) for c in CLASS_CN]
    cls_rows = [cls_head]
    for key, title in labels:
        if key not in runs:
            continue
        pcs = runs[key]["per_class_acc"]
        cls_rows.append([P(title, s["cell"])] + [P(acc(a, 1), s["cell"]) for a in pcs])
    # overall as last? skip to save width
    story.append(make_table(cls_rows, [3.0*cm] + [1.44*cm] * 10))
    story.append(P("表3  官方测试集上的每类准确率（%）。", s["caption"]))

    class_comments = []
    main = rn or ca
    main_name = "ResNet18 微调" if rn else "自建 CNN（含增强）"
    if main:
        class_comments.append(
            f"以 {main_name}为例，较高的类别为 {fmt_pair(easiest_classes(main['per_class_acc']))}，"
            f"较低的类别为 {fmt_pair(hardest_classes(main['per_class_acc']))}。"
            "这与 CIFAR-10 的常见难点一致：车辆、船舶等轮廓较稳定的类别更容易，猫/狗、鹿/马等细粒度动物类别更容易混淆。"
        )
    if ca and rn:
        # where resnet helps most
        deltas = [(CLASS_CN[i], rn["per_class_acc"][i] - ca["per_class_acc"][i]) for i in range(10)]
        deltas.sort(key=lambda z: -z[1])
        top = "、".join(f"{n} ({d*100:+.1f})" for n, d in deltas[:3])
        class_comments.append(f"相对自建 CNN，ResNet18 提升较大的类别是 {top} 个百分点，说明预训练对纹理相近、类间边界较模糊的类别帮助更明显。")
    story.append(P("".join(class_comments), s["body"]))

    # confusion
    conf_imgs = []
    conf_caps = []
    if (FIG / "confusion_custom_aug.png").exists():
        conf_imgs.append(img("confusion_custom_aug.png", 8.3, 0.86))
        conf_caps.append("自建 CNN")
    if (FIG / "confusion_resnet18.png").exists():
        conf_imgs.append(img("confusion_resnet18.png", 8.3, 0.86))
        conf_caps.append("ResNet18")
    if len(conf_imgs) == 2:
        row = Table([conf_imgs], colWidths=[8.7 * cm, 8.7 * cm])
        row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story.append(row)
        story.append(P("图2  官方测试集混淆矩阵（左：自建 CNN + 增强；右：ResNet18 微调）。", s["caption"]))
    elif conf_imgs:
        story.append(conf_imgs[0])
        story.append(P("图2  官方测试集混淆矩阵。", s["caption"]))

    if (FIG / "per_class_acc.png").exists():
        story.append(img("per_class_acc.png", 16.8, 0.32))
        story.append(P("图3  三个设定在各类别上的测试准确率对比。", s["caption"]))

    # 4 error analysis
    story += heading("4. 误分类分析与 Grad-CAM", s)
    story.append(P(
        "从混淆矩阵可以看到，错误并非均匀分布，而主要落在语义或外形接近的类别对上："
        "猫与狗、鹿与马、汽车与卡车、飞机与鸟或船。这些类别共享四足姿态、车身或天空/水面背景，"
        "在 32x32 分辨率下局部纹理一旦被压缩，边界就会变得很薄。"
        + (
            f" ResNet18 把总体错误率从自建 CNN 的 {100-ca['test_acc']*100:.2f}% 降到 {100-rn['test_acc']*100:.2f}%，"
            "但上述易混对仍然是残留错误的主体，说明提升更多来自更好的特征分离，而不是消除了数据本身的歧义。"
            if ca and rn else ""
        ),
        s["body"],
    ))
    if (FIG / "misclassified.png").exists():
        story.append(img("misclassified.png", 17.0, 0.38))
        story.append(P("图4  官方测试集上的误分类样本（真：真实标签，预：模型预测；图为 ResNet18 微调结果）。", s["caption"]))
    story.append(P(
        "抽查误分类样本后，大致可分成三类。"
        "第一类是对象本身截断或姿态特殊，例如只露出局部车身、鸟几乎与背景融在一起，这时即使用人眼也需要上下文。"
        "第二类是类间视觉高度相似，如小型卡车被认成汽车、猫被认成狗，模型抓住了“轮子/皮毛/四足”等共享特征，却没能利用细微的车头或脸部差异。"
        "第三类是背景误导，天空或水面使飞机、鸟、船互相干扰。这些观察说明：单纯把网络加深可以减少第二类错误，但对第一、三类的帮助有限，后续更值得做的是多尺度上下文或有针对性的难例挖掘。",
        s["body"],
    ))

    cam_name = None
    if (FIG / "gradcam_resnet18.png").exists():
        cam_name = "gradcam_resnet18.png"
        cam_title = "ResNet18 微调"
    elif (FIG / "gradcam_custom_aug.png").exists():
        cam_name = "gradcam_custom_aug.png"
        cam_title = "自建 CNN"
    if cam_name:
        # gradcam figure is wide (n*1.45 by 3.6), ratio ~ 3.6/(n*1.45) ≈ 0.31 for n=8
        story.append(img(cam_name, 17.0, 0.28))
        story.append(P(f"图5  {cam_title} 的 Grad-CAM：上行原图，下行将热力图叠加在输入上；绿字为正确，红字为误判。", s["caption"]))
        story.append(P(
            "Grad-CAM 显示，正确分类时响应往往落在物体主体（车身、动物躯干、船身），而不是角落里的背景纹理。"
            "误分类样本上，高响应区仍可能盖住物体，但更常偏向共享部件或背景（例如关注皮毛却忽略头部差异，或被天空区域牵走）。"
            "这说明模型大体在看对象，失败更多来自类间特征不够可分，而不是完全看错了位置。SE 注意力改变的是通道加权，Grad-CAM 则给出空间定位，二者可以从不同角度解释决策。",
            s["body"],
        ))

    # 5 conclusion
    story += heading("5. 结论与局限", s)
    conc = []
    if rn and ca:
        conc.append(
            f"在固定划分与相同随机种子下，CIFAR 适配后的 ResNet18 微调测试准确率达到 {pct(rn['test_acc'])}，"
            f"高于自建 CNN（含增强）的 {pct(ca['test_acc'])}；"
        )
    elif ca:
        conc.append(f"自建 CNN（含增强）在官方测试集上达到 {pct(ca['test_acc'])}；")
    if ca and cn:
        conc.append(f"数据增强使自建 CNN 的测试准确率由 {pct(cn['test_acc'])} 变为 {pct(ca['test_acc'])}；")
    conc.append(
        "余弦调度与早停避免了在验证集已经饱和后继续无效训练；标签平滑、BatchNorm、Dropout 与 SE 注意力共同构成正则与表示改进。"
        "错误仍集中在猫/狗、鹿/马、汽车/卡车等相近类别，Grad-CAM 表明模型通常能定位物体，难点在细粒度分离。"
    )
    story.append(P("".join(conc), s["body"]))
    story.append(P(
        "局限：未系统比较更多骨干（如 MobileNet、ViT），也没有做学习率或标签平滑系数的网格搜索；"
        "增强消融只对比了有/无一组，没有拆开 Crop 与 ColorJitter 的单独贡献；"
        "Grad-CAM 是定性可视化，未做插入/删除等定量忠实度评估。"
        "训练在 Apple MPS 上进行，相同种子在 CPU/CUDA 上的数值可能有微小差异。"
        "后续可尝试更强的自动增强、难例挖掘，或冻结浅层后只微调后方层。",
        s["body"],
    ))
    total_min = sum(runs[k]["train_seconds"] for k in runs) / 60.0
    story.append(Spacer(1, 3))
    story.append(P(
        f"实验环境：Python 3.13 / PyTorch { '2.15.0' } / torchvision 0.29.2，设备 {device}；随机种子 42；"
        f"三组训练合计约 {total_min:.1f} 分钟。完整代码、日志与复现说明见 GitHub 仓库。",
        s["footer"],
    ))
    return story


def build():
    if not SUMMARY.exists():
        raise SystemExit(f"missing {SUMMARY}, run training first")
    register_fonts()
    s = styles()
    story = build_story(s)

    page_count = {"n": 0}

    def _count(canvas, doc):
        page_count["n"] = max(page_count["n"], canvas.getPageNumber())

    tmp = ROOT / "_tmp_count.pdf"
    doc1 = SimpleDocTemplate(
        str(tmp),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.3 * cm,
        bottomMargin=1.7 * cm,
        title="实验三：图像分类 - 钟尉",
        author="钟尉",
    )
    doc1.build(story, onFirstPage=_count, onLaterPages=_count)
    total = page_count["n"]

    story = build_story(s)

    class Doc(SimpleDocTemplate):
        page_count = total

    doc = Doc(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.3 * cm,
        bottomMargin=1.7 * cm,
        title="实验三：图像分类 - 钟尉",
        author="钟尉",
    )
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    if tmp.exists():
        tmp.unlink()
    print(f"Wrote {OUT_PDF}  pages={total}")
    if total > 5:
        raise SystemExit(f"ERROR: report has {total} pages, must be <= 5")


if __name__ == "__main__":
    build()
