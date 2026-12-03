# 实验三：图像分类（CIFAR-10）

华东师范大学《当代人工智能》实验课作业。本仓库实现了一个面向 CIFAR-10 的自建 CNN，并与 ImageNet 预训练 ResNet18 微调进行对照；在官方测试集上评估总体准确率、每类准确率，并给出训练曲线、混淆矩阵、误分类样本与 Grad-CAM 可视化。

- 姓名：钟尉
- 学号：10245501461
- GitHub：https://github.com/zwyzq/AI-Experiment3-ImageClassification

## 环境

建议使用独立虚拟环境（本机为 Apple Silicon，启用 MPS）：

```bash
# 已有 Anaconda 时
/opt/anaconda3/bin/python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

主要依赖版本（实际训练环境）：

- Python 3.13.5
- torch 2.15.0（macOS arm64，MPS 可用）
- torchvision 0.29.2
- numpy 2.1.3、matplotlib 3.10.0、scikit-learn 1.6.1、reportlab 5.0.1、pillow 11.1.0

无 MPS / CUDA 时会自动回退到 CPU，训练会明显变慢。

## 数据

使用 `torchvision.datasets.CIFAR10` 加载官方 CIFAR-10（60,000 张 32x32 彩色图像，10 类；官方训练 50,000 / 测试 10,000）。数据缓存目录为项目下的 `data/`。

从官方训练集中按类别分层划分 8:2 的训练/验证集（随机种子 42），得到 40,000 训练、10,000 验证。官方 10,000 测试集只用于最终评估，不参与调参。图像使用 CIFAR-10 常用均值/方差做标准化：

- mean = (0.4914, 0.4822, 0.4465)
- std = (0.2023, 0.1994, 0.2010)

若官方地址 `cs.toronto.edu` 下载过慢，可从 Hugging Face 镜像获取与官方 MD5 一致的 `cifar-10-python.tar.gz`（`c58f30108f718f92721af3b95e74349a`），解压到 `data/cifar-10-batches-py/`：

```bash
# 示例：使用 hf-mirror 下载后校验并解压到 data/
mkdir -p data
# 将 cifar-10-python.tar.gz 放到 data/ 后：
python - << 'PY'
import hashlib, tarfile
from pathlib import Path
p = Path("data/cifar-10-python.tar.gz")
h = hashlib.md5(p.read_bytes()).hexdigest()
assert h == "c58f30108f718f92721af3b95e74349a", h
with tarfile.open(p, "r:gz") as t:
    t.extractall("data")
print("ok")
PY
```

镜像示例：`https://hf-mirror.com/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz`

## 运行

在项目根目录下：

```bash
# 依次训练三个设定（自建 CNN 含增强、自建 CNN 无增强、ResNet18 微调），
# 并在官方测试集上评估、生成 figures/ 中的图表
python main.py

# 只跑其中一个设定
python main.py --only custom_aug
python main.py --only custom_noaug
python main.py --only resnet18

# 已有 outputs/ 中的日志与预测时，只重新出图
python main.py --figures

# 根据 outputs/experiment_summary.json 与 figures/ 生成不超过 5 页的 PDF 报告
python generate_report_pdf.py
```

训练默认随机种子 42，batch size 128。自建 CNN 使用 AdamW + 余弦学习率，ResNet18 使用 SGD（动量 0.9）+ 余弦学习率，均带权重衰减、标签平滑 0.1 与验证集早停。训练过程会把每个 epoch 的曲线写入 `outputs/<name>_history.json`，并把验证集上最好的权重保存为 `outputs/<name>_best.pth`。最终指标写入 `outputs/<name>_result.json` 和 `outputs/experiment_summary.json`。

报告中的准确率、每类结果和曲线全部来自上述真实训练日志，不必为了批改再跑一遍完整训练；若要复现，删除 `outputs/*_result.json` 后重新执行 `python main.py` 即可（随机种子固定，但 MPS 上仍可能出现微小数值差异）。

## 本次训练得到的官方测试准确率

环境：Python 3.13.5，PyTorch 2.15.0，torchvision 0.29.2，设备 MPS，种子 42。下列数字全部来自 `outputs/experiment_summary.json`。

| 设定 | 验证准确率 | 测试准确率 | 实际轮数 |
| --- | --- | --- | --- |
| 自建 CNN（含增强） | 86.52% | 86.04% | 18 |
| 自建 CNN（无增强） | 85.28% | 85.48% | 12 |
| ResNet18 微调 | 95.77% | 95.63% | 15 |

三组训练合计约 41.5 分钟。详细每类准确率、曲线与误分类分析见 `实验报告.pdf`。

## 主要结果文件

- `实验报告.pdf`：不超过 5 页的实验报告（文首含 GitHub 链接）
- `outputs/experiment_summary.json`：全部设定的超参数与测试指标
- `figures/`：损失/准确率曲线、混淆矩阵、每类准确率、误分类样本、Grad-CAM
- `outputs/*_best.pth`：各设定在验证集上最好的权重（体积较大，默认不纳入 git）

## 目录结构

```
.
├── main.py                  # 入口：下载数据、训练、评估、出图
├── models.py                # 自建 CNN（含 SE 注意力）与 CIFAR 版 ResNet18
├── train.py                 # 分层划分、训练循环、早停与调度
├── evaluate.py              # 曲线、混淆矩阵、每类准确率、误分类图
├── gradcam.py               # Grad-CAM 可视化
├── generate_report_pdf.py   # 生成实验报告 PDF
├── requirements.txt
├── data/                    # CIFAR-10 缓存（不纳入 git）
├── outputs/
└── figures/
```
