"""Visualization module: CNN architecture diagram, training curves, confusion matrix & error analysis.
Owner: 丁锦春 (Model Evaluation, Visualization & Error Analysis)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

from src.dataset import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"

CN_LABELS = {"metal": "金属 (metal)", "paper": "纸张 (paper)", "plastic": "塑料 (plastic)"}


def setup_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def draw_architecture_diagram(summary: Dict[str, Any], out_path: Path) -> None:
    setup_chinese_font()
    fig, ax = plt.subplots(figsize=(14.5, 5.2), dpi=220)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    total_params = summary["model_summary"]["total_params"]
    ax.text(
        7.25, 4.78,
        f"TrashCNN 轻量三层卷积神经网络架构图（总可训练参数量：{total_params:,} ≈ 0.16M）",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#1E293B"
    )

    blocks = [
        ("Input\n输入层", "3×96×96\nRGB归一化张量", "参数: 0", "#E2E8F0", "#475569"),
        ("Block 1\nConv1+BN+ReLU\n+MaxPool1", "3×3, s=1, p=1\nPool 2×2, s=2\n→ 32×48×48", "参数: 928", "#DBEAFE", "#1D4ED8"),
        ("Block 2\nConv2+BN+ReLU\n+MaxPool2", "3×3, s=1, p=1\nPool 2×2, s=2\n→ 64×24×24", "参数: 18,560", "#BFDBFE", "#1E40AF"),
        ("Block 3\nConv3+BN+ReLU\n+MaxPool3", "3×3, s=1, p=1\nPool 2×2, s=2\n→ 128×12×12", "参数: 73,984", "#93C5FD", "#1E3A8A"),
        ("GAP + Flatten\n自适应池化展平", "AdaptiveAvgPool\n(2×2) + Flatten\n→ 512 维特征", "参数: 0", "#FEF3C7", "#B45309"),
        ("FC 1\nDropout+Linear\n+ReLU", "512 → 128\nDropout(0.2/0.25)\nReLU 激活", "参数: 65,664", "#DCFCE7", "#15803D"),
        ("Output\nDropout+Linear\n+Softmax", "128 → 3 类\nmetal / paper\n/ plastic", "参数: 387", "#FCE7F3", "#BE185D"),
    ]

    x_positions = [0.35, 2.35, 4.35, 6.35, 8.35, 10.35, 12.35]
    w, h = 1.65, 3.15
    y0 = 1.05

    for i, (title, detail, ptxt, fc, ec) in enumerate(blocks):
        x = x_positions[i]
        box = patches.FancyBboxPatch(
            (x, y0), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.8, edgecolor=ec, facecolor=fc
        )
        ax.add_patch(box)

        # Title header area
        ax.text(x + w / 2, y0 + h - 0.52, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#0F172A")
        ax.plot([x + 0.12, x + w - 0.12], [y0 + h - 1.02, y0 + h - 1.02],
                color=ec, lw=0.9, alpha=0.55)
        ax.text(x + w / 2, y0 + 1.32, detail, ha="center", va="center",
                fontsize=8.5, color="#1E293B", linespacing=1.35)

        badge = patches.FancyBboxPatch(
            (x + 0.18, y0 + 0.16), w - 0.36, 0.42,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=0.8, edgecolor=ec, facecolor="white"
        )
        ax.add_patch(badge)
        ax.text(x + w / 2, y0 + 0.37, ptxt, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=ec)

        if i < len(blocks) - 1:
            ax.annotate(
                "", xy=(x_positions[i + 1] - 0.06, y0 + h / 2),
                xytext=(x + w + 0.06, y0 + h / 2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.4", color="#334155", lw=1.8)
            )

    ax.text(
        7.25, 0.42,
        "注：各卷积块均采用 3×3 卷积（stride=1, padding=1, bias=False）+ BatchNorm2d + ReLU + 2×2 MaxPool；训练损失采用 CrossEntropyLoss，推理阶段经 Softmax 输出三类概率。",
        ha="center", va="center", fontsize=8.8, color="#475569"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_group_curves(group_data: Dict[str, Any], title: str, out_path: Path) -> None:
    setup_chinese_font()
    hist = group_data["history"]
    epochs = [r["epoch"] for r in hist]
    tr_loss = [r["train_loss"] for r in hist]
    va_loss = [r["val_loss"] for r in hist]
    va_acc = [r["val_accuracy"] for r in hist]
    va_p = [r["val_macro_p"] for r in hist]
    va_r = [r["val_macro_r"] for r in hist]
    va_f1 = [r["val_macro_f1"] for r in hist]
    best_ep = group_data["best_epoch"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)
    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.01)

    ax1.plot(epochs, tr_loss, "-o", color="#2563EB", lw=2.0, ms=4, label="Train Loss")
    ax1.plot(epochs, va_loss, "--s", color="#DC2626", lw=1.8, ms=4, label="Val Loss")
    ax1.axvline(best_ep, color="#059669", ls=":", lw=1.5, label=f"Best Epoch ({best_ep})")
    ax1.set_title("训练与验证损失曲线", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10.5)
    ax1.set_ylabel("Loss", fontsize=10.5)
    ax1.set_xticks(epochs if len(epochs) <= 15 else epochs[::2])
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=9.5)

    ax2.plot(epochs, va_acc, "-o", color="#2563EB", lw=2.0, ms=4, label="Val Accuracy")
    ax2.plot(epochs, va_p, "-s", color="#D97706", lw=1.8, ms=4, label="Val Macro-Precision")
    ax2.plot(epochs, va_r, "-^", color="#7C3AED", lw=1.8, ms=4, label="Val Macro-Recall")
    ax2.plot(epochs, va_f1, "-d", color="#059669", lw=2.2, ms=4.5, label="Val Macro-F1")
    ax2.axvline(best_ep, color="#059669", ls=":", lw=1.5, label=f"Best Epoch ({best_ep})")
    ax2.set_title("验证集四项评价指标曲线", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10.5)
    ax2.set_ylabel("Score", fontsize=10.5)
    ax2.set_ylim(0.35, 1.02)
    ax2.set_xticks(epochs if len(epochs) <= 15 else epochs[::2])
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=9.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_comparison_curves(summary: Dict[str, Any], out_path: Path) -> None:
    setup_chinese_font()
    ha = summary["group_a"]["history"]
    hb = summary["group_b"]["history"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=200)
    fig.suptitle("参数组A（基线）与参数组B（正则优化）训练过程对比", fontsize=13, fontweight="bold", y=1.01)

    ax1.plot([r["epoch"] for r in ha], [r["train_loss"] for r in ha], "-o", color="#2563EB", ms=4, lw=2, label="组A Train Loss")
    ax1.plot([r["epoch"] for r in ha], [r["val_loss"] for r in ha], "--o", color="#93C5FD", ms=3.5, lw=1.6, label="组A Val Loss")
    ax1.plot([r["epoch"] for r in hb], [r["train_loss"] for r in hb], "-s", color="#DC2626", ms=4, lw=2, label="组B Train Loss")
    ax1.plot([r["epoch"] for r in hb], [r["val_loss"] for r in hb], "--s", color="#FCA5A5", ms=3.5, lw=1.6, label="组B Val Loss")
    ax1.set_title("Loss 收敛与泛化差距对比", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9)

    ax2.plot([r["epoch"] for r in ha], [r["val_macro_f1"] for r in ha], "-o", color="#2563EB", ms=4, lw=2, label="组A Val Macro-F1")
    ax2.plot([r["epoch"] for r in hb], [r["val_macro_f1"] for r in hb], "-s", color="#059669", ms=4, lw=2.2, label="组B Val Macro-F1")
    ax2.set_title("验证集 Macro-F1 曲线对比", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.35, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_error_analysis(summary: Dict[str, Any], out_path: Path) -> None:
    setup_chinese_font()
    cm_a = np.array(summary["group_a"]["test_final"]["confusion_matrix"])
    cm_b = np.array(summary["group_b"]["test_final"]["confusion_matrix"])
    best_key = summary["best_group"]
    mis = summary[best_key]["test_final"]["misclassified"][:6]

    fig = plt.figure(figsize=(13.2, 7.6), dpi=200)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.32)

    for idx, (cm, subtitle) in enumerate([
        (cm_a, f"参数组A 测试集混淆矩阵 (Acc={summary['group_a']['test_final']['metrics']['accuracy']:.4f})"),
        (cm_b, f"参数组B 测试集混淆矩阵 (Acc={summary['group_b']['test_final']['metrics']['accuracy']:.4f})"),
    ]):
        ax = fig.add_subplot(gs[0, idx * 3:(idx + 1) * 3])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(subtitle, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, fontsize=10)
        ax.set_yticklabels(CLASS_NAMES, fontsize=10)
        ax.set_xlabel("预测类别 (Predicted)")
        ax.set_ylabel("真实类别 (True)")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "#0F172A",
                    fontsize=12, fontweight="bold"
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for k in range(min(len(mis), 6)):
        item = mis[k]
        ax = fig.add_subplot(gs[1, k])
        with Image.open(item["path"]) as img:
            ax.imshow(img.convert("RGB"))
        fname = Path(item["path"]).name
        ax.set_title(
            f"{fname}\n真:{item['true_label']} / 误:{item['pred_label']}\n置信度:{item['confidence']*100:.1f}%",
            fontsize=8.5, color="#B91C1C"
        )
        ax.axis("off")

    fig.suptitle("独立测试集混淆矩阵对比及典型误分类样例分析", fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_all_plots() -> None:
    res_path = OUT_DIR / "experiment_results.json"
    summary = json.loads(res_path.read_text(encoding="utf-8"))

    draw_architecture_diagram(summary, OUT_DIR / "cnn_architecture.png")
    plot_group_curves(summary["group_a"], "参数组A（基线组）训练损失与验证指标变化曲线", OUT_DIR / "curves_group_a.png")
    plot_group_curves(summary["group_b"], "参数组B（正则优化组）训练损失与验证指标变化曲线", OUT_DIR / "curves_group_b.png")
    plot_comparison_curves(summary, OUT_DIR / "curves_comparison.png")
    plot_error_analysis(summary, OUT_DIR / "error_analysis.png")
    print("Generated all figures in:", OUT_DIR)


if __name__ == "__main__":
    generate_all_plots()
