"""Dual-configuration (Group A vs Group B) CNN training and evaluation script.
Owner: 毛宇航 (Model Architecture & Training Pipeline)
"""
from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

from src.dataset import CLASS_NAMES, IMAGE_SIZE, NORM_MEAN, NORM_STD, create_dataloaders, set_seed
from src.evaluate import evaluate_model
from src.model import TrashCNN, count_params, get_layer_spec_rows

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "trashnet_3class"
CKPT_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "outputs"


@dataclass
class TrainConfig:
    name: str
    label: str
    optimizer: str
    lr: float
    epochs: int
    batch_size: int
    weight_decay: float
    augment: bool
    use_scheduler: bool
    dropout: float
    seed: int = 42
    diff_note: str = ""


GROUP_A = TrainConfig(
    name="group_a",
    label="参数组A（基线组）",
    optimizer="Adam",
    lr=1e-3,
    epochs=20,
    batch_size=32,
    weight_decay=0.0,
    augment=False,
    use_scheduler=False,
    dropout=0.2,
    seed=42,
    diff_note="基线配置：固定学习率 1e-3，无训练集数据增强、无权重衰减（weight_decay=0），Dropout=0.2，训练 20 轮",
)

GROUP_B = TrainConfig(
    name="group_b",
    label="参数组B（正则优化组）",
    optimizer="AdamW",
    lr=1.5e-3,
    epochs=30,
    batch_size=32,
    weight_decay=1e-4,
    augment=True,
    use_scheduler=True,
    dropout=0.25,
    seed=42,
    diff_note="相对组A引入训练集数据增强（随机水平翻转/±15°旋转/轻度色彩抖动）、AdamW 权重衰减（1e-4）、余弦退火学习率调度（初始 1.5e-3 衰减至 1e-5）、Dropout=0.25 并训练 30 轮",
)


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    total = 0
    for images, labels, _ in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        running_loss += float(loss.item()) * labels.size(0)
        total += labels.size(0)
    return running_loss / max(total, 1)


def run_experiment(cfg: TrainConfig, device: torch.device) -> Dict[str, Any]:
    set_seed(cfg.seed)
    train_loader, val_loader, test_loader, split_stats = create_dataloaders(
        DATA_DIR,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        augment=cfg.augment,
        image_size=IMAGE_SIZE,
    )

    model = TrashCNN(num_classes=len(CLASS_NAMES), dropout=cfg.dropout).to(device)
    criterion = nn.CrossEntropyLoss()

    if cfg.optimizer == "AdamW":
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-5)
        if cfg.use_scheduler
        else None
    )

    history: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = 1
    best_val_metrics: Dict[str, float] = {}
    ckpt_path = CKPT_DIR / f"best_{cfg.name}.pth"
    t0 = time.time()

    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_res = evaluate_model(model, val_loader, device, criterion)
        val_m = val_res["metrics"]
        cur_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch,
            "lr": round(cur_lr, 6),
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_res["loss"], 4),
            "val_accuracy": round(val_m["accuracy"], 4),
            "val_macro_p": round(val_m["macro_precision"], 4),
            "val_macro_r": round(val_m["macro_recall"], 4),
            "val_macro_f1": round(val_m["macro_f1"], 4),
        }
        history.append(row)

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_epoch = epoch
            best_val_metrics = val_m
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "image_size": IMAGE_SIZE,
                    "norm_mean": NORM_MEAN,
                    "norm_std": NORM_STD,
                    "dropout": cfg.dropout,
                    "config": asdict(cfg),
                    "best_epoch": best_epoch,
                    "best_val_metrics": best_val_metrics,
                },
                ckpt_path,
            )

        print(
            f"[{cfg.name}] Epoch {epoch:02d}/{cfg.epochs} | "
            f"TrainLoss={train_loss:.4f} | ValAcc={val_m['accuracy']:.4f} | "
            f"ValF1={val_m['macro_f1']:.4f}"
        )

    elapsed = round(time.time() - t0, 2)

    # Reload best validation checkpoint and evaluate on val & independent test set
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    final_val = evaluate_model(model, val_loader, device, criterion)
    final_test = evaluate_model(model, test_loader, device, criterion)

    print(
        f"==> [{cfg.name}] Best Epoch={best_epoch} | "
        f"Test Acc={final_test['metrics']['accuracy']:.4f}, "
        f"Macro-P={final_test['metrics']['macro_precision']:.4f}, "
        f"Macro-R={final_test['metrics']['macro_recall']:.4f}, "
        f"Macro-F1={final_test['metrics']['macro_f1']:.4f} ({elapsed}s)"
    )

    return {
        "config": asdict(cfg),
        "elapsed_sec": elapsed,
        "best_epoch": best_epoch,
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "split_stats": split_stats,
        "history": history,
        "val_final": final_val,
        "test_final": final_test,
    }


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    res_a = run_experiment(GROUP_A, device)
    res_b = run_experiment(GROUP_B, device)

    # Select superior model by validation Macro-F1 and copy as default deployment weights
    best_group = "group_b" if res_b["val_final"]["metrics"]["macro_f1"] >= res_a["val_final"]["metrics"]["macro_f1"] else "group_a"
    best_src = CKPT_DIR / f"best_{best_group}.pth"
    best_dst = CKPT_DIR / "best_trash_cnn.pth"
    best_dst.write_bytes(best_src.read_bytes())

    sample_model = TrashCNN(num_classes=len(CLASS_NAMES), dropout=0.35)
    summary = {
        "environment": {
            "os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda if device.type == "cuda" else "N/A",
        },
        "model_summary": {
            "name": "TrashCNN (3-Conv Lightweight CNN)",
            "total_params": count_params(sample_model),
            "layers": get_layer_spec_rows(sample_model),
        },
        "best_group": best_group,
        "deployed_checkpoint": str(best_dst.relative_to(ROOT)),
        "split_stats": res_a["split_stats"],
        "group_a": res_a,
        "group_b": res_b,
    }

    out_json = OUT_DIR / "experiment_results.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved full experiment summary -> {out_json}")
    print(f"Deployed best model ({best_group}) -> {best_dst}")


if __name__ == "__main__":
    main()
