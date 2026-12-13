"""Tkinter desktop GUI for single-image trash classification with exception handling.
Owner: 王雨轩 (Desktop GUI & Exception Handling)
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Optional, Tuple

import torch
from PIL import Image, ImageTk, UnidentifiedImageError
from torchvision import transforms

from src.dataset import CLASS_NAMES, IMAGE_SIZE, NORM_MEAN, NORM_STD
from src.model import TrashCNN

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT / "checkpoints" / "best_trash_cnn.pth"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}
CN_MAP = {"metal": "金属 (metal)", "paper": "纸张 (paper)", "plastic": "塑料 (plastic)"}


class TrashClassifierApp:
    def __init__(self, root: tk.Tk, ckpt_path: Path = DEFAULT_CKPT, auto_load: bool = True):
        self.root = root
        self.root.title("基于 CNN 的垃圾图片分类系统（TrashNet 三分类）")
        self.root.geometry("860x540")
        self.root.configure(bg="#F8FAFC")
        self.root.resizable(False, False)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_path = ckpt_path
        self.model: Optional[TrashCNN] = None
        self.class_names = list(CLASS_NAMES)
        self.image_size = IMAGE_SIZE
        self.norm_mean = NORM_MEAN
        self.norm_std = NORM_STD
        self.transform = self._build_transform()
        self._photo_ref: Optional[ImageTk.PhotoImage] = None

        self._build_ui()
        if auto_load:
            self.load_model(ckpt_path, silent=True)

    def _build_transform(self) -> transforms.Compose:
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std),
        ])

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#1E3A8A", height=62)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        tk.Label(
            header,
            text="基于轻量 CNN 的垃圾图片分类识别系统",
            font=("Microsoft YaHei", 15, "bold"),
            fg="white",
            bg="#1E3A8A",
        ).pack(side=tk.LEFT, padx=20, pady=12)

        self.model_status_var = tk.StringVar(value="模型状态：未加载")
        tk.Label(
            header,
            textvariable=self.model_status_var,
            font=("Microsoft YaHei", 10),
            fg="#DBEAFE",
            bg="#1E3A8A",
        ).pack(side=tk.RIGHT, padx=20)

        body = tk.Frame(self.root, bg="#F8FAFC")
        body.pack(fill=tk.BOTH, expand=True, padx=18, pady=14)

        # Left column: image preview & buttons
        left = tk.Frame(body, bg="white", highlightbackground="#CBD5E1", highlightthickness=1)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 14))
        left.configure(width=390, height=430)
        left.pack_propagate(False)

        tk.Label(
            left, text="上传图片预览（支持 JPG / PNG）",
            font=("Microsoft YaHei", 11, "bold"), bg="white", fg="#334155"
        ).pack(pady=(10, 6))

        self.preview_label = tk.Label(
            left,
            text="请点击下方按钮选择图片\n（支持 .jpg / .jpeg / .png）",
            font=("Microsoft YaHei", 10),
            bg="#F1F5F9",
            fg="#64748B",
            width=42,
            height=14,
            relief=tk.SOLID,
            bd=1,
        )
        self.preview_label.pack(padx=16, pady=6)

        self.file_label_var = tk.StringVar(value="当前文件：未选择")
        tk.Label(
            left, textvariable=self.file_label_var,
            font=("Microsoft YaHei", 9), bg="white", fg="#475569", wraplength=355
        ).pack(pady=(4, 8))

        btn_row1 = tk.Frame(left, bg="white")
        btn_row1.pack(pady=4)
        tk.Button(
            btn_row1, text="选择图片并识别", command=self.on_select_file,
            font=("Microsoft YaHei", 10, "bold"), bg="#2563EB", fg="white",
            activebackground="#1D4ED8", activeforeground="white",
            relief=tk.FLAT, padx=16, pady=6, cursor="hand2"
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            btn_row1, text="选择权重加载", command=self.on_select_model,
            font=("Microsoft YaHei", 10), bg="#0F766E", fg="white",
            activebackground="#115E59", activeforeground="white",
            relief=tk.FLAT, padx=12, pady=6, cursor="hand2"
        ).pack(side=tk.LEFT, padx=6)

        btn_row2 = tk.Frame(left, bg="white")
        btn_row2.pack(pady=4)
        tk.Button(
            btn_row2, text="卸载模型（异常验证）", command=self.unload_model,
            font=("Microsoft YaHei", 9), bg="#E2E8F0", fg="#334155",
            relief=tk.FLAT, padx=12, pady=4, cursor="hand2"
        ).pack(side=tk.LEFT, padx=6)

        # Right column: prediction result & probability bars & logs
        right = tk.Frame(body, bg="white", highlightbackground="#CBD5E1", highlightthickness=1)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(
            right, text="分类识别结果",
            font=("Microsoft YaHei", 11, "bold"), bg="white", fg="#334155"
        ).pack(anchor="w", padx=18, pady=(12, 6))

        result_card = tk.Frame(right, bg="#EFF6FF", highlightbackground="#93C5FD", highlightthickness=1)
        result_card.pack(fill=tk.X, padx=18, pady=4)

        self.pred_cls_var = tk.StringVar(value="预测类别：--")
        self.pred_prob_var = tk.StringVar(value="最高预测概率：--")
        tk.Label(
            result_card, textvariable=self.pred_cls_var,
            font=("Microsoft YaHei", 14, "bold"), bg="#EFF6FF", fg="#1D4ED8"
        ).pack(anchor="w", padx=14, pady=(10, 2))
        tk.Label(
            result_card, textvariable=self.pred_prob_var,
            font=("Microsoft YaHei", 11), bg="#EFF6FF", fg="#1E293B"
        ).pack(anchor="w", padx=14, pady=(0, 10))

        tk.Label(
            right, text="三类 Softmax 概率分布",
            font=("Microsoft YaHei", 10, "bold"), bg="white", fg="#334155"
        ).pack(anchor="w", padx=18, pady=(12, 4))

        self.prob_bars: Dict[str, ttk.Progressbar] = {}
        self.prob_labels: Dict[str, tk.StringVar] = {}
        bars_frame = tk.Frame(right, bg="white")
        bars_frame.pack(fill=tk.X, padx=18)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Blue.Horizontal.TProgressbar", troughcolor="#E2E8F0", background="#2563EB")

        for cls in CLASS_NAMES:
            row = tk.Frame(bars_frame, bg="white")
            row.pack(fill=tk.X, pady=4)
            tk.Label(
                row, text=CN_MAP[cls], width=15, anchor="w",
                font=("Microsoft YaHei", 10), bg="white", fg="#1E293B"
            ).pack(side=tk.LEFT)
            pb = ttk.Progressbar(row, style="Blue.Horizontal.TProgressbar", length=165, maximum=100)
            pb.pack(side=tk.LEFT, padx=6)
            var = tk.StringVar(value="0.00%")
            tk.Label(row, textvariable=var, width=8, anchor="e",
                     font=("Consolas", 10), bg="white", fg="#334155").pack(side=tk.LEFT)
            self.prob_bars[cls] = pb
            self.prob_labels[cls] = var

        tk.Label(
            right, text="运行状态与异常提示日志",
            font=("Microsoft YaHei", 10, "bold"), bg="white", fg="#334155"
        ).pack(anchor="w", padx=18, pady=(14, 4))

        self.log_box = tk.Text(
            right, height=7, font=("Microsoft YaHei", 9),
            bg="#F8FAFC", fg="#334155", relief=tk.SOLID, bd=1, wrap=tk.WORD
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=18, pady=(0, 14))
        self.log_box.configure(state=tk.DISABLED)

    def log(self, msg: str, level: str = "INFO") -> None:
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, f"[{level}] {msg}\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def load_model(self, path: Path, silent: bool = False) -> bool:
        try:
            if not path.is_file():
                raise FileNotFoundError(f"未找到模型权重文件：{path}")
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            self.class_names = list(ckpt.get("class_names", CLASS_NAMES))
            self.image_size = int(ckpt.get("image_size", IMAGE_SIZE))
            self.norm_mean = tuple(ckpt.get("norm_mean", NORM_MEAN))
            self.norm_std = tuple(ckpt.get("norm_std", NORM_STD))
            dropout = float(ckpt.get("dropout", 0.35))
            self.transform = self._build_transform()

            model = TrashCNN(num_classes=len(self.class_names), dropout=dropout).to(self.device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self.model = model
            self.ckpt_path = path

            dev_str = "GPU (CUDA)" if self.device.type == "cuda" else "CPU"
            self.model_status_var.set(f"模型状态：已加载 ({path.name} | {dev_str})")
            self.log(f"成功加载模型权重：{path.name}（设备：{dev_str}，输入：{self.image_size}×{self.image_size}）")
            return True
        except Exception as e:
            self.model = None
            self.model_status_var.set("模型状态：未加载")
            self.log(f"模型加载失败：{e}", level="ERROR")
            if not silent:
                messagebox.showerror("模型加载失败", str(e))
            return False

    def unload_model(self) -> None:
        self.model = None
        self.model_status_var.set("模型状态：未加载")
        self.pred_cls_var.set("预测类别：--")
        self.pred_prob_var.set("最高预测概率：--")
        for cls in CLASS_NAMES:
            self.prob_bars[cls]["value"] = 0
            self.prob_labels[cls].set("0.00%")
        self.log("已手动卸载模型权重，当前处于“模型未加载”状态。", level="WARN")

    def on_select_model(self) -> None:
        fpath = filedialog.askopenfilename(
            title="选择模型权重文件 (.pth)",
            initialdir=str(ROOT / "checkpoints"),
            filetypes=[("PyTorch Weights", "*.pth"), ("All Files", "*.*")],
        )
        if fpath:
            self.load_model(Path(fpath), silent=False)

    def on_select_file(self) -> None:
        fpath = filedialog.askopenfilename(
            title="选择待识别图片（JPG / PNG）",
            filetypes=[("所有文件（支持测试非图片异常）", "*.*"), ("图片文件", "*.jpg *.jpeg *.png")],
        )
        if fpath:
            self.predict_file(Path(fpath), show_popup=True)

    @torch.no_grad()
    def predict_file(self, path: Path, show_popup: bool = True) -> Optional[Tuple[str, float, Dict[str, float]]]:
        self.file_label_var.set(f"当前文件：{path.name}")

        # Exception check 1: Model not loaded
        if self.model is None:
            msg = "当前尚未加载模型权重！请先点击“选择权重加载”加载 checkpoints/best_trash_cnn.pth 后再执行识别。"
            self.pred_cls_var.set("预测类别：未加载模型")
            self.pred_prob_var.set("提示：请先加载模型权重")
            self.log(msg, level="WARN")
            if show_popup:
                messagebox.showwarning("模型未加载", msg)
            return None

        # Exception check 2: Non-image file or corrupted image
        if not path.is_file() or path.suffix.lower() not in ALLOWED_EXTS:
            msg = f"文件格式不受支持：{path.name}。请上传有效的 JPG 或 PNG 图片文件！"
            self.pred_cls_var.set("预测类别：输入无效")
            self.pred_prob_var.set("提示：仅支持 JPG / PNG 图片")
            self.log(msg, level="ERROR")
            if show_popup:
                messagebox.showerror("非图片文件错误", msg)
            return None

        try:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                # Update preview thumbnail
                thumb = rgb.copy()
                thumb.thumbnail((330, 235))
                self._photo_ref = ImageTk.PhotoImage(thumb)
                self.preview_label.configure(image=self._photo_ref, text="", width=330, height=235)
                tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        except (UnidentifiedImageError, OSError) as e:
            msg = f"无法解析图片文件（文件损坏或伪装后缀）：{path.name}（{e}）"
            self.pred_cls_var.set("预测类别：解析失败")
            self.pred_prob_var.set("提示：请检查图片完整性")
            self.log(msg, level="ERROR")
            if show_popup:
                messagebox.showerror("图片解析异常", msg)
            return None

        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
        prob_dict = {cls: float(p) for cls, p in zip(self.class_names, probs)}
        best_idx = int(torch.argmax(logits, dim=1).item())
        best_cls = self.class_names[best_idx]
        best_prob = probs[best_idx]

        self.pred_cls_var.set(f"预测类别：{CN_MAP[best_cls]}")
        self.pred_prob_var.set(f"最高预测概率：{best_prob * 100:.2f}%")
        for cls in CLASS_NAMES:
            p = prob_dict.get(cls, 0.0) * 100.0
            self.prob_bars[cls]["value"] = p
            self.prob_labels[cls].set(f"{p:.2f}%")

        self.log(
            f"识别完成：{path.name} → {CN_MAP[best_cls]}（置信度 {best_prob * 100:.2f}%）"
        )
        return best_cls, best_prob, prob_dict


def main() -> None:
    root = tk.Tk()
    TrashClassifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
