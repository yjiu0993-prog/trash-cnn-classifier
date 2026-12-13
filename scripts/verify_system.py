"""Compact assertion-based self-check for data split, CNN shapes, metrics, and GUI exception handling."""
from __future__ import annotations

from pathlib import Path
import tempfile
import tkinter as tk

import torch

from src.dataset import CLASS_NAMES, IMAGE_SIZE, count_split_stats, stratified_split
from src.evaluate import compute_metrics
from src.model import TrashCNN, count_params
from src.app import TrashClassifierApp

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    # 1. Stratified split check (runs when full TrashNet dataset is present)
    data_dir = ROOT / "data" / "trashnet_3class"
    stats = None
    if data_dir.is_dir():
        splits = stratified_split(data_dir, seed=42)
        stats = count_split_stats(splits)
        assert stats["paper"]["total"] == 594
        assert stats["plastic"]["total"] == 482
        assert stats["metal"]["total"] == 410
        assert stats["total"]["total"] == 1486
        assert stats["total"]["train"] + stats["total"]["val"] + stats["total"]["test"] == 1486
    else:
        print("[SKIP] data/trashnet_3class not found; running lightweight checks with samples/.")

    # 2. Model shape & param count check
    model = TrashCNN(num_classes=len(CLASS_NAMES))
    x = torch.randn(4, 3, IMAGE_SIZE, IMAGE_SIZE)
    out = model(x)
    assert out.shape == (4, 3), f"Unexpected output shape: {out.shape}"
    assert count_params(model) == 159523, f"Unexpected param count: {count_params(model)}"

    # 3. Metric zero-division safety check (class 2 never predicted)
    m = compute_metrics([0, 1, 2, 0, 1, 2], [0, 1, 0, 0, 1, 1])
    assert 0.0 <= m["macro_precision"] <= 1.0
    assert 0.0 <= m["macro_f1"] <= 1.0

    # 4. GUI exception handling check (headless non-blocking)
    sample_dir = data_dir / "paper" if data_dir.is_dir() else ROOT / "samples" / "paper"
    sample_img = next(sample_dir.glob("*.jpg"))
    root = tk.Tk()
    root.withdraw()
    try:
        app = TrashClassifierApp(root, auto_load=False)
        # Unloaded model must return None without raising
        assert app.predict_file(sample_img, show_popup=False) is None

        # Load model if trained checkpoint exists, then verify non-image file rejection
        ckpt = ROOT / "checkpoints" / "best_trash_cnn.pth"
        if ckpt.is_file():
            assert app.load_model(ckpt, silent=True)
            with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
                tf.write(b"not an image")
                bad_path = Path(tf.name)
            try:
                assert app.predict_file(bad_path, show_popup=False) is None
            finally:
                bad_path.unlink(missing_ok=True)
            res = app.predict_file(sample_img, show_popup=False)
            assert res is not None and res[0] in CLASS_NAMES and 0.0 <= res[1] <= 1.0
    finally:
        root.destroy()

    print("ALL SELF-CHECKS PASSED!", f"Split stats: {stats}" if stats else "(lightweight mode)")


if __name__ == "__main__":
    main()
