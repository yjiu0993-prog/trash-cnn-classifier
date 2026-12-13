"""Prepare TrashNet 3-class subset (paper, plastic, metal) from extracted dataset-resized.zip.
Owner: 万学鸣 (Data Engineering & Preprocessing Pipeline)
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_EXTRACTED = ROOT / "data" / "raw" / "extracted"
TARGET_DIR = ROOT / "data" / "trashnet_3class"
CLASSES = ["paper", "plastic", "metal"]
EXPECTED = {"paper": 594, "plastic": 482, "metal": 410}


def find_source_root(base: Path) -> Path:
    for candidate in [base, base / "dataset-resized"]:
        if all((candidate / c).is_dir() for c in CLASSES):
            return candidate
    for p in base.rglob("paper"):
        if p.is_dir() and (p.parent / "plastic").is_dir() and (p.parent / "metal").is_dir():
            return p.parent
    raise FileNotFoundError(f"Could not locate paper/plastic/metal folders under {base}")


def main() -> None:
    src_root = find_source_root(RAW_EXTRACTED)
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for cls in CLASSES:
        dst = TARGET_DIR / cls
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src_root / cls, dst)
        imgs = [f for f in dst.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        total += len(imgs)
        print(f"Copied {cls}: {len(imgs)} images (expected {EXPECTED[cls]})")
        assert len(imgs) == EXPECTED[cls], f"Count mismatch for {cls}: {len(imgs)} != {EXPECTED[cls]}"
    print(f"Total 3-class TrashNet images ready in {TARGET_DIR}: {total}")


if __name__ == "__main__":
    main()
