"""Tahap 0 - cek environment Jotika.

Pastikan versi ultralytics sama dengan Clarence (8.4.218), model bisa jalan di CPU,
dan (opsional) ukur kecepatan CPU pada sebuah video.

Contoh:
    python scripts/00_check_env.py
    python scripts/00_check_env.py --video data/videos/V01.mp4 --model yolo26s.pt
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from datetime import datetime

import numpy as np

from common import REQUIRED_ULTRALYTICS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n.pt", help="bobot untuk tes (default yolo26n.pt, kecil)")
    ap.add_argument("--video", default=None, help="opsional: video untuk benchmark fps di CPU")
    ap.add_argument("--frames", type=int, default=30, help="jumlah frame benchmark")
    args = ap.parse_args()

    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    ok = True
    print("=== CEK ENVIRONMENT (Jotika) ===")
    print(f"Tanggal          : {datetime.now():%Y-%m-%d %H:%M}")
    print(f"OS               : {platform.platform()}")
    print(f"Python           : {platform.python_version()}")
    print(f"torch            : {torch.__version__}")
    print(f"CUDA tersedia    : {torch.cuda.is_available()}")
    print(f"ultralytics      : {ultralytics.__version__} (wajib {REQUIRED_ULTRALYTICS})")
    print(f"opencv           : {cv2.__version__}")
    if ultralytics.__version__ != REQUIRED_ULTRALYTICS:
        ok = False
        print(f"\n[X] Versi ultralytics berbeda. Jalankan: pip install ultralytics=={REQUIRED_ULTRALYTICS}")

    model = YOLO(args.model)
    names = model.names
    expected = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    if any(names.get(k) != v for k, v in expected.items()):
        ok = False
        print("[X] Nama kelas COCO tidak sesuai harapan; cek pemetaan COCO_TO_FINAL di scripts/common.py")
    model.predict(np.zeros((480, 640, 3), dtype=np.uint8), device="cpu", verbose=False)
    print(f"Tes inferensi CPU: OK ({args.model})")

    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"[X] Video tidak bisa dibuka: {args.video}")
            return 1
        w, h = int(cap.get(3)), int(cap.get(4))
        frames = []
        while len(frames) < args.frames:
            ok_read, fr = cap.read()
            if not ok_read:
                break
            frames.append(fr)
        cap.release()
        t0 = time.perf_counter()
        for fr in frames:
            model.predict(fr, device="cpu", imgsz=640, verbose=False)
        dt = time.perf_counter() - t0
        print(f"Benchmark        : {len(frames)} frame {w}x{h} dalam {dt:.1f} dtk "
              f"= {len(frames) / dt:.2f} fps (imgsz 640, CPU)")

    print("\n=== UNTUK CLARENCE (tempel ke chat) ===")
    print(f"Jotika: ultralytics {ultralytics.__version__}, torch {torch.__version__}, "
          f"Python {platform.python_version()}, CPU-only")
    print("\nHasil:", "SEMUA OK" if ok else "ADA MASALAH (lihat tanda [X])")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
