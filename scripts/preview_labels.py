"""Gambar label di atas frame lalu simpan sebagai kontak-sheet, untuk dicek mata.

Contoh:
    python scripts/preview_labels.py                    # 20 gambar acak
    python scripts/preview_labels.py --video-id V03 -n 12 --seed 1
"""
from __future__ import annotations

import argparse
import random
import sys

import cv2
import numpy as np

from common import CLASS_NAMES, DATASET_DIR, ROOT, list_images, parse_label_file

COLORS = [(0, 165, 255), (0, 200, 0), (255, 120, 0), (0, 0, 230)]  # BGR: motor, car, bus, truck


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--video-id", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cols", type=int, default=4)
    args = ap.parse_args()

    images = list_images(DATASET_DIR / "images")
    if args.video_id:
        images = [p for p in images if p.stem.startswith(f"{args.video_id}_")]
    if not images:
        print("Tidak ada gambar.")
        return 1
    random.Random(args.seed).shuffle(images)
    images = images[:args.n]

    TW, TH = 640, 360
    tiles = []
    for p in images:
        img = cv2.imread(str(p))
        # perkecil dulu, BARU gambar kotak, supaya garis tidak ikut mengecil jadi hampir tak terlihat
        tile = cv2.resize(img, (TW, TH))
        lab = DATASET_DIR / "labels" / f"{p.stem}.txt"
        boxes = parse_label_file(lab)[0] if lab.exists() else []
        for cls, x, y, bw, bh in boxes:
            x1, y1 = int((x - bw / 2) * TW), int((y - bh / 2) * TH)
            x2, y2 = int((x + bw / 2) * TW), int((y + bh / 2) * TH)
            cv2.rectangle(tile, (x1, y1), (x2, y2), COLORS[cls], 2)
        cv2.rectangle(tile, (0, TH - 22), (TW, TH), (0, 0, 0), -1)
        cv2.putText(tile, f"{p.stem}  box={len(boxes)}", (6, TH - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
        tiles.append(tile)
    while len(tiles) % args.cols:
        tiles.append(np.zeros((TH, TW, 3), dtype=np.uint8))
    rows = [np.hstack(tiles[i:i + args.cols]) for i in range(0, len(tiles), args.cols)]
    sheet = np.vstack(rows)
    out_dir = ROOT / "data" / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"preview_{args.video_id or 'all'}_seed{args.seed}.jpg"
    cv2.imwrite(str(out), sheet)
    print(f"Disimpan: {out} ({len(images)} gambar). Buka dan periksa: kendaraan terlewat? kelas salah?")
    return 0


if __name__ == "__main__":
    sys.exit(main())
