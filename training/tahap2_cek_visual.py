"""
Tahap 2 - Verifikasi visual: gambar label YOLO di N gambar acak (Clarence)

    python tahap2_cek_visual.py                       # 20 gambar acak dari UA-DETRAC hasil konversi
    python tahap2_cek_visual.py --n 20 --seed 1
    python tahap2_cek_visual.py --dir data/merged --split val   # dipakai lagi di Tahap 4

Output:
    <dir>/_cek_visual/*.jpg   (gambar satu per satu)
    <dir>/_cek_visual/_grid.jpg (ringkasan 20 gambar dalam satu file)
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

KELAS = ["motorcycle", "car", "bus", "truck"]
WARNA = [(0, 0, 255), (0, 200, 0), (255, 128, 0), (0, 200, 255)]  # BGR: merah, hijau, biru, kuning
ROOT = Path(__file__).resolve().parent


def gambar_label(img_path: Path, lbl_path: Path):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            c, xc, yc, bw, bh = line.split()
            c = int(c)
            x1, y1 = int((float(xc) - float(bw) / 2) * w), int((float(yc) - float(bh) / 2) * h)
            x2, y2 = int((float(xc) + float(bw) / 2) * w), int((float(yc) + float(bh) / 2) * h)
            col = WARNA[c] if 0 <= c < len(WARNA) else (255, 255, 255)
            nama = KELAS[c] if 0 <= c < len(KELAS) else f"ID?{c}"
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, nama, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    cv2.putText(img, img_path.name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "ua_detrac_yolo"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base = Path(args.dir)
    imgs = sorted((base / "images" / args.split).glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"[GAGAL] Tidak ada gambar di {base / 'images' / args.split}")
    random.seed(args.seed)
    pilih = random.sample(imgs, min(args.n, len(imgs)))

    out = base / "_cek_visual"
    out.mkdir(exist_ok=True)
    thumbs = []
    for p in pilih:
        lbl = base / "labels" / args.split / (p.stem + ".txt")
        im = gambar_label(p, lbl)
        cv2.imwrite(str(out / p.name), im)
        thumbs.append(cv2.resize(im, (480, 270)))

    # grid 4 kolom
    while len(thumbs) % 4:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)]
    cv2.imwrite(str(out / "_grid.jpg"), np.vstack(rows))
    print(f"[OK] {len(pilih)} gambar tersimpan di {out}  (buka _grid.jpg untuk ringkasan)")
    print("Warna: merah=motorcycle, hijau=car, biru=bus, kuning=truck; area abu-abu = ignored region")


if __name__ == "__main__":
    main()
