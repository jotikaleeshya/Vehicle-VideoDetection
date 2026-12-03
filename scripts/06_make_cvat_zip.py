"""Tahap 3c - buat paket impor CVAT (format "Ultralytics YOLO Detection 1.0").

Struktur zip (sesuai dokumentasi CVAT):
    data.yaml            path: ./  train: train.txt  names: 0..3
    train.txt            daftar gambar
    images/train/*.jpg
    labels/train/*.txt   draf label dari 03_prelabel.py

Nama subset "train" di sini HANYA kebutuhan format CVAT. Pembagian train/val/test
yang sebenarnya tetap ditentukan data/sumber_video.csv.

Contoh:
    python scripts/06_make_cvat_zip.py                       # semua video
    python scripts/06_make_cvat_zip.py --video-id V01 --video-id V05
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from common import CLASS_NAMES, DATASET_DIR, DIST_DIR, list_images

FREE_LIMIT_MB = 900  # peringatan lunak: paket gratis CVAT Online punya batas ±1 GB (cek halaman harga)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-id", action="append", default=None,
                    help="hanya video ini (boleh diulang). Default: semua")
    ap.add_argument("--out", default=None, help="path zip keluaran (default dist/cvat_import.zip)")
    args = ap.parse_args()

    images = list_images(DATASET_DIR / "images")
    if args.video_id:
        wanted = tuple(f"{v}_" for v in args.video_id)
        images = [p for p in images if p.name.startswith(wanted)]
    if not images:
        print("Tidak ada gambar yang cocok.")
        return 1

    missing = [p.name for p in images if not (DATASET_DIR / "labels" / f"{p.stem}.txt").exists()]
    if missing:
        print(f"{len(missing)} gambar belum punya label draf (contoh: {missing[:3]}).")
        print("Jalankan dulu: python scripts/03_prelabel.py --conf 0.15 --imgsz 1280")
        return 1

    DIST_DIR.mkdir(exist_ok=True)
    out = DIST_DIR / "cvat_import.zip" if not args.out else Path(args.out)

    data_yaml = ["path: ./", "train: train.txt", "names:"]
    data_yaml += [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    train_txt = "\n".join(f"images/train/{p.name}" for p in images) + "\n"

    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        z.writestr("data.yaml", "\n".join(data_yaml) + "\n")
        z.writestr("train.txt", train_txt)
        for p in images:
            z.write(p, f"images/train/{p.name}")
            z.write(DATASET_DIR / "labels" / f"{p.stem}.txt", f"labels/train/{p.stem}.txt")

    mb = out.stat().st_size / 1e6
    print(f"Paket CVAT: {out}  ({len(images)} gambar, {mb:.0f} MB)")
    if mb > FREE_LIMIT_MB:
        print(f"[!] Ukuran > {FREE_LIMIT_MB} MB. Paket gratis CVAT Online punya batas penyimpanan (sekitar 1 GB; "
              "cek halaman harga). Pecah per video dengan --video-id, tapi ingat batas jumlah task.")
    print("Langkah berikutnya: lihat docs/PANDUAN_CVAT.md (impor ke project CVAT).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
