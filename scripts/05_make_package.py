"""Tahap 4b - buat paket serah-terima untuk Clarence di folder dist/.

Keluaran:
    dist/local_dataset.zip     -> images/, labels/ (format YOLO), data.yaml
    dist/split_manifest.csv    -> kolom video_id,split
    dist/sumber_video.csv      -> link, kanal, lisensi, split (untuk laporan)

Paket HANYA dibuat kalau validasi lolos tanpa error (mode final).

Contoh:
    python scripts/05_make_package.py
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import zipfile
from pathlib import Path

from common import (DATASET_DIR, DIST_DIR, SUMBER_CSV, VALID_SPLITS, list_images,
                    print_report, validate_dataset, write_data_yaml)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="tetap buat paket walau ada error (tidak disarankan)")
    args = ap.parse_args()

    result = validate_dataset(DATASET_DIR, SUMBER_CSV, require_all_splits=True)
    print_report(result)
    if result["errors"] and not args.force:
        print("\nPaket TIDAK dibuat karena masih ada error. Perbaiki dulu.")
        return 1

    DIST_DIR.mkdir(exist_ok=True)
    video_split = result["video_split"]

    # split_manifest.csv: hanya video yang punya frame
    manifest = DIST_DIR / "split_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "split"])
        for vid in sorted(video_split):
            w.writerow([vid, video_split[vid]])

    # salinan sumber_video.csv untuk laporan
    shutil.copyfile(SUMBER_CSV, DIST_DIR / "sumber_video.csv")

    # data.yaml bersih
    yaml_tmp = DIST_DIR / "data.yaml"
    write_data_yaml(yaml_tmp)

    zip_path = DIST_DIR / "local_dataset.zip"
    n_img = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:  # JPG sudah terkompresi
        for img in list_images(DATASET_DIR / "images"):
            if img.stem.split("_")[0] not in video_split:
                continue
            z.write(img, f"images/{img.name}")
            label = DATASET_DIR / "labels" / f"{img.stem}.txt"
            z.write(label, f"labels/{label.name}")
            n_img += 1
        z.write(yaml_tmp, "data.yaml")
    yaml_tmp.unlink()

    size_mb = zip_path.stat().st_size / 1e6
    print(f"\nPaket siap di {DIST_DIR}:")
    print(f"  local_dataset.zip  ({n_img} gambar, {size_mb:.1f} MB)")
    print("  split_manifest.csv")
    print("  sumber_video.csv")
    print("Upload ketiganya ke folder Google Drive bersama, lalu kabari Clarence (OPER 1).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
