"""Tahap 4a - validasi dataset sebelum dikirim ke Clarence.

Memeriksa: pola nama file, label ada dan valid, kelas 0-3, koordinat ternormalisasi,
setiap video terdaftar di sumber_video.csv dengan SATU split, ringkasan per split/kelas.

Contoh:
    python scripts/04_check_dataset.py
    python scripts/04_check_dataset.py --final      # wajib ada train, val, DAN test
"""
from __future__ import annotations

import argparse
import sys

from common import DATASET_DIR, SUMBER_CSV, print_report, validate_dataset


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DATASET_DIR))
    ap.add_argument("--sumber", default=str(SUMBER_CSV))
    ap.add_argument("--min-train-per-class", type=int, default=100,
                    help="ambang peringatan lunak jumlah box per kelas di train")
    ap.add_argument("--final", action="store_true", help="mode final: ketiadaan val/test dianggap error")
    args = ap.parse_args()

    from pathlib import Path
    result = validate_dataset(Path(args.dataset), Path(args.sumber),
                              min_train_per_class=args.min_train_per_class,
                              require_all_splits=args.final)
    print_report(result)
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
