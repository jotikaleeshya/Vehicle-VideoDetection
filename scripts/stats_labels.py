"""Ringkasan label per video: jumlah frame, frame tanpa box, total box, box per kelas.

Berguna untuk mengecek apakah ada video yang labelnya hilang/kosong, atau yang memang
jarang berisi kendaraan.

Contoh:
    python scripts/stats_labels.py
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict

from common import CLASS_NAMES, DATASET_DIR, SUMBER_CSV, list_images, parse_label_file, read_sumber


def main() -> int:
    images = list_images(DATASET_DIR / "images")
    sumber, _ = read_sumber(SUMBER_CSV)
    frames: Counter = Counter()
    empty: Counter = Counter()
    nolabel: Counter = Counter()
    boxes: dict[str, Counter] = defaultdict(Counter)

    for img in images:
        vid = img.stem.split("_")[0]
        frames[vid] += 1
        lab = DATASET_DIR / "labels" / f"{img.stem}.txt"
        if not lab.exists():
            nolabel[vid] += 1
            continue
        bx, _ = parse_label_file(lab)
        if not bx:
            empty[vid] += 1
        for cls, *_ in bx:
            boxes[vid][cls] += 1

    head = f"{'video':<6}{'split':<7}{'frame':>6}{'kosong':>8}{'%kosong':>9}{'tanpa file':>11}{'box':>7}{'box/frm':>9}"
    head += "".join(f"{n[:5]:>8}" for n in CLASS_NAMES)
    print(head)
    for vid in sorted(frames):
        tot = sum(boxes[vid].values())
        split = sumber.get(vid, {}).get("split", "-")
        pct = 100 * empty[vid] / frames[vid]
        row = (f"{vid:<6}{split:<7}{frames[vid]:>6}{empty[vid]:>8}{pct:>8.0f}%{nolabel[vid]:>11}"
               f"{tot:>7}{tot / frames[vid]:>9.1f}")
        row += "".join(f"{boxes[vid][i]:>8}" for i in range(len(CLASS_NAMES)))
        print(row)
    print("\nBaca: 'kosong' = frame yang file labelnya ada tapi tanpa box; 'tanpa file' = belum punya file label.")
    print("Video dengan %kosong sangat tinggi: cek apakah memang sepi/malam, atau labelnya hilang.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
