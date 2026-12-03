"""Tahap 3e - pindahkan frame yang PERSIS SAMA (isi file identik) dalam satu video.

Frame yang hanya mirip tidak disentuh; hanya yang byte-nya identik (misal video freeze).
Yang dipertahankan: nama file terkecil di tiap kelompok. Sisanya (gambar + label) DIPINDAH ke
data/dataset_duplikat/ (bukan dihapus), jadi bisa dikembalikan.

Jalankan SETELAH semua import CVAT selesai.

Contoh:
    python scripts/08_dedupe_frames.py --dry-run
    python scripts/08_dedupe_frames.py
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from collections import defaultdict

from common import DATASET_DIR, list_images

ROOT = DATASET_DIR.parent / "dataset_duplikat"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="hanya tampilkan, tidak memindahkan")
    args = ap.parse_args()

    groups: dict[tuple[str, str], list] = defaultdict(list)
    for img in sorted(list_images(DATASET_DIR / "images")):
        vid = img.stem.split("_")[0]
        digest = hashlib.md5(img.read_bytes()).hexdigest()
        groups[(vid, digest)].append(img)

    dupes = []
    for (vid, _), files in groups.items():
        if len(files) > 1:
            keep, *rest = sorted(files, key=lambda p: p.name)
            for r in rest:
                dupes.append((vid, keep, r))

    if not dupes:
        print("Tidak ada frame duplikat persis. Tidak ada yang perlu dipindah.")
        return 0

    per_video: dict[str, int] = defaultdict(int)
    for vid, keep, dup in dupes:
        per_video[vid] += 1
        print(f"{dup.name}  (sama dengan {keep.name})")
    print("\nRingkasan duplikat per video:", dict(sorted(per_video.items())))
    print(f"Total dipindah: {len(dupes)} gambar + labelnya")

    if args.dry_run:
        print("\n[dry-run] tidak ada yang dipindah.")
        return 0

    (ROOT / "images").mkdir(parents=True, exist_ok=True)
    (ROOT / "labels").mkdir(parents=True, exist_ok=True)
    for _, _, dup in dupes:
        shutil.move(str(dup), ROOT / "images" / dup.name)
        lab = DATASET_DIR / "labels" / f"{dup.stem}.txt"
        if lab.exists():
            shutil.move(str(lab), ROOT / "labels" / lab.name)
    print(f"\nSelesai. Dipindah ke {ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
