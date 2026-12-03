"""Tahap 3d - masukkan label hasil koreksi dari ekspor CVAT ke data/dataset/labels/.

Ekspor di CVAT dengan format "Ultralytics YOLO Detection 1.0" (zip). Skrip ini:
  1. MEMERIKSA urutan kelas di data.yaml hasil ekspor. Kalau beda dari kontrak
     (0 motorcycle, 1 car, 2 bus, 3 truck) -> BERHENTI, tidak menulis apa pun.
  2. Mencadangkan label lama ke data/dataset/labels_backup_<waktu>/
  3. Menulis label baru (nama file sama dengan nama gambar).
  4. Untuk video yang ADA di ekspor: frame yang tidak punya file label di ekspor dianggap
     kosong (CVAT tidak menulis file untuk frame tanpa anotasi) -> dibuat file label kosong.
     Video yang TIDAK ada di ekspor TIDAK disentuh sama sekali.

Contoh:
    python scripts/07_import_cvat_labels.py --zip dist/dataset-export.zip --dry-run
    python scripts/07_import_cvat_labels.py --zip dist/dataset-export.zip
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import yaml

from common import CLASS_NAMES, DATASET_DIR, list_images, parse_label_text

LABEL_RE = re.compile(r"(?:^|/)labels/[^/]+/([^/]+)\.txt$")


def names_from_yaml(text: str) -> list[str]:
    data = yaml.safe_load(text) or {}
    names = data.get("names")
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=int)]
    if isinstance(names, list):
        return [str(n) for n in names]
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="zip hasil ekspor CVAT (Ultralytics YOLO Detection 1.0)")
    ap.add_argument("--dry-run", action="store_true", help="hanya periksa dan tampilkan ringkasan")
    args = ap.parse_args()

    zpath = Path(args.zip)
    if not zpath.exists():
        print(f"File tidak ditemukan: {zpath}")
        return 1

    with zipfile.ZipFile(zpath) as z:
        yaml_files = [n for n in z.namelist() if n.endswith("data.yaml")]
        if not yaml_files:
            print("data.yaml tidak ada di zip. Pastikan formatnya 'Ultralytics YOLO Detection 1.0'.")
            return 1
        names = names_from_yaml(z.read(yaml_files[0]).decode("utf-8"))
        if names != CLASS_NAMES:
            print("[X] URUTAN/NAMA KELAS DI EKSPOR BERBEDA DARI KONTRAK. Tidak ada yang ditulis.")
            print(f"    Ekspor CVAT : {names}")
            print(f"    Kontrak     : {CLASS_NAMES}")
            print("    Perbaiki urutan label di project CVAT (motorcycle, car, bus, truck), lalu ekspor ulang.")
            return 1

        entries = {}
        for n in z.namelist():
            m = LABEL_RE.search(n)
            if m:
                entries[m.group(1)] = n

        images = {p.stem: p for p in list_images(DATASET_DIR / "images")}
        unknown = sorted(set(entries) - set(images))
        todo = {stem: n for stem, n in entries.items() if stem in images}
        videos_in_export = sorted({stem.split("_")[0] for stem in todo})
        # Hanya frame dari video yang ada di ekspor yang boleh dikosongkan.
        will_empty = sorted(stem for stem in set(images) - set(todo)
                            if stem.split("_")[0] in videos_in_export)
        untouched_videos = sorted({stem.split("_")[0] for stem in images} - set(videos_in_export))

        # validasi isi label sebelum menulis
        problems = []
        parsed = {}
        for stem, n in todo.items():
            text = z.read(n).decode("utf-8")
            boxes, probs = parse_label_text(text, f"{stem}.txt")
            problems += probs
            parsed[stem] = text
        if problems:
            print(f"[X] {len(problems)} masalah format label di ekspor (contoh):")
            for p in problems[:5]:
                print("   ", p)
            print("    Tidak ada yang ditulis.")
            return 1

        n_boxes = sum(1 for t in parsed.values() for ln in t.splitlines() if ln.strip())
        print(f"Kelas cocok dengan kontrak. Label di ekspor: {len(todo)} gambar, {n_boxes} box.")
        print(f"Video di ekspor: {videos_in_export}")
        print(f"Frame dari video itu yang tidak ada di ekspor (akan dibuat kosong): {len(will_empty)}")
        if untouched_videos:
            print(f"Video yang TIDAK disentuh (tidak ada di ekspor): {untouched_videos}")
        if unknown:
            print(f"[!] {len(unknown)} label di ekspor tidak punya gambar di dataset (diabaikan), contoh: {unknown[:3]}")
        if args.dry_run:
            print("Dry-run: tidak ada file yang diubah.")
            return 0

        labels_dir = DATASET_DIR / "labels"
        backup = DATASET_DIR / f"labels_backup_{datetime.now():%Y%m%d_%H%M%S}"
        if labels_dir.exists():
            shutil.copytree(labels_dir, backup)
            print(f"Label lama dicadangkan ke {backup}")
        labels_dir.mkdir(exist_ok=True)
        for stem, text in parsed.items():
            (labels_dir / f"{stem}.txt").write_text(text if text.endswith("\n") or not text else text + "\n",
                                                    encoding="utf-8")
        for stem in will_empty:
            (labels_dir / f"{stem}.txt").write_text("", encoding="utf-8")

    print(f"Selesai: {len(todo)} label ditulis, {len(will_empty)} label kosong dibuat.")
    print("Berikutnya: python scripts/preview_labels.py lalu python scripts/04_check_dataset.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
