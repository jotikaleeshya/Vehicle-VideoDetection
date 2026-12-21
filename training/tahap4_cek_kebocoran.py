"""
Tahap 4 - Pengecek kebocoran dataset gabungan (Clarence). Jalankan setiap kali data berubah.

    python tahap4_cek_kebocoran.py
    python tahap4_cek_kebocoran.py --dir data\\merged

Yang dicek:
  1. data.yaml: nama & urutan kelas = kontrak
  2. Setiap video hanya ada di SATU split
  3. UA-DETRAC hanya di train; val & test hanya video YouTube (V..)
  4. Tidak ada gambar identik (byte sama) di dua split berbeda
  5. Setiap gambar punya label dan sebaliknya
Hasil akhir: LOLOS / GAGAL
"""
import argparse
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

KELAS = ["motorcycle", "car", "bus", "truck"]
ROOT = Path(__file__).resolve().parent
POLA = re.compile(r"^(V\d+|UAD-MVI\d+)_\d+(__os\d+)?$", re.IGNORECASE)
SPLITS = ("train", "val", "test")


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "merged"))
    args = ap.parse_args()
    base = Path(args.dir)
    gagal, info = [], []

    # 1. data.yaml
    cfg = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    got = list(names) if isinstance(names, list) else [names[k] for k in sorted(names)]
    (info if got == KELAS else gagal).append(f"Kelas data.yaml: {got}")

    # 2-3. video per split
    video_split = defaultdict(set)
    hash_split = defaultdict(set)
    for s in SPLITS:
        imgs = [p for p in (base / "images" / s).glob("*.*")]
        lbl_dir = base / "labels" / s
        stems_lbl = {p.stem for p in lbl_dir.glob("*.txt")}
        stems_img = {p.stem for p in imgs}
        if stems_img - stems_lbl:
            gagal.append(f"{s}: {len(stems_img - stems_lbl)} gambar tanpa label")
        if stems_lbl - stems_img:
            gagal.append(f"{s}: {len(stems_lbl - stems_img)} label tanpa gambar")
        vids = set()
        for p in imgs:
            m = POLA.match(p.stem)
            if not m:
                gagal.append(f"{s}: nama file tidak dikenal {p.name}")
                continue
            v = m.group(1).upper()
            vids.add(v)
            video_split[v].add(s)
            if s != "train" and v.startswith("UAD-"):
                gagal.append(f"UA-DETRAC ({v}) ada di {s}!")
            if "__OS" not in p.stem.upper():  # salinan oversample memang identik, lewati
                hash_split[md5(p)].add(s)
        lokal = sorted(v for v in vids if not v.startswith("UAD-"))
        n_uad = len(vids) - len(lokal)
        info.append(f"{s:<5}: {len(imgs)} gambar | video lokal {lokal}"
                    + (f" | {n_uad} video UA-DETRAC" if n_uad else ""))
        if s != "train" and not imgs:
            gagal.append(f"split {s} kosong")

    for v, ss in sorted(video_split.items()):
        if len(ss) > 1:
            gagal.append(f"KEBOCORAN VIDEO: {v} ada di {sorted(ss)}")

    # 4. gambar identik lintas split
    dup = [ss for ss in hash_split.values() if len(ss) > 1]
    if dup:
        gagal.append(f"{len(dup)} gambar identik muncul di lebih dari satu split")

    print("=== CEK KEBOCORAN DATASET ===")
    for i in info:
        print("  [OK]", i)
    for g in gagal[:30]:
        print("  [X] ", g)
    print("\nHASIL:", "LOLOS" if not gagal else f"GAGAL ({len(gagal)} masalah)")
    sys.exit(0 if not gagal else 1)


if __name__ == "__main__":
    main()
