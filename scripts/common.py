"""Konstanta dan fungsi bersama untuk toolkit data lokal (bagian Jotika).

Kontrak dengan Clarence (lihat keputusan_proyek.md di Google Drive bersama):
- Kelas final, urutan = ID: 0 motorcycle, 1 car, 2 bus, 3 truck
- Nama file: <ID_VIDEO>_<NOMOR_FRAME_6_DIGIT>.jpg, contoh V03_000125.jpg
- Pecah per video: satu video hanya boleh berada di satu split (train/val/test)
"""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "dataset"
SUMBER_CSV = ROOT / "data" / "sumber_video.csv"
DIST_DIR = ROOT / "dist"

REQUIRED_ULTRALYTICS = "8.4.218"

CLASS_NAMES = ["motorcycle", "car", "bus", "truck"]
# ID kelas COCO -> ID kelas final (bicycle, person, dll. sengaja tidak dipetakan)
COCO_TO_FINAL = {3: 0, 2: 1, 5: 2, 7: 3}

VALID_SPLITS = ("train", "val", "test")
TARGET_VIDEOS = {"train": 6, "val": 2, "test": 2}  # patokan kasar, bukan aturan baku
IMG_EXTS = {".jpg", ".jpeg", ".png"}
VIDEO_ID_RE = re.compile(r"^V\d{2,}$")
NAME_RE = re.compile(r"^(V\d{2,})_(\d{6})$")
SUMBER_COLUMNS = [
    "video_id", "link", "kanal", "lisensi", "split",
    "judul", "lokasi", "kondisi", "tanggal_akses",
]


def write_data_yaml(path: Path) -> None:
    lines = [
        "# Kelas final (kontrak dengan Clarence). Urutan = ID. JANGAN diubah.",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    lines += [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    lines += [
        "# Pembagian train/val/test ditentukan oleh split_manifest.csv (per video),",
        "# bukan oleh folder. Clarence yang menyusun split final saat menggabungkan data.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_sumber(path: Path = SUMBER_CSV):
    """Baca sumber_video.csv. Return (dict video_id -> row, daftar error)."""
    rows: dict[str, dict] = {}
    errors: list[str] = []
    if not path.exists():
        return rows, [f"File tidak ditemukan: {path}"]
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in ("video_id", "link", "kanal", "lisensi", "split")
                   if c not in (reader.fieldnames or [])]
        if missing:
            return rows, [f"Kolom wajib tidak ada di {path.name}: {missing}"]
        for n, row in enumerate(reader, start=2):
            vid = (row.get("video_id") or "").strip()
            if not vid:
                continue
            row = {k: (v or "").strip() for k, v in row.items() if k}
            if not VIDEO_ID_RE.match(vid):
                errors.append(f"{path.name} baris {n}: video_id '{vid}' harus berformat V01, V02, ...")
            if vid in rows:
                errors.append(f"{path.name} baris {n}: video_id '{vid}' muncul lebih dari sekali "
                              "(satu video hanya boleh di satu split)")
            if row.get("split") not in VALID_SPLITS:
                errors.append(f"{path.name} baris {n}: split '{row.get('split')}' untuk {vid} "
                              f"harus salah satu dari {VALID_SPLITS}")
            rows[vid] = row
    return rows, errors


def list_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS)


def parse_label_file(path: Path):
    """Return (boxes, problems). boxes = list (cls, x, y, w, h)."""
    return parse_label_text(path.read_text(encoding="utf-8"), path.name)


def parse_label_text(text: str, name: str = "label"):
    """Sama seperti parse_label_file tapi dari teks."""
    boxes, problems = [], []
    text = text.strip()
    if not text:
        return boxes, problems
    path = Path(name)
    for n, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            problems.append(f"{path.name}:{n} harus 5 kolom (kelas x y w h), ditemukan {len(parts)}")
            continue
        try:
            cls = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            problems.append(f"{path.name}:{n} nilai tidak valid: '{line}'")
            continue
        if not 0 <= cls < len(CLASS_NAMES):
            problems.append(f"{path.name}:{n} ID kelas {cls} di luar 0..{len(CLASS_NAMES) - 1}")
            continue
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            problems.append(f"{path.name}:{n} koordinat harus ternormalisasi (0..1): '{line}'")
            continue
        boxes.append((cls, x, y, w, h))
    return boxes, problems


def validate_dataset(dataset_dir: Path = DATASET_DIR, sumber_csv: Path = SUMBER_CSV,
                     min_train_per_class: int = 100, require_all_splits: bool = False):
    """Cek dataset. Return dict(errors, warnings, stats, video_split)."""
    errors: list[str] = []
    warnings: list[str] = []
    images_dir, labels_dir = dataset_dir / "images", dataset_dir / "labels"

    sumber, sumber_errors = read_sumber(sumber_csv)
    errors += sumber_errors
    images = list_images(images_dir)
    missing_labels: list[str] = []
    if not images:
        errors.append(f"Tidak ada gambar di {images_dir}")

    stats = {s: {"images": 0, "empty": 0, "videos": set(), "boxes": Counter(), "tiny": 0}
             for s in VALID_SPLITS}
    frames_per_video: Counter = Counter()
    video_split: dict[str, str] = {}
    image_stems = set()

    for img in images:
        m = NAME_RE.match(img.stem)
        if not m:
            errors.append(f"Nama file tidak sesuai pola V03_000125.jpg: {img.name}")
            continue
        vid = m.group(1)
        image_stems.add(img.stem)
        frames_per_video[vid] += 1
        if vid not in sumber:
            errors.append(f"Video {vid} (file {img.name}) tidak terdaftar di {sumber_csv.name}")
            continue
        split = sumber[vid].get("split")
        if split not in VALID_SPLITS:
            continue  # sudah dilaporkan di read_sumber
        video_split[vid] = split
        st = stats[split]
        st["images"] += 1
        st["videos"].add(vid)

        label = labels_dir / f"{img.stem}.txt"
        if not label.exists():
            missing_labels.append(img.name)
            continue
        boxes, problems = parse_label_file(label)
        errors += problems[:5]
        if len(problems) > 5:
            errors.append(f"{label.name}: ... dan {len(problems) - 5} masalah lain")
        if not boxes:
            st["empty"] += 1
        for cls, _x, _y, w, h in boxes:
            st["boxes"][cls] += 1
            if w * h < 1e-4:
                st["tiny"] += 1

    if missing_labels:
        shown = ", ".join(missing_labels[:5])
        more = f" ... dan {len(missing_labels) - 5} lainnya" if len(missing_labels) > 5 else ""
        errors.append(f"{len(missing_labels)} gambar belum punya file label: {shown}{more} "
                      "(untuk frame tanpa kendaraan, buat file .txt kosong)")

    if labels_dir.exists():
        for lab in sorted(labels_dir.glob("*.txt")):
            if lab.stem not in image_stems and lab.name != "classes.txt":
                warnings.append(f"Label tanpa gambar: {lab.name}")

    for vid, row in sumber.items():
        if vid not in frames_per_video:
            warnings.append(f"{vid} ada di {sumber_csv.name} tapi belum punya frame")
        if not row.get("lisensi"):
            warnings.append(f"{vid}: kolom lisensi kosong (isi 'CC BY' atau 'standar YouTube', dll.)")

    n_videos = len(video_split)
    if n_videos < 8:
        warnings.append(f"Baru {n_videos} video berframe (target sekitar 8-10). "
                        "Dengan video sedikit, hasil evaluasi tidak bisa dipercaya.")
    for split in VALID_SPLITS:
        got = len(stats[split]["videos"])
        if got == 0:
            msg = f"Belum ada video untuk split '{split}'"
            (errors if require_all_splits else warnings).append(msg)
        elif got < TARGET_VIDEOS[split] and split != "train":
            warnings.append(f"Split '{split}' baru {got} video (target sekitar {TARGET_VIDEOS[split]}).")
    for cls, name in enumerate(CLASS_NAMES):
        n_train = stats["train"]["boxes"][cls]
        if stats["train"]["images"] and n_train < min_train_per_class:
            warnings.append(f"Kelas '{name}' di train hanya {n_train} box (< {min_train_per_class}). "
                            "Pertimbangkan video yang lebih banyak mengandung kelas ini.")
        for split in ("val", "test"):
            if stats[split]["images"] and stats[split]["boxes"][cls] == 0:
                warnings.append(f"Kelas '{name}' tidak muncul sama sekali di split '{split}'.")
    for split in VALID_SPLITS:
        if stats[split]["tiny"]:
            warnings.append(f"Split '{split}': {stats[split]['tiny']} box sangat kecil "
                            "(area < 0,01% frame). Pastikan jenisnya memang jelas, sesuai aturan anotasi.")

    return {"errors": errors, "warnings": warnings, "stats": stats,
            "video_split": video_split, "frames_per_video": frames_per_video}


def print_report(result: dict) -> None:
    stats = result["stats"]
    print("\n=== RINGKASAN DATASET ===")
    header = f"{'split':<7}{'video':>6}{'gambar':>8}{'kosong':>8}" + "".join(
        f"{n:>12}" for n in CLASS_NAMES)
    print(header)
    for split in VALID_SPLITS:
        s = stats[split]
        row = f"{split:<7}{len(s['videos']):>6}{s['images']:>8}{s['empty']:>8}" + "".join(
            f"{s['boxes'][i]:>12}" for i in range(len(CLASS_NAMES)))
        print(row)
    print("\nFrame per video:", dict(sorted(result["frames_per_video"].items())))
    if result["warnings"]:
        print(f"\n--- PERINGATAN ({len(result['warnings'])}) ---")
        for w in result["warnings"]:
            print(" !", w)
    if result["errors"]:
        print(f"\n--- ERROR ({len(result['errors'])}) ---")
        for e in result["errors"]:
            print(" x", e)
    else:
        print("\nTidak ada error.")
