"""
Tahap 1 - Buat struktur folder dataset + data.yaml gabungan, lalu verifikasi (Clarence)

Taruh file ini di folder proyek (C:\\proyek-kendaraan) lalu jalankan (venv aktif):
    python tahap1_struktur.py

Aman dijalankan berulang kali: folder yang sudah ada tidak dihapus,
data.yaml ditulis ulang dengan isi yang sama.
"""
import sys
from pathlib import Path

import yaml

# ======================================================================
# KONTRAK KELAS (harus sama persis dengan file Jotika). JANGAN DIUBAH
# tanpa kesepakatan berdua; mengubah urutan = semua label salah.
# ======================================================================
KELAS = ["motorcycle", "car", "bus", "truck"]

ROOT = Path(__file__).resolve().parent          # C:\proyek-kendaraan
DATA = ROOT / "data"

FOLDERS = [
    # Unduhan mentah UA-DETRAC (zip + XML) -> Tahap 2
    DATA / "raw" / "ua-detrac",
    # Hasil konversi UA-DETRAC ke YOLO (hanya train) -> Tahap 2-3
    DATA / "ua_detrac_yolo" / "images" / "train",
    DATA / "ua_detrac_yolo" / "labels" / "train",
    # Ekstrak local_dataset.zip dari Jotika di sini -> Tahap 4
    DATA / "local",
    # Dataset gabungan final yang dipakai training -> Tahap 4-5
    *(DATA / "merged" / kind / split
      for kind in ("images", "labels")
      for split in ("train", "val", "test")),
    # Catatan keputusan + laporan
    ROOT / "docs",
]


def buat_folder():
    for f in FOLDERS:
        f.mkdir(parents=True, exist_ok=True)
    print(f"[OK] {len(FOLDERS)} folder siap di {DATA}")


def tulis_data_yaml():
    merged = DATA / "merged"
    cfg = {
        "path": merged.as_posix(),       # absolut, pakai '/' supaya aman di Windows
        "train": "images/train",         # UA-DETRAC + video YouTube (train)
        "val": "images/val",             # HANYA video YouTube
        "test": "images/test",           # HANYA video YouTube
        "names": {i: n for i, n in enumerate(KELAS)},
    }
    out = merged / "data.yaml"
    header = (
        "# Dataset gabungan proyek hitung kendaraan\n"
        "# Kelas mengikuti KONTRAK BERSAMA (Clarence & Jotika). Jangan ubah urutan.\n"
        "# Aturan split: per video; UA-DETRAC hanya di train; val/test hanya YouTube.\n"
    )
    with open(out, "w", encoding="utf-8") as f:
        f.write(header)
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    print(f"[OK] data.yaml ditulis: {out}")
    return out


def verifikasi(yaml_path: Path) -> bool:
    ok = True
    with open(yaml_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 1. Kunci wajib
    for k in ("path", "train", "val", "names"):
        if k not in cfg:
            print(f"[GAGAL] kunci '{k}' tidak ada di data.yaml")
            ok = False

    # 2. Nama dan urutan kelas persis sama dengan kontrak
    names = cfg.get("names", {})
    got = [names[i] for i in sorted(names)]
    if got == KELAS and sorted(names) == list(range(len(KELAS))):
        print(f"[OK] Kelas sesuai kontrak: {dict(enumerate(got))}")
    else:
        print(f"[GAGAL] Kelas tidak sesuai kontrak!\n  harus: {KELAS}\n  dapat: {got}")
        ok = False

    # 3. Folder images/labels tiap split ada
    base = Path(cfg["path"])
    for split in ("train", "val", "test"):
        img = base / cfg[split]
        lbl = Path(str(img).replace("images", "labels"))
        if img.is_dir() and lbl.is_dir():
            n = sum(1 for _ in img.glob("*.*"))
            print(f"[OK] split {split:<5}: {img}  ({n} gambar)")
        else:
            print(f"[GAGAL] folder split {split} belum ada: {img} / {lbl}")
            ok = False
    return ok


def main():
    buat_folder()
    yaml_path = tulis_data_yaml()
    print("\n=== VERIFIKASI ===")
    ok = verifikasi(yaml_path)
    print("\nCatatan: folder merged masih kosong itu wajar; isinya baru masuk di Tahap 4.")
    if not ok:
        sys.exit(1)
    print("\nTahap 1 struktur: LOLOS")


if __name__ == "__main__":
    main()
