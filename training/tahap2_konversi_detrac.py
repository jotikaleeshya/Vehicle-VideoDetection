"""
Tahap 2 - Konversi UA-DETRAC (XML) ke format YOLO (Clarence)

Yang dilakukan:
  1. Baca XML anotasi tiap sequence (MVI_xxxxx).
  2. Ambil tiap frame ke-N saja (default N=5) karena frame berurutan hampir identik.
  3. Petakan kelas UA-DETRAC -> kelas kontrak (lihat PETA_KELAS).
  4. Tangani "ignored regions":
       - area itu diisi abu-abu (114) di gambar, supaya kendaraan tak berlabel di sana
         tidak diajarkan sebagai background;
       - box yang >50% luasnya berada di area ignored dibuang.
  5. Simpan gambar + label YOLO ke data/ua_detrac_yolo/{images,labels}/train
     dengan nama berawalan ID video: UAD-MVI20011_00001.jpg
  6. Tulis manifest CSV + statistik per kelas.

Jalankan dari C:\\proyek-kendaraan (venv aktif):
    python tahap2_konversi_detrac.py
    python tahap2_konversi_detrac.py --step 5 --anno-dir "data/raw/ua-detrac/DETRAC-Train-Annotations-XML"
"""
import argparse
import csv
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

KELAS = ["motorcycle", "car", "bus", "truck"]  # KONTRAK, jangan ubah

# Pemetaan kelas UA-DETRAC -> ID kontrak (perlu persetujuan; ubah di sini kalau berubah)
PETA_KELAS = {
    "car": 1,     # car    -> car
    "van": 1,     # van    -> car
    "bus": 2,     # bus    -> bus
    "others": 3,  # others -> truck
}

ROOT = Path(__file__).resolve().parent
ABU = 114              # warna isi area ignored (sama dengan padding YOLO)
BATAS_IGNORED = 0.5    # buang box kalau >50% luasnya di area ignored
JPEG_Q = 95


def cari_anno_dir(raw: Path) -> Path:
    kandidat = [d for d in raw.rglob("*") if d.is_dir()
                and "train" in d.name.lower() and "anno" in d.name.lower()
                and any(d.glob("*.xml"))]
    if len(kandidat) == 1:
        return kandidat[0]
    if not kandidat:
        sys.exit(f"[GAGAL] Folder anotasi train (berisi *.xml) tidak ditemukan di {raw}.\n"
                 "Ekstrak anotasi dulu, atau beri path manual dengan --anno-dir")
    sys.exit("[GAGAL] Ada beberapa folder anotasi, pilih satu dengan --anno-dir:\n  "
             + "\n  ".join(str(k) for k in kandidat))


def index_folder_gambar(raw: Path) -> dict:
    """Peta nama sequence -> folder yang berisi img00001.jpg dst."""
    idx = {}
    for d in raw.rglob("MVI_*"):
        if d.is_dir() and any(d.glob("img*.jpg")):
            idx[d.name] = d
    return idx


def parse_xml(path: Path):
    root = ET.parse(path).getroot()
    seq = root.get("name") or path.stem.split("_v")[0]
    sa = root.find("sequence_attribute")
    cuaca = sa.get("sence_weather", "") if sa is not None else ""

    ignored = []
    for ir in root.iter("ignored_region"):
        for b in ir.iter("box"):
            ignored.append(tuple(float(b.get(k)) for k in ("left", "top", "width", "height")))

    frames = {}
    for fr in root.iter("frame"):
        num = int(fr.get("num"))
        targets = []
        tl = fr.find("target_list")
        if tl is not None:
            for t in tl.findall("target"):
                b, a = t.find("box"), t.find("attribute")
                if b is None or a is None:
                    continue
                box = tuple(float(b.get(k)) for k in ("left", "top", "width", "height"))
                targets.append((a.get("vehicle_type", "").lower(), box))
        frames[num] = targets
    return seq, cuaca, ignored, frames


def proses_frame(job):
    (src, dst_img, dst_lbl, targets, mask, w, h) = job
    stat = Counter()
    baris = []
    for vtype, (l, t, bw, bh) in targets:
        if vtype not in PETA_KELAS:
            stat[f"tidak_dikenal:{vtype}"] += 1
            continue
        x1, y1 = max(0.0, l), max(0.0, t)
        x2, y2 = min(float(w), l + bw), min(float(h), t + bh)
        if x2 - x1 < 2 or y2 - y1 < 2:
            stat["dibuang_terlalu_kecil"] += 1
            continue
        if mask is not None:
            frac = mask[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))].mean() / 255.0
            if frac > BATAS_IGNORED:
                stat["dibuang_di_ignored"] += 1
                continue
        cls = PETA_KELAS[vtype]
        xc, yc = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        baris.append(f"{cls} {xc:.6f} {yc:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        stat[KELAS[cls]] += 1

    if mask is None:
        shutil.copy2(src, dst_img)
    else:
        img = cv2.imread(str(src))
        img[mask > 0] = ABU
        cv2.imwrite(str(dst_img), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])

    dst_lbl.write_text("\n".join(baris) + ("\n" if baris else ""), encoding="utf-8")
    return stat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "ua-detrac"))
    ap.add_argument("--anno-dir", default=None, help="folder berisi XML anotasi TRAIN")
    ap.add_argument("--out", default=str(ROOT / "data" / "ua_detrac_yolo"))
    ap.add_argument("--step", type=int, default=5, help="ambil tiap frame ke-N")
    ap.add_argument("--overwrite", action="store_true", help="hapus hasil konversi lama dulu")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    raw = Path(args.raw)
    anno_dir = Path(args.anno_dir) if args.anno_dir else cari_anno_dir(raw)
    out_img = Path(args.out) / "images" / "train"
    out_lbl = Path(args.out) / "labels" / "train"

    if any(out_img.glob("*.jpg")) and not args.overwrite:
        sys.exit(f"[STOP] {out_img} sudah berisi gambar. Tambahkan --overwrite untuk mengulang.")
    if args.overwrite:
        shutil.rmtree(out_img, ignore_errors=True)
        shutil.rmtree(out_lbl, ignore_errors=True)
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    xmls = sorted(anno_dir.glob("*.xml"))
    idx_img = index_folder_gambar(raw)
    print(f"Anotasi : {anno_dir} ({len(xmls)} file XML)")
    print(f"Gambar  : {len(idx_img)} folder sequence ditemukan di {raw}")
    print(f"Sampling: tiap frame ke-{args.step}\n")
    if not xmls:
        sys.exit("[GAGAL] Tidak ada file XML.")

    total = Counter()
    manifest_rows = []
    hilang = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, xp in enumerate(xmls, 1):
            seq, cuaca, ignored, frames = parse_xml(xp)
            img_dir = idx_img.get(seq)
            if img_dir is None:
                hilang.append(seq)
                continue

            contoh = cv2.imread(str(next(img_dir.glob("img*.jpg"))))
            h, w = contoh.shape[:2]

            mask = None
            if ignored:
                mask = np.zeros((h, w), np.uint8)
                for (l, t, bw, bh) in ignored:
                    x1, y1 = max(0, int(l)), max(0, int(t))
                    x2, y2 = min(w, int(np.ceil(l + bw))), min(h, int(np.ceil(t + bh)))
                    mask[y1:y2, x1:x2] = 255

            vid = "UAD-" + seq.replace("_", "")          # contoh: UAD-MVI20011
            jobs, rows = [], []
            for num in sorted(frames):
                if (num - 1) % args.step:
                    continue
                src = img_dir / f"img{num:05d}.jpg"
                if not src.exists():
                    total["frame_gambar_tidak_ada"] += 1
                    continue
                stem = f"{vid}_{num:05d}"
                jobs.append((src, out_img / f"{stem}.jpg", out_lbl / f"{stem}.txt",
                             frames[num], mask, w, h))
                rows.append([f"{stem}.jpg", vid, seq, num, cuaca, len(ignored)])

            for st in pool.map(proses_frame, jobs):
                total.update(st)
            total["gambar"] += len(jobs)
            manifest_rows += rows
            print(f"[{i:>3}/{len(xmls)}] {seq}: {len(jobs)} frame, cuaca={cuaca or '-'}, "
                  f"ignored_region={len(ignored)}")

    with open(Path(args.out) / "manifest_detrac.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "video_id", "sequence", "frame", "weather", "n_ignored_region"])
        wr.writerows(manifest_rows)

    ringkas = [
        "=== STATISTIK KONVERSI UA-DETRAC ===",
        f"Sequence diproses : {len(xmls) - len(hilang)} / {len(xmls)}",
        f"Total gambar      : {total['gambar']}",
        "Label per kelas   :",
        *(f"  {i}: {k:<11} {total[k]}" for i, k in enumerate(KELAS)),
        f"Box dibuang (area ignored) : {total['dibuang_di_ignored']}",
        f"Box dibuang (terlalu kecil): {total['dibuang_terlalu_kecil']}",
    ]
    lain = {k: v for k, v in total.items() if k.startswith("tidak_dikenal")}
    if lain:
        ringkas.append(f"Tipe kendaraan tak dikenal (dibuang): {lain}")
    if total["frame_gambar_tidak_ada"]:
        ringkas.append(f"Frame di XML tapi gambarnya tidak ada: {total['frame_gambar_tidak_ada']}")
    if hilang:
        ringkas.append(f"[PERINGATAN] Folder gambar tidak ditemukan untuk: {', '.join(hilang)}")
    ringkas.append("Catatan: motorcycle = 0 itu WAJAR (UA-DETRAC tidak punya kelas motor) -> Tahap 3.")

    teks = "\n".join(ringkas)
    print("\n" + teks)
    (Path(args.out) / "statistik_konversi.txt").write_text(teks + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
