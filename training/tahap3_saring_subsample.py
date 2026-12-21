"""
Tahap 3 - Opsi (c) + saring: buang gambar UA-DETRAC yang ada motor/sepeda tak berlabel,
lalu ambil sebagian (sub-sampling) secara merata per video. (Clarence)
Semua gambar bersih yang berisi truck SELALU diikutkan (truck langka di UA-DETRAC).

Prasyarat:
    python tahap3_cek_motor_detrac.py --conf 0.25     # bikin ulang coco_cek_motor.csv dengan ambang ketat

Jalankan:
    python tahap3_saring_subsample.py                 # default 4000 gambar
    python tahap3_saring_subsample.py --target 3000 --overwrite

Input  : data/ua_detrac_yolo/ (hasil Tahap 2) + coco_cek_motor.csv + manifest_detrac.csv
Output : data/ua_detrac_subset/{images,labels}/train   <- ini yang dipakai di Tahap 4
         data/ua_detrac_subset/statistik_subset.txt     <- tempel ke chat
         data/ua_detrac_subset/daftar_subset.csv
Hasil konversi lengkap (data/ua_detrac_yolo) TIDAK diubah.
"""
import argparse
import csv
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

KELAS = ["motorcycle", "car", "bus", "truck"]
ROOT = Path(__file__).resolve().parent


def ambil_merata(items, k):
    """Ambil k item tersebar merata sepanjang video (bukan acak) supaya frame tidak berdempetan."""
    if k >= len(items):
        return list(items)
    if k <= 0:
        return []
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


def bagi_kuota(jumlah_bersih: dict, target: int) -> dict:
    """Kuota per video sama rata; sisa dari video yang kekurangan dibagi ke video lain."""
    kuota = {v: 0 for v in jumlah_bersih}
    sisa_target = target
    aktif = {v for v, n in jumlah_bersih.items() if n > 0}
    while sisa_target > 0 and aktif:
        jatah = max(1, sisa_target // len(aktif))
        for v in sorted(aktif):
            tambah = min(jatah, jumlah_bersih[v] - kuota[v], sisa_target)
            kuota[v] += tambah
            sisa_target -= tambah
            if sisa_target == 0:
                break
        aktif = {v for v in aktif if kuota[v] < jumlah_bersih[v]}
    return kuota


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "ua_detrac_yolo"))
    ap.add_argument("--out", default=str(ROOT / "data" / "ua_detrac_subset"))
    ap.add_argument("--target", type=int, default=4000, help="jumlah gambar UA-DETRAC yang dipakai")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    cek_csv = src / "coco_cek_motor.csv"
    man_csv = src / "manifest_detrac.csv"
    for p in (cek_csv, man_csv):
        if not p.exists():
            sys.exit(f"[GAGAL] {p} tidak ada. Jalankan Tahap 2 dan tahap3_cek_motor_detrac.py dulu.")

    # Info ambang conf yang dipakai saat cek
    ringkas = src / "_cek_motor" / "ringkasan.txt"
    if ringkas.exists():
        m = re.search(r"conf >= ([\d.]+)", ringkas.read_text(encoding="utf-8"))
        if m:
            conf = float(m.group(1))
            print(f"coco_cek_motor.csv dibuat dengan conf >= {conf}")
            if conf > 0.25:
                print("[PERINGATAN] Disarankan conf 0.25: python tahap3_cek_motor_detrac.py --conf 0.25")

    cuaca = {}
    with open(man_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cuaca[r["image"]] = r["weather"] or "-"

    per_video = defaultdict(list)
    dibuang = 0
    with open(cek_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["n_motorcycle"]) > 0 or int(r["n_bicycle"]) > 0:
                dibuang += 1
                continue
            per_video[r["video_id"]].append(r["image"])
    for v in per_video:
        per_video[v].sort()  # nama berakhir nomor frame -> urut waktu

    total_bersih = sum(len(x) for x in per_video.values())
    if total_bersih == 0:
        sys.exit("[GAGAL] Tidak ada gambar bersih.")

    # Truck langka di UA-DETRAC -> semua gambar bersih yang berisi truck selalu diikutkan
    def ada_truck(name):
        p = src / "labels" / "train" / f"{Path(name).stem}.txt"
        return any(l.split()[0] == "3" for l in p.read_text(encoding="utf-8").splitlines() if l.strip())

    wajib = {v: [n for n in x if ada_truck(n)] for v, x in per_video.items()}
    n_wajib = sum(len(x) for x in wajib.values())
    sisa = {v: [n for n in x if not ada_truck(n)] for v, x in per_video.items()}
    target = min(args.target, total_bersih)
    kuota = bagi_kuota({v: len(x) for v, x in sisa.items()}, max(0, target - n_wajib))

    out_img, out_lbl = out / "images" / "train", out / "labels" / "train"
    if any(out_img.glob("*.jpg")) and not args.overwrite:
        sys.exit(f"[STOP] {out_img} sudah berisi gambar. Tambahkan --overwrite untuk mengulang.")
    shutil.rmtree(out_img, ignore_errors=True)
    shutil.rmtree(out_lbl, ignore_errors=True)
    out_img.mkdir(parents=True)
    out_lbl.mkdir(parents=True)

    stat_kelas, stat_cuaca, stat_video = Counter(), Counter(), Counter()
    terpilih = []
    for v in sorted(per_video):
        for name in sorted(wajib[v] + ambil_merata(sisa[v], kuota[v])):
            stem = Path(name).stem
            shutil.copy2(src / "images" / "train" / name, out_img / name)
            lbl_src = src / "labels" / "train" / f"{stem}.txt"
            shutil.copy2(lbl_src, out_lbl / f"{stem}.txt")
            for line in lbl_src.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    stat_kelas[int(line.split()[0])] += 1
            stat_cuaca[cuaca.get(name, "-")] += 1
            stat_video[v] += 1
            terpilih.append((name, v, cuaca.get(name, "-")))

    with open(out / "daftar_subset.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "video_id", "weather"])
        wr.writerows(terpilih)

    n_label = sum(stat_kelas.values())
    teks = [
        "=== SUBSET UA-DETRAC (opsi c + saring) ===",
        f"Gambar hasil konversi Tahap 2     : {total_bersih + dibuang}",
        f"Dibuang (ada motor/sepeda COCO)   : {dibuang}",
        f"Gambar bersih                     : {total_bersih}",
        f"Target sub-sampling               : {args.target}",
        f"  (termasuk semua gambar berisi truck: {n_wajib})",
        f"Gambar TERPILIH                   : {len(terpilih)} dari {len(stat_video)} video",
        f"Per video                         : min {min(stat_video.values())}, maks {max(stat_video.values())}",
        "Label per kelas:",
        *(f"  {i}: {k:<11} {stat_kelas[i]:>7}  ({stat_kelas[i] / max(n_label, 1):.1%})"
          for i, k in enumerate(KELAS)),
        "Gambar per cuaca:",
        *(f"  {c:<8} {n}" for c, n in stat_cuaca.most_common()),
    ]
    teks_str = "\n".join(teks)
    print("\n" + teks_str)
    (out / "statistik_subset.txt").write_text(teks_str + "\n", encoding="utf-8")
    print(f"\n[OK] Subset tersimpan di {out}")


if __name__ == "__main__":
    main()
