"""Tahap 6 - buat lembar hitung manual (ground truth) untuk satu video, dari file garisnya.

Nama garis diambil dari data/lines/<VIDEO_ID>.json, jadi pasti sama dengan yang dipakai sistem.

Contoh:
    python scripts/11_make_gt_template.py --video-id V03 --start-sec 0 --end-sec 291
    python scripts/11_make_gt_template.py --video-id V10 --start-sec 600 --end-sec 900

Versi 2 (hitung ulang sebagian, mis. hanya car dan truck), tanpa menyentuh versi pertama:
    python scripts/11_make_gt_template.py --video-id V03 --suffix _v2 --copy-from data/ground_truth/V03_manual.csv --blank car,truck
    -> V03_manual_v2.csv berisi angka versi pertama; kolom car dan truck dikosongkan (0) untuk dihitung ulang.
    --start-sec/--end-sec tidak perlu diisi (jendela tetap sama seperti di windows.csv).

Hasil:
    data/ground_truth/<VIDEO_ID>_manual.csv   -> isi angka hitungan manualmu di sini
    data/ground_truth/windows.csv             -> jendela waktu yang dihitung (dipakai juga untuk sistem)
"""
from __future__ import annotations

import argparse
import csv
import sys

from common import CLASS_NAMES, ROOT
from counting_core import DIRS, load_lines

GT_DIR = ROOT / "data" / "ground_truth"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video-id", required=True)
    ap.add_argument("--start-sec", type=float, default=None)
    ap.add_argument("--end-sec", type=float, default=None)
    ap.add_argument("--suffix", default="", help="akhiran nama file, mis. _v2 -> <VID>_manual_v2.csv (jendela tidak diubah)")
    ap.add_argument("--copy-from", default=None, help="salin angka dari CSV hitungan sebelumnya (nama garis harus sama)")
    ap.add_argument("--blank", default="", help="kelas yang dikosongkan saat --copy-from, dipisah koma, mis. car,truck")
    ap.add_argument("--force", action="store_true", help="timpa lembar yang sudah ada (HATI-HATI, isinya hilang)")
    args = ap.parse_args()

    if not args.suffix:
        if args.start_sec is None or args.end_sec is None:
            raise SystemExit("--start-sec dan --end-sec wajib (kecuali memakai --suffix).")
        if args.end_sec <= args.start_sec:
            raise SystemExit("--end-sec harus lebih besar dari --start-sec")
    blank = [c.strip() for c in args.blank.split(",") if c.strip()]
    for c in blank:
        if c not in CLASS_NAMES:
            raise SystemExit(f"--blank: kelas tidak dikenal '{c}'. Pilihan: {', '.join(CLASS_NAMES)}")
    lines_path = ROOT / "data" / "lines" / f"{args.video_id}.json"
    if not lines_path.exists():
        raise SystemExit(f"Belum ada garis: {lines_path}. Jalankan 09_pick_line.py dulu.")
    lines = load_lines(lines_path)

    GT_DIR.mkdir(parents=True, exist_ok=True)
    out = GT_DIR / f"{args.video_id}_manual{args.suffix}.csv"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} sudah ada (mungkin sudah terisi). Pakai --force kalau memang mau menimpa.")
    prev = {}
    if args.copy_from:
        with open(args.copy_from, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                prev[(r["garis"], r["arah"])] = r
        want = {(ln.name, d) for ln in lines for d in DIRS}
        if set(prev) != want:
            raise SystemExit(f"Nama garis/arah di {args.copy_from} tidak sama dengan file garis.\n"
                             f"  di CSV : {sorted(set(prev))}\n  di JSON: {sorted(want)}\n"
                             "Seragamkan namanya dulu.")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "garis", "arah"] + CLASS_NAMES + ["catatan"])
        for ln in lines:
            for d in DIRS:
                old = prev.get((ln.name, d))
                vals = [0] * len(CLASS_NAMES)
                if old:
                    vals = [0 if c in blank else int(float(old[c] or 0)) for c in CLASS_NAMES]
                w.writerow([args.video_id, ln.name, d] + vals + [""])
    if args.suffix:
        print(f"Lembar dibuat: {out}")
        if blank:
            print(f"Kolom dikosongkan (hitung ulang): {', '.join(blank)}. Kolom lain disalin dari {args.copy_from}.")
        print("Jendela waktu tidak diubah (windows.csv tetap).")
        return 0

    wpath = GT_DIR / "windows.csv"
    rows = []
    if wpath.exists():
        with open(wpath, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.reader(f)][1:]
        rows = [r for r in rows if r and r[0] != args.video_id]
    rows.append([args.video_id, f"{args.start_sec:g}", f"{args.end_sec:g}"])
    with open(wpath, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "start_sec", "end_sec"])
        w.writerows(sorted(rows))

    print(f"Lembar dibuat: {out}")
    print(f"Jendela: {args.video_id} {args.start_sec:g}-{args.end_sec:g} detik "
          f"({(args.end_sec - args.start_sec) / 60:.1f} menit) -> {wpath}")
    print("Baris:", ", ".join(f"{l.name}/{d}" for l in lines for d in DIRS))
    print("Isi angka per kelas (motorcycle/car/bus/truck) di file CSV itu setelah selesai menghitung.")
    print(f"Jalankan sistem di jendela yang SAMA: --start-sec {args.start_sec:g} --end-sec {args.end_sec:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
