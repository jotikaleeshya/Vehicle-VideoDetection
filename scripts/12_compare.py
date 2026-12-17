"""Tahap 8 - bandingkan hitungan SISTEM vs hitung MANUAL untuk satu video.

Contoh:
    python scripts/12_compare.py --video-id V03

Membaca:
    data/results/<VIDEO_ID>/events.csv       (dari 10_count.py; hanya kejadian di dalam jendela waktu
                                              yang tercatat di windows.csv, jadi jendela hitung manual
                                              boleh lebih pendek dari yang dijalankan sistem)
    data/results/<VIDEO_ID>/summary.csv      (cadangan kalau jendela tidak tercatat)
    data/ground_truth/<VIDEO_ID>_manual.csv  (isianmu, dibuat 11_make_gt_template.py)
Menulis:
    data/results/<VIDEO_ID>/comparison.csv

Kriteria LOLOS (per baris): selisih persen <= 15%, atau selisih absolut <= 3 kendaraan
kalau hitungan manual < 20. Ubah dengan --tol-pct dan --tol-abs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict

from common import CLASS_NAMES, ROOT


def read_counts(path, skip_total=True):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if skip_total and r["garis"] == "SEMUA":
                continue
            out[(r["garis"], r["arah"])] = [int(float(r[c] or 0)) for c in CLASS_NAMES]
    return out


def read_events(path, w0, w1):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = float(r["detik"])
            if not (w0 <= t <= w1) or r["kelas"] not in CLASS_NAMES:
                continue
            v = out.setdefault((r["garis"], r["arah"]), [0] * len(CLASS_NAMES))
            v[CLASS_NAMES.index(r["kelas"])] += 1
    return out


def judge(sys_n: int, man_n: int, tol_pct: float, tol_abs: int, small: int):
    diff = sys_n - man_n
    ad = abs(diff)
    pct = (ad / man_n * 100) if man_n else (0.0 if ad == 0 else None)
    ok = (pct is not None and pct <= tol_pct) or (man_n < small and ad <= tol_abs)
    return diff, pct, ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video-id", required=True)
    ap.add_argument("--gt-suffix", default="", help="pakai hitungan manual <VID>_manual<suffix>.csv, mis. _v2")
    ap.add_argument("--results-name", default=None, help="nama folder di data/results (default = video-id), mis. V03_baseline")
    ap.add_argument("--tol-pct", type=float, default=15.0)
    ap.add_argument("--tol-abs", type=int, default=3)
    ap.add_argument("--small", type=int, default=20, help="di bawah jumlah ini, selisih absolut juga boleh dipakai")
    args = ap.parse_args()

    rdir = ROOT / "data" / "results" / (args.results_name or args.video_id)
    sp, mp = rdir / "summary.csv", ROOT / "data" / "ground_truth" / f"{args.video_id}_manual{args.gt_suffix}.csv"
    for p in (sp, mp):
        if not p.exists():
            raise SystemExit(f"File tidak ada: {p}")
    manual = read_counts(mp)
    win = None
    win_p = ROOT / "data" / "ground_truth" / "windows.csv"
    if win_p.exists():
        with open(win_p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["video_id"] == args.video_id:
                    win = (float(r["start_sec"]), float(r["end_sec"]))
    ep = rdir / "events.csv"
    if win and ep.exists():
        system = read_events(ep, *win)
        print(f"Sistem: kejadian di jendela {win[0]:g}-{win[1]:g} detik (dari events.csv)")
    else:
        system = read_counts(sp)
        print("Sistem: seluruh hasil summary.csv (jendela manual tidak tercatat di windows.csv)")
    meta_p = rdir / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        run_end = meta["end_sec"] or float("inf")
        if win and (win[0] < meta["start_sec"] - 1 or win[1] > run_end + 1):
            print(f"PERINGATAN: jendela manual {win[0]:g}-{win[1]:g} melebihi yang diproses sistem "
                  f"({meta['start_sec']:g}-{meta['end_sec']:g}). Hitungan sistem pasti kurang.")
        print(f"Pengaturan: model={meta['model']} conf={meta['conf']} imgsz={meta['imgsz']} "
              f"stride={meta['vid_stride']} iou={meta.get('iou', '-')} agnostic={meta.get('agnostic_nms', '-')}\n")
    for k in manual:
        system.setdefault(k, [0] * len(CLASS_NAMES))

    miss = set(manual) ^ set(system)
    if miss:
        print(f"PERINGATAN: garis/arah tidak cocok antara sistem dan manual: {sorted(miss)}\n")

    rows = []
    tot_sys, tot_man = defaultdict(int), defaultdict(int)
    for key in sorted(set(system) | set(manual)):
        s_vals = system.get(key, [0] * len(CLASS_NAMES))
        m_vals = manual.get(key, [0] * len(CLASS_NAMES))
        for ci, cname in enumerate(CLASS_NAMES):
            tot_sys[cname] += s_vals[ci]
            tot_man[cname] += m_vals[ci]
            if s_vals[ci] == 0 and m_vals[ci] == 0:
                continue
            d, pct, ok = judge(s_vals[ci], m_vals[ci], args.tol_pct, args.tol_abs, args.small)
            rows.append([args.video_id, key[0], key[1], cname, m_vals[ci], s_vals[ci], d,
                         "" if pct is None else f"{pct:.0f}", "LOLOS" if ok else "TIDAK"])

    print("== Per KELAS (jumlah seluruh garis dan arah) ==")
    print(f"{'kelas':<12}{'manual':>8}{'sistem':>8}{'selisih':>9}{'persen':>8}  hasil")
    sum_rows = []
    for c in CLASS_NAMES:
        d, pct, ok = judge(tot_sys[c], tot_man[c], args.tol_pct, args.tol_abs, args.small)
        ptxt = "-" if pct is None else f"{pct:.0f}%"
        print(f"{c:<12}{tot_man[c]:>8}{tot_sys[c]:>8}{d:>+9}{ptxt:>8}  {'LOLOS' if ok else 'TIDAK'}")
        sum_rows.append([args.video_id, "SEMUA", "semua", c, tot_man[c], tot_sys[c], d,
                         "" if pct is None else f"{pct:.0f}", "LOLOS" if ok else "TIDAK"])
    print("\n== Per garis x arah x kelas (untuk diagnosis) ==")
    print(f"{'garis':<16}{'arah':<8}{'kelas':<12}{'manual':>7}{'sistem':>8}{'selisih':>9}{'persen':>8}  hasil")
    for r in rows:
        ptxt = "-" if r[7] == "" else f"{r[7]}%"
        print(f"{r[1]:<16}{r[2]:<8}{r[3]:<12}{r[4]:>7}{r[5]:>8}{r[6]:>+9}{ptxt:>8}  {r[8]}")

    out = rdir / f"comparison{args.gt_suffix}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "garis", "arah", "kelas", "manual", "sistem", "selisih", "persen", "hasil"])
        w.writerows(sum_rows + rows)
    print(f"\nDisimpan: {out}")
    print(f"Kriteria: persen <= {args.tol_pct:g}% atau (manual < {args.small} dan selisih <= {args.tol_abs}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
