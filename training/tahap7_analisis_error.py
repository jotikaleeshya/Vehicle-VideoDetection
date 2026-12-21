"""
Tahap 7 - Analisis error detektor di data VAL (bukan test).

Jalankan dari C:\\proyek-kendaraan (venv aktif):
    python tahap7_analisis_error.py

Yang dilakukan:
1. best.pt memprediksi semua gambar val (imgsz 1280, conf 0.25).
2. Tiap box label (GT) dicocokkan dengan prediksi (IoU >= 0.5):
   - benar           : kelas sama
   - <gt>_jadi_<pred>: kelasnya tertukar (misal truck_jadi_car)
   - <gt>_box_meleset: terdeteksi kelas benar, tapi box beda jauh (0.1 <= IoU < 0.5)
   - <gt>_terlewat   : tidak terdeteksi sama sekali
   - salah_deteksi_<pred>: prediksi yang tidak ada label-nya
3. Simpan potongan gambar tiap error + grid per kategori + CSV.
4. Galeri label truck & car dari data TRAIN lokal, untuk cek konsistensi label.

Output: analisis_error\\<nama run>\\
"""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
KELAS = ["motorcycle", "car", "bus", "truck"]
HIJAU, MERAH = (0, 200, 0), (0, 0, 255)
BIN_TINGGI = [(0, 30, "<30px"), (30, 60, "30-60px"), (60, 120, "60-120px"), (120, 10**9, ">120px")]


def baca_label(p, w, h):
    out = []
    if p.exists():
        for line in p.read_text().split("\n"):
            s = line.split()
            if len(s) >= 5:
                c, xc, yc, bw, bh = int(s[0]), *map(float, s[1:5])
                out.append((c, [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def cocokkan(gts, preds, thr):
    """Greedy, tanpa melihat kelas. Return list (gt_idx|None, pred_idx|None)."""
    pasangan = sorted(((iou(g[1], p[1]), i, j) for i, g in enumerate(gts) for j, p in enumerate(preds)),
                      reverse=True)
    pakai_g, pakai_p, hasil = set(), set(), []
    for v, i, j in pasangan:
        if v < thr:
            break
        if i in pakai_g or j in pakai_p:
            continue
        pakai_g.add(i); pakai_p.add(j); hasil.append((i, j))
    # Sisa: label & prediksi KELAS SAMA yang bertumpuk sedikit (0.1 <= IoU < thr)
    # = objeknya terdeteksi, tapi ukuran/posisi box beda jauh dari label.
    sisa = sorted(((v, i, j) for v, i, j in pasangan
                   if 0.1 <= v < thr and gts[i][0] == preds[j][0]), reverse=True)
    for v, i, j in sisa:
        if i in pakai_g or j in pakai_p:
            continue
        pakai_g.add(i); pakai_p.add(j); hasil.append((i, j, "meleset"))
    hasil = [(h[0], h[1], None) if len(h) == 2 else h for h in hasil]
    hasil += [(i, None, None) for i in range(len(gts)) if i not in pakai_g]
    hasil += [(None, j, None) for j in range(len(preds)) if j not in pakai_p]
    return hasil


def potong(img, box, gt=None, pred=None, tinggi=256):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    s = max(bw, bh, 80) * 1.0
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X1, Y1 = int(max(0, cx - s)), int(max(0, cy - s))
    X2, Y2 = int(min(w, cx + s)), int(min(h, cy + s))
    c = img[Y1:Y2, X1:X2].copy()
    for item, warna in ((gt, HIJAU), (pred, MERAH)):
        if item:
            b, teks = item
            p1 = (int(b[0] - X1), int(b[1] - Y1)); p2 = (int(b[2] - X1), int(b[3] - Y1))
            cv2.rectangle(c, p1, p2, warna, 2)
    k = tinggi / max(1, c.shape[0])
    c = cv2.resize(c, (max(1, int(c.shape[1] * k)), tinggi))
    y = 18
    for item, warna in ((gt, HIJAU), (pred, MERAH)):
        if item:
            cv2.putText(c, item[1], (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(c, item[1], (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, warna, 1)
            y += 20
    return c


def grid(crops, kolom=6, ukuran=220):
    if not crops:
        return None
    tiles = []
    for c in crops:
        k = ukuran / max(c.shape[:2])
        c = cv2.resize(c, (max(1, int(c.shape[1] * k)), max(1, int(c.shape[0] * k))))
        t = np.full((ukuran, ukuran, 3), 40, np.uint8)
        t[:c.shape[0], :c.shape[1]] = c
        tiles.append(t)
    while len(tiles) % kolom:
        tiles.append(np.full((ukuran, ukuran, 3), 40, np.uint8))
    rows = [np.hstack(tiles[i:i + kolom]) for i in range(0, len(tiles), kolom)]
    return np.vstack(rows)


def bin_tinggi(px):
    for lo, hi, nm in BIN_TINGGI:
        if lo <= px < hi:
            return nm
    return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="yolo26s_img1280")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--maks", type=int, default=36, help="maks contoh disimpan per kategori")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    best = ROOT / "runs" / "train" / args.run / "weights" / "best.pt"
    data = ROOT / "data" / "merged"
    out = ROOT / "analisis_error" / args.run
    if not best.exists():
        raise SystemExit(f"[GAGAL] {best} tidak ada")
    out.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(best))
    names = [model.names[i] for i in sorted(model.names)]
    if names != KELAS:
        raise SystemExit(f"[GAGAL] Kelas model {names} != kontrak {KELAS}")

    imgs = sorted((data / "images" / "val").glob("*.jpg"))
    print(f"[INFO] Memprediksi {len(imgs)} gambar val ...")
    random.seed(0)
    kat_crops = defaultdict(list)
    kat_count = Counter()
    per_kelas = defaultdict(Counter)                 # gt kelas -> hasil
    per_tinggi = defaultdict(lambda: defaultdict(Counter))  # gt kelas -> bin -> hasil
    per_video = defaultdict(Counter)                 # video -> kategori error
    rows = []

    def satu_per_satu():
        # Satu gambar per panggilan (batch=1). Kalau list dikirim sekaligus,
        # ultralytics memproses semuanya dalam 1 batch -> CUDA out of memory.
        for ip in imgs:
            yield model.predict(source=str(ip), imgsz=args.imgsz, conf=args.conf,
                                device=args.device, batch=1, verbose=False)[0]

    for r in satu_per_satu():
        p = Path(r.path)
        img = r.orig_img
        h, w = img.shape[:2]
        vid = p.stem.split("_")[0]
        gts = baca_label(data / "labels" / "val" / f"{p.stem}.txt", w, h)
        preds = [(int(c), b.tolist(), float(s)) for c, b, s in
                 zip(r.boxes.cls.tolist(), r.boxes.xyxy, r.boxes.conf.tolist())]
        for gi, pj, tanda in cocokkan(gts, preds, args.iou):
            g = gts[gi] if gi is not None else None
            pr = preds[pj] if pj is not None else None
            if tanda == "meleset":
                hasil, kat = "box_meleset", f"{KELAS[g[0]]}_box_meleset"
            elif g and pr:
                hasil = "benar" if g[0] == pr[0] else f"jadi_{KELAS[pr[0]]}"
                kat = None if hasil == "benar" else f"{KELAS[g[0]]}_jadi_{KELAS[pr[0]]}"
            elif g:
                hasil, kat = "terlewat", f"{KELAS[g[0]]}_terlewat"
            else:
                hasil, kat = None, f"salah_deteksi_{KELAS[pr[0]]}"
            box = g[1] if g else pr[1]
            tinggi = box[3] - box[1]
            if g:
                per_kelas[KELAS[g[0]]][hasil] += 1
                per_tinggi[KELAS[g[0]]][bin_tinggi(tinggi)][hasil] += 1
            if kat:
                kat_count[kat] += 1
                per_video[vid][kat] += 1
                rows.append({"gambar": p.name, "video": vid, "kategori": kat,
                             "label": KELAS[g[0]] if g else "-", "prediksi": KELAS[pr[0]] if pr else "-",
                             "conf": f"{pr[2]:.2f}" if pr else "-", "tinggi_px": int(tinggi)})
                lst = kat_crops[kat]
                if len(lst) < args.maks:
                    lst.append((p.name, potong(img, box,
                                               (g[1], f"label: {KELAS[g[0]]}") if g else None,
                                               (pr[1], f"pred: {KELAS[pr[0]]} {pr[2]:.2f}") if pr else None)))

    # ---------- simpan ----------
    with open(out / "daftar_error.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["gambar", "video", "kategori", "label", "prediksi", "conf", "tinggi_px"])
        wr.writeheader(); wr.writerows(rows)
    for kat, lst in kat_crops.items():
        d = out / kat
        d.mkdir(exist_ok=True)
        for i, (nm, c) in enumerate(lst):
            cv2.imwrite(str(d / f"{i:02d}_{Path(nm).stem}.jpg"), c)
        g = grid([c for _, c in lst])
        if g is not None:
            cv2.imwrite(str(out / f"grid_{kat}.jpg"), g)

    # ---------- galeri label train lokal (cek konsistensi) ----------
    gal = defaultdict(list)
    tr = [p for p in sorted((data / "images" / "train").glob("V*.jpg")) if "__os" not in p.stem]
    random.shuffle(tr)
    for p in tr:
        if all(len(gal[k]) >= 36 for k in ("truck", "car", "bus")):
            break
        img = None
        for c, b in baca_label(data / "labels" / "train" / f"{p.stem}.txt", 1, 1):
            k = KELAS[c]
            if k in ("truck", "car", "bus") and len(gal[k]) < 36:
                if img is None:
                    img = cv2.imread(str(p))
                    H, W = img.shape[:2]
                bb = [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
                if bb[3] - bb[1] >= 40 and random.random() < 0.5:
                    gal[k].append(potong(img, bb, (bb, f"label: {k} ({p.stem.split('_')[0]})")))
    for k, lst in gal.items():
        g = grid(lst)
        if g is not None:
            cv2.imwrite(str(out / f"galeri_label_train_{k}.jpg"), g)

    # ---------- ringkasan ----------
    lines = ["=== ANALISIS ERROR (VAL) ===",
             f"Model: {best}", f"conf={args.conf}  IoU cocok={args.iou}  imgsz={args.imgsz}", "",
             "Per kelas label (GT):"]
    for k in KELAS:
        c = per_kelas[k]
        tot = sum(c.values())
        if not tot:
            lines.append(f"  {k:<11} (tidak ada di val)")
            continue
        det = ", ".join(f"{h}={n} ({n / tot:.0%})" for h, n in c.most_common())
        lines.append(f"  {k:<11} total={tot}: {det}")
    lines += ["", "Truck per ukuran (tinggi box di gambar asli):"]
    for _, _, nm in BIN_TINGGI:
        c = per_tinggi["truck"][nm]
        tot = sum(c.values())
        if tot:
            lines.append(f"  {nm:<9} total={tot:<4} " + ", ".join(f"{h}={n}" for h, n in c.most_common()))
    lines += ["", "Kategori error terbanyak:"]
    lines += [f"  {k:<28} {n}" for k, n in kat_count.most_common(12)]
    lines += ["", "Error per video val:"]
    for v in sorted(per_video):
        lines.append(f"  {v}: " + ", ".join(f"{k}={n}" for k, n in per_video[v].most_common(5)))
    lines += ["", f"Folder hasil: {out}",
              "  grid_<kategori>.jpg            -> contoh error (hijau = label, merah = prediksi)",
              "  galeri_label_train_<kelas>.jpg -> contoh label train lokal, cek konsistensi",
              "  daftar_error.csv               -> semua error"]
    txt = "\n".join(lines)
    (out / "ringkasan.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)


if __name__ == "__main__":
    main()
