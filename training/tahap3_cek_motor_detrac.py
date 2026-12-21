"""
Tahap 3 (langkah ukur) - Seberapa banyak motor/sepeda TAK BERLABEL di UA-DETRAC? (Clarence)

Menjalankan model COCO pretrained di semua gambar hasil konversi Tahap 2,
lalu menghitung deteksi kelas COCO 'motorcycle' dan 'bicycle' per gambar.
Label kita TIDAK diubah; ini hanya pengukuran untuk memilih opsi Tahap 3.

    python tahap3_cek_motor_detrac.py
    python tahap3_cek_motor_detrac.py --model yolo26l.pt --conf 0.35

Output (di data/ua_detrac_yolo/):
    coco_cek_motor.csv          per gambar: jumlah deteksi motor & sepeda
    _cek_motor/_grid.jpg        24 contoh gambar dengan deteksi motor (kotak merah) / sepeda (kotak ungu)
    _cek_motor/ringkasan.txt    ringkasan angka (tempel ke chat)
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "ua_detrac_yolo"))
    ap.add_argument("--model", default="yolo26l.pt", help="model COCO ukuran besar supaya lebih teliti")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--contoh", type=int, default=24)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("[GAGAL] GPU tidak terdeteksi.")

    base = Path(args.dir)
    img_dir = base / "images" / "train"
    imgs = sorted(img_dir.glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"[GAGAL] Tidak ada gambar di {img_dir}. Jalankan Tahap 2 dulu.")

    model = YOLO(args.model)
    name_to_id = {v: k for k, v in model.names.items()}
    ID_MOTOR, ID_SEPEDA = name_to_id["motorcycle"], name_to_id["bicycle"]
    print(f"Model {args.model}: COCO motorcycle={ID_MOTOR}, bicycle={ID_SEPEDA}, conf>={args.conf}")
    print(f"Memproses {len(imgs)} gambar di GPU... (beberapa menit)")

    rows, ada_deteksi = [], []
    per_video_motor = Counter()
    results = model.predict(source=str(img_dir), device=0, conf=args.conf,
                            classes=[ID_MOTOR, ID_SEPEDA], stream=True, verbose=False)
    for i, r in enumerate(results, 1):
        cls = r.boxes.cls.int().tolist()
        conf = r.boxes.conf.tolist()
        n_m = sum(c == ID_MOTOR for c in cls)
        n_s = sum(c == ID_SEPEDA for c in cls)
        max_m = max((cf for c, cf in zip(cls, conf) if c == ID_MOTOR), default=0.0)
        name = Path(r.path).name
        video = name.rsplit("_", 1)[0]
        rows.append([name, video, n_m, n_s, f"{max_m:.3f}"])
        if n_m:
            per_video_motor[video] += 1
        if n_m or n_s:
            ada_deteksi.append((r.path, r.boxes.xyxy.cpu().numpy(), cls))
        if i % 2000 == 0:
            print(f"  {i}/{len(imgs)}")

    with open(base / "coco_cek_motor.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "video_id", "n_motorcycle", "n_bicycle", "max_conf_motorcycle"])
        wr.writerows(rows)

    total = len(rows)
    g_motor = sum(1 for r in rows if r[2] > 0)
    g_sepeda = sum(1 for r in rows if r[3] > 0)
    g_salah_satu = sum(1 for r in rows if r[2] > 0 or r[3] > 0)
    box_motor = sum(r[2] for r in rows)
    box_sepeda = sum(r[3] for r in rows)
    video_semua = {r[1] for r in rows}

    teks = [
        "=== CEK MOTOR/SEPEDA TAK BERLABEL DI UA-DETRAC ===",
        f"Model: {args.model}, conf >= {args.conf}",
        f"Total gambar                      : {total}",
        f"Gambar dgn deteksi motorcycle     : {g_motor} ({g_motor / total:.1%}), total {box_motor} kotak",
        f"Gambar dgn deteksi bicycle        : {g_sepeda} ({g_sepeda / total:.1%}), total {box_sepeda} kotak",
        f"Gambar dgn salah satunya          : {g_salah_satu} ({g_salah_satu / total:.1%})",
        f"Gambar BERSIH (tanpa keduanya)    : {total - g_salah_satu}",
        f"Video yang punya deteksi motor    : {len(per_video_motor)} / {len(video_semua)}",
        "10 video dengan gambar-bermotor terbanyak:",
        *(f"  {v:<16} {n} gambar" for v, n in per_video_motor.most_common(10)),
    ]
    out = base / "_cek_motor"
    out.mkdir(exist_ok=True)
    (out / "ringkasan.txt").write_text("\n".join(teks) + "\n", encoding="utf-8")
    print("\n" + "\n".join(teks))

    # Grid contoh: prioritaskan gambar yang ada deteksi motor
    random.seed(0)
    motor_first = [d for d in ada_deteksi if ID_MOTOR in d[2]]
    lain = [d for d in ada_deteksi if ID_MOTOR not in d[2]]
    pilih = random.sample(motor_first, min(args.contoh, len(motor_first)))
    if len(pilih) < args.contoh and lain:
        pilih += random.sample(lain, min(args.contoh - len(pilih), len(lain)))
    if not pilih:
        print("\nTidak ada deteksi motor/sepeda sama sekali; grid tidak dibuat.")
        return

    thumbs = []
    for path, xyxy, cls in pilih:
        im = cv2.imread(path)
        for (x1, y1, x2, y2), c in zip(xyxy.astype(int), cls):
            col = (0, 0, 255) if c == ID_MOTOR else (255, 0, 200)
            cv2.rectangle(im, (x1, y1), (x2, y2), col, 3)
            cv2.putText(im, "motor" if c == ID_MOTOR else "sepeda", (x1, max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        cv2.putText(im, Path(path).name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        thumbs.append(cv2.resize(im, (480, 270)))
    while len(thumbs) % 4:
        thumbs.append(np.zeros_like(thumbs[0]))
    grid = np.vstack([np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)])
    cv2.imwrite(str(out / "_grid.jpg"), grid)
    print(f"\n[OK] Contoh tersimpan: {out / '_grid.jpg'}")
    print("Kotak merah = deteksi COCO 'motorcycle', ungu = 'bicycle' (hanya untuk dicek, bukan label).")


if __name__ == "__main__":
    main()
