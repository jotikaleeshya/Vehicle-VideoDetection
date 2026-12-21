"""
Tahap 0 - Tes inferensi model COCO pretrained di GPU (Clarence)

Contoh:
    python tahap0_tes_inferensi.py
    python tahap0_tes_inferensi.py --source "D:/video/contoh_lalin.mp4"

Default memakai gambar contoh resmi Ultralytics (bus.jpg).
Hasil gambar/video beranotasi tersimpan di runs/detect/predict*/
"""
import argparse
from collections import Counter
from pathlib import Path

import torch
from ultralytics import YOLO

# Kelas COCO yang relevan untuk kontrak kita (dicari berdasarkan NAMA, bukan ID hafalan)
KELAS_RELEVAN = ["motorcycle", "car", "bus", "truck"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="https://ultralytics.com/images/bus.jpg",
                    help="path gambar/video, atau URL")
    ap.add_argument("--model", default="yolo26n.pt",
                    help="bobot COCO pretrained (otomatis diunduh saat pertama kali)")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("[GAGAL] GPU tidak terdeteksi. Jalankan tahap0_cek_gpu.py dulu.")

    model = YOLO(args.model)

    # Pastikan nama kelas COCO yang kita butuhkan ada, dan catat ID-nya
    names = model.names  # dict {id: nama}
    name_to_id = {v: k for k, v in names.items()}
    print("ID kelas COCO yang relevan (untuk pemetaan nanti):")
    for n in KELAS_RELEVAN:
        print(f"  {n:<11} -> COCO id {name_to_id.get(n, 'TIDAK ADA')}")

    is_video = Path(args.source).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}

    # stream=True supaya video panjang tidak menumpuk di RAM
    results = model.predict(
        source=args.source,
        device=0,          # GPU pertama
        conf=args.conf,
        save=True,
        stream=True,
        verbose=not is_video,
    )

    hitung = Counter()
    n_frame = 0
    total_ms = 0.0
    save_dir = None
    for r in results:
        n_frame += 1
        save_dir = r.save_dir
        total_ms += sum(r.speed.values())  # preprocess + inference + postprocess (ms)
        for c in r.boxes.cls.tolist():
            hitung[names[int(c)]] += 1

    print("\n=== HASIL ===")
    print(f"Device       : {torch.cuda.get_device_name(0)}")
    print(f"Frame/gambar : {n_frame}")
    if n_frame:
        avg = total_ms / n_frame
        print(f"Rata-rata    : {avg:.1f} ms/frame (~{1000 / avg:.0f} fps)")
    print("Deteksi (total box, semua frame):")
    for n, k in hitung.most_common():
        tanda = "  <- relevan" if n in KELAS_RELEVAN else ""
        print(f"  {n:<14} {k}{tanda}")
    print(f"\nHasil tersimpan di: {save_dir}")


if __name__ == "__main__":
    main()
