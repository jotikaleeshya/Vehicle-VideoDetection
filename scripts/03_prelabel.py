"""Tahap 3b - pre-label dengan model COCO pretrained (jalan di CPU).

Memetakan kelas COCO ke kelas final:  motorcycle->0, car->1, bus->2, truck->3.
Sepeda, orang, dll. TIDAK dilabel. Hasil adalah DRAF: wajib dikoreksi manual
sesuai docs/PANDUAN_ANOTASI.md (skuter listrik, bajaj, minibus, motor bertumpuk, dll.).

Label yang sudah ada TIDAK ditimpa kecuali pakai --overwrite, supaya koreksi manualmu aman.

Contoh:
    python scripts/03_prelabel.py --video-id V03
    python scripts/03_prelabel.py --model yolo26m.pt --conf 0.2 --imgsz 1280
"""
from __future__ import annotations

import argparse
import sys
import time

from common import COCO_TO_FINAL, DATASET_DIR, list_images, write_data_yaml, CLASS_NAMES


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26s.pt",
                    help="bobot COCO (default yolo26s.pt; yolo26m/l lebih akurat tapi lambat di CPU)")
    ap.add_argument("--conf", type=float, default=0.25, help="ambang confidence (turunkan untuk recall motor)")
    ap.add_argument("--imgsz", type=int, default=960, help="ukuran inferensi; lebih besar = motor kecil lebih terdeteksi")
    ap.add_argument("--video-id", default=None, help="hanya proses frame video ini (mis. V03)")
    ap.add_argument("--overwrite", action="store_true", help="timpa label yang sudah ada (HATI-HATI)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from ultralytics import YOLO

    images_dir, labels_dir = DATASET_DIR / "images", DATASET_DIR / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    images = list_images(images_dir)
    if args.video_id:
        images = [p for p in images if p.stem.startswith(f"{args.video_id}_")]
    todo = [p for p in images if args.overwrite or not (labels_dir / f"{p.stem}.txt").exists()]
    print(f"{len(images)} gambar ditemukan, {len(todo)} akan di-pre-label "
          f"({len(images) - len(todo)} dilewati karena label sudah ada).")
    if not todo:
        return 0

    model = YOLO(args.model)
    coco_classes = list(COCO_TO_FINAL)
    t0 = time.perf_counter()
    total_boxes = 0
    for i in range(0, len(todo), args.batch):
        batch = todo[i:i + args.batch]
        results = model.predict([str(p) for p in batch], conf=args.conf, imgsz=args.imgsz,
                                device=args.device, classes=coco_classes, verbose=False)
        for path, r in zip(batch, results):
            lines = []
            if r.boxes is not None and len(r.boxes):
                for c, (x, y, w, h) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):
                    lines.append(f"{COCO_TO_FINAL[int(c)]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            total_boxes += len(lines)
            (labels_dir / f"{path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                          encoding="utf-8")
        done = min(i + args.batch, len(todo))
        el = time.perf_counter() - t0
        print(f"  {done}/{len(todo)} gambar, {el:.0f} dtk, perkiraan sisa {el / done * (len(todo) - done):.0f} dtk")

    (DATASET_DIR / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    write_data_yaml(DATASET_DIR / "data.yaml")
    print(f"Selesai: {total_boxes} box draf pada {len(todo)} gambar. Label di {labels_dir}")
    print("INGAT: ini baru draf. Koreksi manual di CVAT/Roboflow sesuai docs/PANDUAN_ANOTASI.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
