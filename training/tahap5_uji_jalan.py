"""
Uji jalan training (Clarence) - HANYA untuk memastikan training lancar di PC ini.
Angka mAP dari uji ini TIDAK BOLEH dipakai di laporan (val-nya diambil dari UA-DETRAC,
bukan video YouTube, dan training-nya sangat singkat).

    python tahap5_uji_jalan.py
    python tahap5_uji_jalan.py --model yolo26m.pt --imgsz 960      # coba konfigurasi lebih berat

Yang dicek:
  - training jalan di GPU tanpa error (termasuk multiprocessing Windows)
  - berapa batch size yang muat di VRAM 16 GB untuk model/imgsz ini
  - berapa lama per epoch
  - best.pt bisa dibuka lagi dan nama kelasnya sesuai kontrak
Output: runs\\uji_jalan\\<nama>\\ (boleh dihapus setelah selesai)
"""
import argparse
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

KELAS = ["motorcycle", "car", "bus", "truck"]
ROOT = Path(__file__).resolve().parent


def siapkan_yaml(n_val: int) -> Path:
    src = ROOT / "data" / "ua_detrac_subset" / "images" / "train"
    imgs = sorted(src.glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"[GAGAL] Subset UA-DETRAC kosong: {src}")
    d = ROOT / "data" / "_uji_jalan"
    d.mkdir(parents=True, exist_ok=True)
    step = max(1, len(imgs) // n_val)
    (d / "val.txt").write_text("\n".join(p.as_posix() for p in imgs[::step][:n_val]) + "\n",
                               encoding="utf-8")
    cfg = {"train": src.as_posix(), "val": (d / "val.txt").as_posix(),
           "names": {i: n for i, n in enumerate(KELAS)}}
    y = d / "uji.yaml"
    y.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26s.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--fraction", type=float, default=0.25, help="pakai 25%% data train supaya cepat")
    ap.add_argument("--batch", type=float, default=0.70, help="0.70 = otomatis, pakai ±70%% VRAM")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("[GAGAL] GPU tidak terdeteksi.")
    data_yaml = siapkan_yaml(n_val=200)
    nama = f"{Path(args.model).stem}_img{args.imgsz}"
    batch = int(args.batch) if args.batch >= 1 else args.batch

    model = YOLO(args.model)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        fraction=args.fraction,
        device=0,
        workers=args.workers,
        project=str(ROOT / "runs" / "uji_jalan"),
        name=nama,
        exist_ok=True,
        seed=0,
        plots=True,
    )
    menit = (time.time() - t0) / 60
    puncak = torch.cuda.max_memory_allocated() / 1024**3

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    m2 = YOLO(str(best))
    nama_kelas = [m2.names[i] for i in sorted(m2.names)]

    print("\n=== HASIL UJI JALAN ===")
    print(f"Model / imgsz      : {args.model} / {args.imgsz}")
    print(f"Batch dipakai      : {model.trainer.batch_size}")
    print(f"Epoch              : {args.epochs} (fraction {args.fraction})")
    print(f"Total waktu        : {menit:.1f} menit (~{menit / args.epochs:.1f} menit/epoch untuk "
          f"{args.fraction:.0%} data)")
    print(f"Puncak memori GPU  : {puncak:.1f} GB (yang dialokasikan PyTorch)")
    print(f"best.pt            : {best} ({'ADA' if best.exists() else 'TIDAK ADA'})")
    print(f"Kelas di best.pt   : {nama_kelas} -> "
          f"{'SESUAI kontrak' if nama_kelas == KELAS else 'TIDAK SESUAI!'}")
    print("Catatan: angka mAP di atas BUKAN hasil resmi. Jangan dipakai di laporan.")


if __name__ == "__main__":  # wajib di Windows supaya multiprocessing dataloader tidak error
    main()
