"""
Tahap 5 - Training baseline detektor kendaraan (dataset gabungan).

Jalankan dari C:\\proyek-kendaraan (venv aktif):
    python tahap5_train.py

Default: YOLO26s, imgsz 1280, 100 epoch, berhenti otomatis kalau
25 epoch berturut-turut tidak membaik (patience).

Kalau training terputus (PC mati / ditutup), lanjutkan dengan:
    python tahap5_train.py --resume

Output:
    runs\\train\\<nama>\\weights\\best.pt         -> model terbaik (dipilih pakai VAL)
    runs\\train\\<nama>\\confusion_matrix*.png    -> confusion matrix VAL
    runs\\train\\<nama>\\hasil_val_per_kelas.csv  -> metrik per kelas di VAL
PENTING: split TEST sengaja TIDAK disentuh di sini.
"""
import argparse
import csv
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "merged" / "data.yaml"
KONTRAK = ["motorcycle", "car", "bus", "truck"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26s.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch", type=float, default=0.70,
                    help="<1 = porsi memori GPU (auto), >=1 = batch tetap")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO
    import torch

    name = args.name or f"{Path(args.model).stem}_img{args.imgsz}"
    run_dir = ROOT / "runs" / "train" / name
    batch = args.batch if args.batch < 1 else int(args.batch)

    if not DATA.exists():
        raise SystemExit(f"[GAGAL] {DATA} tidak ada. Jalankan Tahap 4 dulu.")

    t0 = time.time()
    if args.resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"[GAGAL] {last} tidak ada, tidak bisa resume.")
        print(f"[INFO] Melanjutkan training dari {last}")
        YOLO(str(last)).train(resume=True)
    else:
        if (run_dir / "weights" / "last.pt").exists():
            raise SystemExit(f"[STOP] {run_dir} sudah berisi training. "
                             "Pakai --resume untuk melanjutkan, atau --name lain untuk run baru.")
        model = YOLO(args.model)
        model.train(
            data=str(DATA), epochs=args.epochs, patience=args.patience,
            imgsz=args.imgsz, batch=batch, device=args.device, workers=args.workers,
            project=str(ROOT / "runs" / "train"), name=name, exist_ok=True,
            seed=0, plots=True,
        )
    menit = (time.time() - t0) / 60

    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"[GAGAL] best.pt tidak ditemukan di {best}")

    # ---------- Evaluasi best.pt di VAL (bukan test) ----------
    m = YOLO(str(best))
    kelas = [m.names[i] for i in sorted(m.names)]
    met = m.val(data=str(DATA), split="val", imgsz=args.imgsz, batch=8, device=args.device,
                project=str(run_dir), name="val_best", exist_ok=True, plots=True)

    rows = met.box.summary() if hasattr(met.box, "summary") else met.summary()
    out_csv = run_dir / "hasil_val_per_kelas.csv"
    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print("\n=== HASIL TRAINING BASELINE (VAL) ===")
    print(f"Run              : {run_dir}")
    print(f"Model / imgsz    : {args.model} / {args.imgsz}")
    print(f"Durasi sesi ini  : {menit:.1f} menit")
    print(f"Puncak memori GPU: {(torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0) / 1e9:.1f} GB (sesi ini)")
    print(f"Kelas best.pt    : {kelas} -> "
          f"{'SESUAI kontrak' if kelas == KONTRAK else 'TIDAK SESUAI kontrak!'}")
    print(f"mAP50 (all)      : {met.box.map50:.3f}")
    print(f"mAP50-95 (all)   : {met.box.map:.3f}")
    print("Per kelas:")
    for r in rows:
        nm = r.get("Class", "?")
        def g(*ks):
            for k in ks:
                if k in r:
                    return f"{float(r[k]):.3f}"
            return "  -  "
        print(f"  {nm:<11} P={g('Box-P', 'P')}  R={g('Box-R', 'R')}  "
              f"mAP50={g('mAP50')}  mAP50-95={g('mAP50-95')}  (instances={r.get('Instances', '?')})")
    print(f"\nCSV per kelas    : {out_csv}")
    print(f"Confusion matrix : {run_dir / 'val_best' / 'confusion_matrix_normalized.png'}")
    print("Catatan: bus di VAL cuma 25 box -> angka bus kurang bisa dipercaya.")
    print("Catatan: TEST belum disentuh. Test hanya dipakai sekali di evaluasi akhir.")


if __name__ == "__main__":
    main()
