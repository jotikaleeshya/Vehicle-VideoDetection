"""Tahap 3a - ekstrak frame dari satu video ke data/dataset/images/.

Nama file: <VIDEO_ID>_<NOMOR_FRAME_6_DIGIT>.jpg  (contoh V03_000125.jpg)
Nomor frame = indeks frame pada video asli, jadi bisa dilacak kembali.

Contoh:
    python scripts/02_extract_frames.py --video data/videos/V03.mp4 --video-id V03 --every-sec 1.5
    python scripts/02_extract_frames.py --video data/videos/V03.mp4 --video-id V03 --max-frames 150
"""
from __future__ import annotations

import argparse
import math
import sys

import cv2
import numpy as np

from common import DATASET_DIR, VIDEO_ID_RE


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="path file video")
    ap.add_argument("--video-id", required=True, help="ID video, format V01, V02, ...")
    ap.add_argument("--every-sec", type=float, default=1.5, help="ambil 1 frame tiap N detik (default 1.5)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="batas jumlah frame; interval otomatis dilebarkan agar merata sepanjang video")
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--end-sec", type=float, default=0.0, help="0 = sampai akhir video")
    ap.add_argument("--diff-threshold", type=float, default=0.0,
                    help="OPSIONAL, default mati (0). Buang frame yang hampir identik dengan frame "
                         "tersimpan sebelumnya (selisih rata-rata piksel 0-255). Hati-hati: pada kamera diam, "
                         "kendaraan yang berpindah posisi hanya mengubah sedikit piksel, jadi nilai besar "
                         "(>=3) bisa membuang hampir semua frame. Mulai dari 0.5-1.0 bila perlu.")
    ap.add_argument("--quality", type=int, default=95, help="kualitas JPEG")
    ap.add_argument("--force", action="store_true", help="izinkan menimpa frame yang sudah ada")
    args = ap.parse_args()

    if not VIDEO_ID_RE.match(args.video_id):
        print("video-id harus berformat V01, V02, ... (huruf V + minimal 2 digit)")
        return 1

    out = DATASET_DIR / "images"
    out.mkdir(parents=True, exist_ok=True)
    existing = list(out.glob(f"{args.video_id}_*"))
    if existing and not args.force:
        print(f"Sudah ada {len(existing)} frame untuk {args.video_id}. Pakai --force untuk menimpa "
              "(hati-hati: label yang sudah dikoreksi bisa tidak cocok lagi).")
        return 1

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Video tidak bisa dibuka: {args.video}")
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_f = int(args.start_sec * fps)
    end_f = int(args.end_sec * fps) if args.end_sec else (total or 10**12)

    step = max(1, round(args.every_sec * fps))
    if args.max_frames and total:
        step = max(step, math.ceil((min(end_f, total) - start_f) / args.max_frames))

    print(f"Video {width}x{height}, {fps:.2f} fps, {total} frame. Ambil tiap {step} frame "
          f"(~{step / fps:.2f} dtk).")
    if height < 720:
        print(f"[!] Resolusi tinggi {height}px < 720p. Motor kecil bisa hilang; pertimbangkan video lain.")

    kept = skipped_similar = 0
    last_small = None
    idx = 0
    while True:
        if not cap.grab():
            break
        if idx >= end_f:
            break
        if idx >= start_f and (idx - start_f) % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                if args.diff_threshold > 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    small = cv2.resize(gray, (64, 36)).astype(np.float32)
                    if last_small is not None and float(np.abs(small - last_small).mean()) < args.diff_threshold:
                        skipped_similar += 1
                        idx += 1
                        continue
                    last_small = small
                name = out / f"{args.video_id}_{idx:06d}.jpg"
                cv2.imwrite(str(name), frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                kept += 1
        idx += 1
    cap.release()

    print(f"Selesai: {kept} frame disimpan di {out}, {skipped_similar} dibuang karena terlalu mirip.")
    if kept == 0:
        print("Tidak ada frame tersimpan. Coba turunkan --diff-threshold atau periksa video.")
        return 1
    print("Berikutnya: python scripts/03_prelabel.py --video-id", args.video_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
