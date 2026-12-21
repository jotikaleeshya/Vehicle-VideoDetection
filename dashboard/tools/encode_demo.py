"""Potong dan kecilkan overlay.mp4 supaya ringan dan bisa diputar di browser (H.264).

Contoh:
    python dashboard/tools/encode_demo.py --src data/results/V10/overlay.mp4 --out dashboard/assets/demo_V10_v2.mp4
"""
import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--seconds", type=float, default=60, help="ambil N detik pertama (hitungan berjalan tetap konsisten)")
ap.add_argument("--width", type=int, default=960)
a = ap.parse_args()
a.out.parent.mkdir(parents=True, exist_ok=True)
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(a.src), "-t", str(a.seconds),
                "-vf", f"scale={a.width}:-2", "-c:v", "libx264", "-crf", "28", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(a.out)], check=True)
print(f"{a.out}  {a.out.stat().st_size / 1e6:.1f} MB")
