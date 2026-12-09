"""Tahap 5a - tentukan garis hitung (virtual line) di sebuah video dengan KLIK.

Garis digambar di kode, tidak perlu marka jalan. Hasilnya JSON berisi koordinat garis
(dalam piksel video ASLI), dipakai skrip counting nanti.

Cara pakai (jendela akan terbuka):
    python scripts/09_pick_line.py --video data/videos/V03.mp4 --video-id V03

  Klik kiri 2 titik = 1 garis (titik 1 -> titik 2).
  (setiap 2 klik otomatis jadi 1 garis; klik lagi 2 titik untuk garis berikutnya)
  u  : batalkan titik/garis terakhir
  r  : ulang dari awal
  ,  / .  : mundur / maju 2 detik untuk memilih frame yang lebih jelas
  s  : simpan dan keluar
  q  : keluar tanpa menyimpan

Tanpa jendela (misal lewat SSH), beri koordinat langsung:
    python scripts/09_pick_line.py --video data/videos/V03.mp4 --video-id V03 \
        --points 100,400,900,420 --name garis1

Hasil: data/lines/<VIDEO_ID>.json dan gambar cek data/lines/<VIDEO_ID>_preview.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from common import ROOT

LINES_DIR = ROOT / "data" / "lines"
COLORS = [(0, 255, 255), (255, 0, 255), (0, 165, 255), (0, 255, 0), (255, 128, 0)]
DEFAULT_DISPLAY_W = 960


def read_frame(video: Path, sec: float):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Video tidak bisa dibuka: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = n / fps if n else 0
    sec = max(0.0, min(sec, max(dur - 0.1, 0.0)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Gagal membaca frame dari video.")
    return frame, sec, dur


def draw_lines(frame, lines, scale=1.0, current=None):
    """Gambar garis + panah arah. Panah menunjuk sisi 'kiri' dari arah titik1->titik2
    (kendaraan yang menyeberang dari sisi kanan ke sisi kiri dihitung 'arah_1')."""
    img = frame.copy()
    s = lambda p: (int(p[0] * scale), int(p[1] * scale))
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale)
    for i, ln in enumerate(lines):
        c = COLORS[i % len(COLORS)]
        p1, p2 = s(ln["p1"]), s(ln["p2"])
        cv2.line(img, p1, p2, c, 2, cv2.LINE_AA)
        cv2.circle(img, p1, 5, c, -1)
        cv2.circle(img, p2, 5, c, -1)
        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        norm = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        nx, ny = dy / norm, -dx / norm  # normal ke sisi kiri (koordinat gambar, y ke bawah)
        tip = (int(mx + nx * 40), int(my + ny * 40))
        cv2.arrowedLine(img, (mx, my), tip, c, 2, cv2.LINE_AA, tipLength=0.35)
        cv2.putText(img, f"{ln['name']}  (panah = arah_1)", (mx + 8, my - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2, cv2.LINE_AA)
    if current:
        for p in current:
            cv2.circle(img, s(p), 5, (255, 255, 255), -1)
    return img


def save(video_id: str, video: Path, frame, lines, out: Path | None):
    h, w = frame.shape[:2]
    LINES_DIR.mkdir(parents=True, exist_ok=True)
    out = out or (LINES_DIR / f"{video_id}.json")
    data = {"video_id": video_id, "video": str(video).replace("\\", "/"),
            "width": w, "height": h, "lines": lines}
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    prev = out.with_name(f"{video_id}_preview.jpg")
    cv2.imwrite(str(prev), draw_lines(frame, lines))
    print(f"Disimpan: {out}")
    print(f"Gambar cek: {prev}")
    return out


def interactive(video: Path, video_id: str, start_sec: float, out: Path | None, display_w: int) -> int:
    frame, sec, dur = read_frame(video, start_sec)
    h, w = frame.shape[:2]
    scale = min(1.0, display_w / w)
    lines: list[dict] = []
    current: list[list[int]] = []
    win = f"Pilih garis {video_id}"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([int(x / scale), int(y / scale)])
            if len(current) == 2:
                lines.append({"name": f"garis{len(lines) + 1}", "p1": current[0], "p2": current[1]})
                current.clear()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = draw_lines(frame, lines, scale, current)
        hint = f"t={sec:.0f}s/{dur:.0f}s | klik 2 titik=1 garis | u,r | ,/. ganti frame | s simpan | q keluar"
        cv2.putText(view, hint, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            cv2.destroyAllWindows()
            print("Keluar tanpa menyimpan.")
            return 1
        if k == ord("s"):
            if not lines:
                print("Belum ada garis lengkap (perlu 2 klik per garis).")
                continue
            cv2.destroyAllWindows()
            print("Beri nama tiap garis (misal kaki_selatan). Enter = pakai nama bawaan.")
            for ln in lines:
                nm = input(f"  Nama untuk {ln['name']} {ln['p1']}->{ln['p2']}: ").strip()
                if nm:
                    ln["name"] = nm.replace(" ", "_")
            save(video_id, video, frame, lines, out)
            return 0
        if k == ord("u"):
            if current:
                current.pop()
            elif lines:
                lines.pop()
        if k == ord("r"):
            lines.clear()
            current.clear()
        if k in (ord(","), ord(".")):
            sec = max(0.0, sec + (2 if k == ord(".") else -2))
            frame, sec, dur = read_frame(video, sec)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--video-id", required=True)
    ap.add_argument("--start-sec", type=float, default=5.0, help="detik frame yang ditampilkan")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--display-width", type=int, default=DEFAULT_DISPLAY_W,
                    help="lebar jendela (piksel). Kecilkan kalau jendela melebihi layar (default 960)")
    ap.add_argument("--points", action="append", default=[],
                    help="x1,y1,x2,y2 (boleh diulang untuk beberapa garis); tanpa jendela")
    ap.add_argument("--name", action="append", default=[], help="nama tiap garis (urut sama dengan --points)")
    args = ap.parse_args()

    if args.points:
        frame, _, _ = read_frame(args.video, args.start_sec)
        lines = []
        for i, pt in enumerate(args.points):
            try:
                x1, y1, x2, y2 = [int(float(v)) for v in pt.split(",")]
            except ValueError:
                raise SystemExit(f"Format --points salah: {pt} (harus x1,y1,x2,y2)")
            name = args.name[i] if i < len(args.name) else f"garis{i + 1}"
            lines.append({"name": name, "p1": [x1, y1], "p2": [x2, y2]})
        save(args.video_id, args.video, frame, lines, args.out)
        return 0
    return interactive(args.video, args.video_id, args.start_sec, args.out, args.display_width)


if __name__ == "__main__":
    sys.exit(main())
