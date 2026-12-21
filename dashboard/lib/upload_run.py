"""Jalankan YOLO + ByteTrack + garis hitung pada klip pendek yang diunggah.

Memakai LineCounter yang sama dengan pipeline utama (scripts/counting_core.py).
torch/ultralytics baru diimpor saat fungsi ini dipanggil, supaya halaman demo tetap ringan.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from counting_core import DIRS, Line, LineCounter  # noqa: E402

CLASS_NAMES = ["motorcycle", "car", "bus", "truck"]
SHORT = {"motorcycle": "mtr", "car": "car", "bus": "bus", "truck": "trk"}
COLORS = {0: (0, 200, 255), 1: (0, 255, 0), 2: (255, 128, 0), 3: (0, 0, 255)}  # BGR
LINE_COLORS = [(0, 255, 255), (255, 0, 255), (0, 165, 255), (0, 255, 0), (255, 128, 0)]  # BGR, sama seperti 10_count.py


def lines_from_table(rows, W: int, H: int) -> tuple[list[Line], list[str]]:
    """rows: iterable of dict(name, x1, y1, x2, y2) dengan koordinat dalam PERSEN (0-100)."""
    lines, errors, seen = [], [], set()
    for i, r in enumerate(rows, 1):
        name = str(r.get("name") or "").strip()
        try:
            x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        except (TypeError, ValueError, KeyError):
            errors.append(f"Baris {i}: koordinat belum lengkap")
            continue
        if not name:
            errors.append(f"Baris {i}: nama garis kosong")
        elif name in seen:
            errors.append(f"Baris {i}: nama '{name}' dobel")
        elif abs(x1 - x2) + abs(y1 - y2) < 1:
            errors.append(f"Baris {i}: garis '{name}' terlalu pendek")
        else:
            seen.add(name)
            lines.append(Line(name, (x1 / 100 * W, y1 / 100 * H), (x2 / 100 * W, y2 / 100 * H)))
    return lines, errors


def draw_lines(frame, lines) -> None:
    """Garis, nama, dan panah arah_1 (sama seperti 10_count.py)."""
    fs = max(0.7, frame.shape[1] / 1500)
    th = max(2, round(fs * 2.2))
    for i, ln in enumerate(lines):
        c = LINE_COLORS[i % len(LINE_COLORS)]
        p1 = tuple(int(v) for v in ln.p1)
        p2 = tuple(int(v) for v in ln.p2)
        cv2.line(frame, p1, p2, c, th, cv2.LINE_AA)
        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
        tip = (int(mx + ln.n[0] * 50 * fs), int(my + ln.n[1] * 50 * fs))
        cv2.arrowedLine(frame, (mx, my), tip, c, th, cv2.LINE_AA, tipLength=0.35)
        cv2.putText(frame, ln.name, (mx + 10, my - 10), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 3, cv2.LINE_AA)
        cv2.putText(frame, ln.name, (mx + 10, my - 10), cv2.FONT_HERSHEY_SIMPLEX, fs, c, th, cv2.LINE_AA)


def load_model(path: str):
    from ultralytics import YOLO

    model = YOLO(path)
    names = [model.names[i] for i in sorted(model.names)]
    if names != CLASS_NAMES:
        raise ValueError(f"Kelas model {names} tidak sesuai kontrak {CLASS_NAMES}")
    return model


def to_h264(src: Path, dst: Path) -> None:
    import imageio_ffmpeg

    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(src), "-c:v", "libx264", "-crf", "28",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)],
                   check=True, capture_output=True)


def run(model, video_path: str, lines: list[Line], seconds: float, imgsz: int, stride: int,
        conf: float = 0.2, iou: float = 0.5, progress=None) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Video tidak bisa dibuka")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    last = int(seconds * fps)
    counter = LineCounter(lines)
    model.predictor = None  # tracker baru untuk tiap klip

    tmp = Path(tempfile.mkdtemp())
    raw, out = tmp / "raw.mp4", tmp / "overlay.mp4"
    scale = min(1.0, 960 / W)
    size = (int(W * scale), int(H * scale))
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, size)
    todo = max(1, last // stride)
    done = idx = 0
    while idx < last:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if (idx - 1) % stride:
            continue
        res = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, imgsz=imgsz, iou=iou,
                          agnostic_nms=True, device="cpu", verbose=False)[0]
        tracks = {}
        b = res.boxes
        if b is not None and b.id is not None:
            for tid, box, c, cf in zip(b.id.int().tolist(), b.xyxy.tolist(), b.cls.int().tolist(), b.conf.tolist()):
                x1, y1, x2, y2 = box
                counter.update(tid, ((x1 + x2) / 2, y2), c, cf, idx, idx / fps)
                tracks[tid] = (box, c)
        done += 1
        tally = counter.tally(CLASS_NAMES)
        _draw(frame, lines, tracks, counter, tally)
        writer.write(cv2.resize(frame, size) if scale < 1 else frame)
        if progress:
            progress(min(done / todo, 1.0))
    cap.release()
    writer.release()
    to_h264(raw, out)
    tally = counter.tally(CLASS_NAMES)
    table = [{"garis": ln.name, "arah": d, **{n: tally[(ln.name, d)][n] for n in CLASS_NAMES},
              "total": sum(tally[(ln.name, d)].values())} for ln in lines for d in DIRS]
    return {"video": str(out), "table": table, "frames": done, "fps": fps, "size": (W, H)}


def _draw(frame, lines, tracks, counter, tally):
    H, W = frame.shape[:2]
    fs = max(0.7, W / 1500)
    th = max(2, round(fs * 2.2))
    draw_lines(frame, lines)
    for tid, (box, c) in tracks.items():
        x1, y1, x2, y2 = [int(v) for v in box]
        fc = counter.final_class(tid)
        col = COLORS.get(fc if fc >= 0 else c, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, max(2, th - 1))
        label = f"{tid} {SHORT[CLASS_NAMES[fc]] if fc >= 0 else '?'}"
        cv2.putText(frame, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.7, col, th - 1, cv2.LINE_AA)
    y = int(36 * fs)
    for ln in lines:
        for d in DIRS:
            c: Counter = tally[(ln.name, d)]
            text = f"{ln.name} {d}: " + " ".join(f"{SHORT[n]}={c[n]}" for n in CLASS_NAMES)
            cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (0, 0, 0), th + 3, cv2.LINE_AA)
            cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (255, 255, 255), th, cv2.LINE_AA)
            y += int(34 * fs)
