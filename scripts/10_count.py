"""Tahap 5b/5c - hitung kendaraan per jenis dan per arah: YOLO + ByteTrack + garis hitung.

Contoh (uji cepat di V01, model COCO bawaan, simpan video overlay):
    python scripts/10_count.py --video data/videos/V01.mp4 --video-id V01 --save-video

Model hasil training Clarence (kelas 0 motorcycle,1 car,2 bus,3 truck) tinggal diganti:
    python scripts/10_count.py --video data/videos/V03.mp4 --video-id V03 --model models/best.pt --save-video

Hasil di data/results/<VIDEO_ID>/ :
    summary.csv   jumlah per garis x arah x kelas
    meta.json     pengaturan yang dipakai (model, conf, imgsz, jendela waktu) untuk laporan
    events.csv    tiap kendaraan yang menyeberang (track_id, garis, arah, kelas, frame, detik)
    overlay.mp4   video dengan garis, kotak, ID, dan hitungan berjalan (kalau --save-video)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2

from common import CLASS_NAMES, COCO_TO_FINAL, ROOT
from counting_core import DIRS, LineCounter, load_lines

COLORS = [(0, 255, 255), (255, 0, 255), (0, 165, 255), (0, 255, 0), (255, 128, 0)]
CLASS_COLORS = {0: (0, 200, 255), 1: (0, 255, 0), 2: (255, 128, 0), 3: (0, 0, 255)}
SHORT = {"motorcycle": "mtr", "car": "car", "bus": "bus", "truck": "trk"}


def build_class_map(names: dict) -> tuple[dict[int, int], list[int] | None]:
    """Kembalikan (peta id model -> id final, daftar id yang dipakai untuk filter)."""
    names = {int(k): v for k, v in names.items()}
    if len(names) >= 80:  # model COCO
        return dict(COCO_TO_FINAL), sorted(COCO_TO_FINAL)
    got = [names[i] for i in sorted(names)]
    if got == CLASS_NAMES:
        return {i: i for i in range(len(CLASS_NAMES))}, None
    raise SystemExit(f"Urutan kelas model tidak sesuai kontrak.\n  model : {got}\n  kontrak: {CLASS_NAMES}")


def draw_overlay(frame, lines, tracks, counter, tally_text):
    H, W = frame.shape[:2]
    fs = max(0.7, W / 1500)               # skala font mengikuti lebar video
    th = max(2, round(fs * 2.2))
    for i, ln in enumerate(lines):
        c = COLORS[i % len(COLORS)]
        p1 = tuple(int(v) for v in ln.p1)
        p2 = tuple(int(v) for v in ln.p2)
        cv2.line(frame, p1, p2, c, th, cv2.LINE_AA)
        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
        tip = (int(mx + ln.n[0] * 50 * fs), int(my + ln.n[1] * 50 * fs))
        cv2.arrowedLine(frame, (mx, my), tip, c, th, cv2.LINE_AA, tipLength=0.35)
        cv2.putText(frame, ln.name, (mx + 10, my - 10), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 3, cv2.LINE_AA)
        cv2.putText(frame, ln.name, (mx + 10, my - 10), cv2.FONT_HERSHEY_SIMPLEX, fs, c, th, cv2.LINE_AA)
    for tid, (box, cls) in tracks.items():
        x1, y1, x2, y2 = [int(v) for v in box]
        fc = counter.final_class(tid)
        col = CLASS_COLORS.get(fc if fc >= 0 else cls, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, max(2, th - 1))
        label = f"{tid} {SHORT[CLASS_NAMES[fc]] if fc >= 0 else '?'}"
        cv2.putText(frame, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.7, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(frame, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.7, col, th - 1, cv2.LINE_AA)
    # panel hitungan: kotak gelap semi-transparan di pojok kiri atas, teks putih besar
    if tally_text:
        lh = int(34 * fs)
        tw = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0] for t in tally_text)
        x0, y0, x1, y1 = 8, 8, 8 + tw + 24, 8 + lh * len(tally_text) + 12
        roi = frame[y0:y1, x0:x1]
        frame[y0:y1, x0:x1] = cv2.addWeighted(roi, 0.35, roi * 0, 0.65, 0) if roi.size else roi
        y = y0 + lh - 6
        for text in tally_text:
            cv2.putText(frame, text, (x0 + 12, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
            y += lh
    return frame


def tally_lines(counter) -> list[str]:
    t = counter.tally(CLASS_NAMES)
    out = []
    for ln in counter.lines:
        for d in DIRS:
            c = t[(ln.name, d)]
            out.append(f"{ln.name} {d}: " + " ".join(f"{SHORT[n]}={c[n]}" for n in CLASS_NAMES)
                       + f" (={sum(c.values())})")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--video-id", default=None, help="default: nama file video")
    ap.add_argument("--lines", type=Path, default=None, help="default: data/lines/<VIDEO_ID>.json")
    ap.add_argument("--model", default="yolo26s.pt")
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--iou", type=float, default=0.7,
                    help="ambang NMS. Turunkan (misal 0.5) kalau satu kendaraan terdeteksi ganda")
    ap.add_argument("--agnostic-nms", action="store_true",
                    help="gabungkan kotak yang menumpuk walau beda kelas (mengurangi 'dua jenis' di satu kendaraan)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--vid-stride", type=int, default=1, help="proses tiap N frame (2 = 2x lebih cepat, kurang akurat)")
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--end-sec", type=float, default=0.0, help="0 = sampai akhir")
    ap.add_argument("--anchor", choices=["bottom", "center"], default="bottom",
                    help="titik kendaraan yang dipakai untuk menyeberang: tengah-bawah kotak (default) atau pusat")
    ap.add_argument("--deadband", type=float, default=3.0, help="abaikan getaran dalam N piksel dari garis")
    ap.add_argument("--min-hits", type=int, default=3, help="track harus terlihat >= N frame sebelum dihitung")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    vid = args.video_id or args.video.stem
    lines_path = args.lines or (ROOT / "data" / "lines" / f"{vid}.json")
    if not lines_path.exists():
        raise SystemExit(f"File garis tidak ada: {lines_path}\nJalankan dulu 09_pick_line.py untuk {vid}.")
    lines = load_lines(lines_path)
    out_dir = args.out_dir or (ROOT / "data" / "results" / vid)
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO  # impor di sini supaya --help cepat

    model = YOLO(args.model)
    cmap, filt = build_class_map(model.names)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Video tidak bisa dibuka: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0 = int(args.start_sec * fps)
    f1 = int(args.end_sec * fps) if args.end_sec > 0 else total
    if f0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    counter = LineCounter(lines, n_classes=len(CLASS_NAMES), deadband=args.deadband, min_hits=args.min_hits)
    writer = None
    if args.save_video:
        writer = cv2.VideoWriter(str(out_dir / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / max(args.vid_stride, 1), (W, H))

    print(f"Video {vid}: {W}x{H}, {fps:.1f} fps, frame {f0}-{f1 or '?'} | garis: {[l.name for l in lines]}")
    print(f"Model {args.model} | conf {args.conf} | imgsz {args.imgsz} | stride {args.vid_stride}")
    t0 = time.time()
    idx = f0 - 1
    done = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if f1 and idx >= f1:
            break
        if (idx - f0) % max(args.vid_stride, 1):
            continue
        res = model.track(frame, persist=True, tracker=args.tracker, conf=args.conf, imgsz=args.imgsz,
                          iou=args.iou, agnostic_nms=args.agnostic_nms, classes=filt, device=args.device, verbose=False)[0]
        tracks = {}
        b = res.boxes
        if b is not None and b.id is not None:
            ids = b.id.int().cpu().tolist()
            xyxy = b.xyxy.cpu().tolist()
            cls = b.cls.int().cpu().tolist()
            conf = b.conf.cpu().tolist()
            for tid, box, c, cf in zip(ids, xyxy, cls, conf):
                if c not in cmap:
                    continue
                fc = cmap[c]
                x1, y1, x2, y2 = box
                pt = ((x1 + x2) / 2, y2) if args.anchor == "bottom" else ((x1 + x2) / 2, (y1 + y2) / 2)
                counter.update(tid, pt, fc, cf, idx, idx / fps)
                tracks[tid] = (box, fc)
        done += 1
        if writer is not None:
            writer.write(draw_overlay(frame, lines, tracks, counter, tally_lines(counter)))
        if done % 100 == 0:
            el = time.time() - t0
            print(f"  frame {idx}/{f1 or '?'}  ({done / el:.1f} frame/detik)  total hitungan: "
                  f"{len(counter.events)}")
    cap.release()
    if writer is not None:
        writer.release()

    # ---- tulis hasil ----
    with open(out_dir / "events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "track_id", "garis", "arah", "kelas", "frame", "detik"])
        for ev in counter.events:
            c = counter.final_class(ev.track_id)
            w.writerow([vid, ev.track_id, ev.line, ev.direction, CLASS_NAMES[c] if c >= 0 else "?",
                        ev.frame, f"{ev.time_sec:.2f}"])
    tally = counter.tally(CLASS_NAMES)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "garis", "arah"] + CLASS_NAMES + ["total"])
        grand = {n: 0 for n in CLASS_NAMES}
        for ln in lines:
            for d in DIRS:
                c = tally[(ln.name, d)]
                w.writerow([vid, ln.name, d] + [c[n] for n in CLASS_NAMES] + [sum(c.values())])
                for n in CLASS_NAMES:
                    grand[n] += c[n]
        w.writerow([vid, "SEMUA", "semua"] + [grand[n] for n in CLASS_NAMES] + [sum(grand.values())])

    meta = {"video_id": vid, "model": str(args.model), "conf": args.conf, "iou": args.iou, "agnostic_nms": args.agnostic_nms, "imgsz": args.imgsz,
            "tracker": args.tracker, "vid_stride": args.vid_stride, "start_sec": args.start_sec,
            "end_sec": args.end_sec, "anchor": args.anchor, "deadband": args.deadband,
            "min_hits": args.min_hits, "frames_processed": done, "seconds": round(time.time() - t0)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\nSelesai {done} frame dalam {time.time() - t0:.0f} detik.")
    print(f"{'garis':<18}{'arah':<8}" + "".join(f"{n[:5]:>8}" for n in CLASS_NAMES) + f"{'total':>8}")
    for ln in lines:
        for d in DIRS:
            c = tally[(ln.name, d)]
            print(f"{ln.name:<18}{d:<8}" + "".join(f"{c[n]:>8}" for n in CLASS_NAMES) + f"{sum(c.values()):>8}")
    print(f"{'SEMUA':<26}" + "".join(f"{grand[n]:>8}" for n in CLASS_NAMES) + f"{sum(grand.values()):>8}")
    print(f"\nHasil: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
