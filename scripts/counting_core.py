"""Logika inti counting (tanpa YOLO / video), supaya mudah diuji.

- Line      : garis hitung dari JSON hasil 09_pick_line.py (panah = sisi 'arah_1').
- LineCounter: mendeteksi track yang MENYEBERANGI garis, menentukan arah, mencegah hitung ganda,
               dan menentukan kelas akhir tiap track dengan voting.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

DIRS = ("arah_1", "arah_2")


@dataclass
class Line:
    name: str
    p1: tuple[float, float]
    p2: tuple[float, float]
    length: float = field(init=False)
    d: tuple[float, float] = field(init=False)
    n: tuple[float, float] = field(init=False)

    def __post_init__(self):
        dx, dy = self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]
        self.length = math.hypot(dx, dy)
        if self.length < 1:
            raise ValueError(f"Garis '{self.name}' terlalu pendek")
        self.d = (dx, dy)
        # normal ke sisi 'kiri' dari p1->p2 (koordinat gambar) = arah panah di 09_pick_line.py
        self.n = (dy / self.length, -dx / self.length)

    def signed(self, pt) -> float:
        """Jarak bertanda (piksel) ke garis. Positif = sisi panah (arah_1)."""
        return (pt[0] - self.p1[0]) * self.n[0] + (pt[1] - self.p1[1]) * self.n[1]

    def along(self, pt) -> float:
        """Posisi sepanjang garis: 0 di p1, 1 di p2."""
        return ((pt[0] - self.p1[0]) * self.d[0] + (pt[1] - self.p1[1]) * self.d[1]) / (self.length ** 2)


def load_lines(path: Path) -> list[Line]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Line(l["name"], tuple(l["p1"]), tuple(l["p2"])) for l in data["lines"]]


@dataclass
class Event:
    track_id: int
    line: str
    direction: str
    frame: int
    time_sec: float


class LineCounter:
    def __init__(self, lines: list[Line], n_classes: int = 4, deadband: float = 3.0,
                 min_hits: int = 3, end_margin: float = 0.05):
        self.lines = lines
        self.n_classes = n_classes
        self.deadband = deadband      # abaikan getaran kecil di sekitar garis (piksel)
        self.min_hits = min_hits      # track harus terlihat minimal sekian frame sebelum boleh dihitung
        self.end_margin = end_margin  # toleransi di ujung garis (fraksi panjang garis)
        self.side: dict[tuple[int, str], tuple[int, tuple[float, float], float]] = {}
        self.counted: set[tuple[int, str]] = set()
        self.hits: Counter = Counter()
        self.votes: dict[int, Counter] = defaultdict(Counter)
        self.events: list[Event] = []

    def update(self, track_id: int, point, cls: int, conf: float, frame: int, time_sec: float) -> list[Event]:
        """Masukkan satu pengamatan track. Mengembalikan event penyeberangan baru (kalau ada)."""
        self.hits[track_id] += 1
        self.votes[track_id][cls] += conf
        new: list[Event] = []
        for ln in self.lines:
            s = ln.signed(point)
            if abs(s) < self.deadband:
                continue
            side = 1 if s > 0 else -1
            key = (track_id, ln.name)
            prev = self.side.get(key)
            if prev is None:
                self.side[key] = (side, point, s)
                continue
            prev_side, prev_pt, prev_s = prev
            if side == prev_side:
                self.side[key] = (side, point, s)
                continue
            # sisi berubah -> menyeberang. Cari titik potong lintasan dengan garis.
            tc = prev_s / (prev_s - s)
            cross = (prev_pt[0] + tc * (point[0] - prev_pt[0]), prev_pt[1] + tc * (point[1] - prev_pt[1]))
            a = ln.along(cross)
            self.side[key] = (side, point, s)
            if not (-self.end_margin <= a <= 1 + self.end_margin):
                continue  # menyeberang di luar ujung garis
            if key in self.counted or self.hits[track_id] < self.min_hits:
                continue
            self.counted.add(key)
            ev = Event(track_id, ln.name, DIRS[0] if side > 0 else DIRS[1], frame, time_sec)
            self.events.append(ev)
            new.append(ev)
        return new

    def final_class(self, track_id: int) -> int:
        v = self.votes.get(track_id)
        return max(v, key=v.get) if v else -1

    def tally(self, class_names: list[str]) -> dict[tuple[str, str], Counter]:
        """{(garis, arah): Counter(kelas->jumlah)} memakai voting kelas sampai saat ini."""
        out: dict[tuple[str, str], Counter] = {(ln.name, d): Counter() for ln in self.lines for d in DIRS}
        for ev in self.events:
            c = self.final_class(ev.track_id)
            out[(ev.line, ev.direction)][class_names[c] if 0 <= c < len(class_names) else "?"] += 1
        return out
