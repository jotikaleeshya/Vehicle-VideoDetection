"""Membaca hasil evaluasi dari folder data/ di repo (semua file kecil, aman di Git)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data" / "hasil_evaluasi"
RESULTS = ROOT / "data" / "results"
STATIC = ROOT / "dashboard" / "static"

CLASSES = ["motorcycle", "car", "bus", "truck"]
MODEL_DIRS = {"baseline": "baseline", "v2": "model_v2"}
MODEL_LABEL = {"baseline": "Baseline (v1)", "v2": "Model v2"}
VIDEO_INFO = {
    "V10": "Persimpang 3 arah, banyak motor dan truk (video test)",
    "V03": "Persimpangan 3 arah, Thailand, siang (video test)",
    "V07": "Jalan 2 arah, siang (video validasi)",
    "V05": "Jalan 2 jalur 1 arah, truk dan motor (video validasi)",
}


def _comparison_file(video: str, model: str) -> Path | None:
    d = EVAL / MODEL_DIRS[model]
    for name in (f"comparison_{video}_gtv2.csv", f"comparison_{video}.csv"):
        if (d / name).exists():
            return d / name
    return None


def available_models(video: str) -> list[str]:
    return [m for m in MODEL_DIRS if _comparison_file(video, m)]


def available_videos() -> list[str]:
    return [v for v in VIDEO_INFO if available_models(v)]


def load_comparison(video: str, model: str) -> pd.DataFrame:
    p = _comparison_file(video, model)
    if p is None:
        return pd.DataFrame()
    df = pd.read_csv(p)
    df["lolos"] = df["hasil"].eq("LOLOS")
    return df


def class_table(video: str, model: str) -> pd.DataFrame:
    """Baris SEMUA: jumlah manual vs sistem per kelas."""
    df = load_comparison(video, model)
    if df.empty:
        return df
    t = df[df["garis"] == "SEMUA"].copy()
    t = t.set_index("kelas").reindex(CLASSES).dropna(subset=["manual"]).reset_index()
    return t[["kelas", "manual", "sistem", "selisih", "persen", "lolos"]]


def load_meta(video: str, model: str) -> dict:
    p = EVAL / MODEL_DIRS[model] / f"meta_{video}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_events(video: str, model: str) -> pd.DataFrame:
    """events.csv dari folder results/ yang modelnya cocok (v2 = nama file memuat 'v2')."""
    for d in (RESULTS / video, RESULTS / f"{video}_baseline"):
        meta, ev = d / "meta.json", d / "events.csv"
        if not (meta.exists() and ev.exists()):
            continue
        name = str(json.loads(meta.read_text(encoding="utf-8")).get("model", "")).lower()
        is_v2 = "v2" in name
        if (model == "v2") == is_v2:
            return pd.read_csv(ev)
    return pd.DataFrame()


def pass_counts(model: str, videos=("V03", "V10")) -> tuple[int, int]:
    ok = total = 0
    for v in videos:
        t = class_table(v, model)
        ok += int(t["lolos"].sum())
        total += len(t)
    return ok, total


def compare_table(videos=("V10", "V03")) -> pd.DataFrame:
    rows = []
    for v in videos:
        b, n = class_table(v, "baseline"), class_table(v, "v2")
        if b.empty or n.empty:
            continue
        m = b.merge(n, on="kelas", suffixes=("_b", "_v2"))
        for _, r in m.iterrows():
            eb, ev = abs(r["sistem_b"] - r["manual_b"]), abs(r["sistem_v2"] - r["manual_v2"])
            closer = "sama" if eb == ev else ("baseline" if eb < ev else "model v2")
            rows.append({"video": v, "kelas": r["kelas"], "manual": int(r["manual_b"]),
                         "baseline": int(r["sistem_b"]), "model v2": int(r["sistem_v2"]),
                         "lolos baseline": bool(r["lolos_b"]), "lolos v2": bool(r["lolos_v2"]),
                         "lebih dekat": closer})
    return pd.DataFrame(rows)


def per_line_totals(video: str) -> pd.DataFrame:
    """Total manual vs sistem per garis, untuk baseline dan v2 (semua kelas dan arah dijumlah)."""
    out = {}
    for m in MODEL_DIRS:
        df = load_comparison(video, m)
        if df.empty:
            continue
        d = df[df["garis"] != "SEMUA"].groupby("garis")[["manual", "sistem"]].sum()
        out[m] = d
    if "baseline" not in out:
        return pd.DataFrame()
    res = out["baseline"].rename(columns={"sistem": "Baseline"})
    if "v2" in out:
        res = res.join(out["v2"][["sistem"]].rename(columns={"sistem": "Model v2"}))
    return res.rename(columns={"manual": "Manual"})


def load_val_metrics() -> pd.DataFrame:
    p = STATIC / "val_v1_vs_v2.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def load_train_curve() -> pd.DataFrame:
    p = STATIC / "train_results_v2.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()
