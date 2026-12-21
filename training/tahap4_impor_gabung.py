"""
Tahap 4 - Impor data Jotika, cek, lalu gabung dengan subset UA-DETRAC (Clarence)

Taruh dulu file dari Drive di:
    data\\local\\local_dataset.zip
    data\\local\\split_manifest.csv

Jalankan:
    python tahap4_impor_gabung.py
    python tahap4_impor_gabung.py --oversample 2 --overwrite      # gambar lokal train dikali 2

Hasil:
    data\\merged\\images\\{train,val,test}, labels\\{train,val,test}, data.yaml
      train = UA-DETRAC subset + video lokal (train)
      val   = video lokal (val) SAJA
      test  = video lokal (test) SAJA
    data\\merged\\statistik_gabungan.txt   <- tempel ke chat
Skrip BERHENTI (tidak menggabung) kalau ada kesalahan fatal: kelas salah, nama file salah,
video tidak ada di manifest, atau satu video ada di lebih dari satu split.
"""
import argparse
import csv
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

KELAS = ["motorcycle", "car", "bus", "truck"]  # KONTRAK
ROOT = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png"}
POLA_LOKAL = re.compile(r"^(V\d+)_\d+$", re.IGNORECASE)
SPLITS = ("train", "val", "test")


def cek_label(path: Path):
    """Return (jumlah per kelas, daftar error)."""
    hit, err = Counter(), []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        p = line.split()
        if len(p) != 5:
            err.append(f"{path.name}:{i} harus 5 kolom, dapat {len(p)}")
            continue
        try:
            c = int(p[0])
            x, y, w, h = map(float, p[1:])
        except ValueError:
            err.append(f"{path.name}:{i} bukan angka: {line.strip()}")
            continue
        if not 0 <= c < len(KELAS):
            err.append(f"{path.name}:{i} ID kelas {c} di luar 0-{len(KELAS) - 1}")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            err.append(f"{path.name}:{i} koordinat tidak ternormalisasi: {line.strip()}")
        hit[c] += 1
    return hit, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(ROOT / "data" / "local" / "local_dataset.zip"))
    ap.add_argument("--manifest", default=str(ROOT / "data" / "local" / "split_manifest.csv"))
    ap.add_argument("--uad", default=str(ROOT / "data" / "ua_detrac_subset"))
    ap.add_argument("--out", default=str(ROOT / "data" / "merged"))
    ap.add_argument("--oversample", type=int, default=1, help="gandakan gambar lokal TRAIN sebanyak k kali")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    zp, man_p, uad, out = Path(args.zip), Path(args.manifest), Path(args.uad), Path(args.out)
    for p in (zp, man_p):
        if not p.exists():
            sys.exit(f"[GAGAL] {p} tidak ada. Unduh dari Drive dan taruh di data\\local\\")
    if not any((uad / "images" / "train").glob("*.jpg")):
        sys.exit(f"[GAGAL] Subset UA-DETRAC kosong: {uad}. Jalankan Tahap 3 dulu.")

    fatal, warn = [], []

    # ---------- 1. Ekstrak zip ----------
    ext = zp.parent / "extracted"
    shutil.rmtree(ext, ignore_errors=True)
    with zipfile.ZipFile(zp) as z:
        z.extractall(ext)
    print(f"[OK] Zip diekstrak ke {ext}")

    # ---------- 2. data.yaml Jotika ----------
    yamls = list(ext.rglob("data.yaml"))
    if not yamls:
        warn.append("data.yaml tidak ada di zip (kelas tidak bisa dicek dari file Jotika)")
    else:
        cfg = yaml.safe_load(yamls[0].read_text(encoding="utf-8"))
        names = cfg.get("names", {})
        got = list(names) if isinstance(names, list) else [names[k] for k in sorted(names)]
        if got != KELAS:
            fatal.append(f"Kelas di data.yaml Jotika {got} != kontrak {KELAS}")
        else:
            print(f"[OK] Kelas data.yaml Jotika sesuai kontrak")

    # ---------- 3. Manifest ----------
    split_video = {}
    with open(man_p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            vid = (r.get("video_id") or "").strip().upper()
            sp = (r.get("split") or "").strip().lower()
            if not vid:
                continue
            if sp not in SPLITS:
                fatal.append(f"Manifest: split '{sp}' untuk {vid} tidak valid (harus train/val/test)")
                continue
            if vid in split_video and split_video[vid] != sp:
                fatal.append(f"KEBOCORAN: {vid} tercatat di dua split ({split_video[vid]} & {sp})")
            split_video[vid] = sp
    print(f"[OK] Manifest: {len(split_video)} video -> "
          + ", ".join(f"{s}={sum(v == s for v in split_video.values())}" for s in SPLITS))

    # ---------- 4. Pasangan gambar-label ----------
    imgs = [p for p in ext.rglob("*") if p.suffix.lower() in IMG_EXT and "__MACOSX" not in p.parts]
    lbls = {p.stem: p for p in ext.rglob("*.txt")
            if "labels" in [x.lower() for x in p.parts] and "__MACOSX" not in p.parts}
    per_split = defaultdict(list)  # split -> [(img, lbl or None, vid)]
    video_tanpa_manifest = set()
    for im in sorted(imgs):
        m = POLA_LOKAL.match(im.stem)
        if not m:
            fatal.append(f"Nama file tidak sesuai pola V03_000125: {im.name}")
            continue
        vid = m.group(1).upper()
        if vid not in split_video:
            video_tanpa_manifest.add(vid)
            continue
        per_split[split_video[vid]].append((im, lbls.get(im.stem), vid))
    if video_tanpa_manifest:
        fatal.append(f"Video ada gambarnya tapi tidak ada di manifest: {sorted(video_tanpa_manifest)}")
    video_kosong = set(split_video) - {v for s in per_split.values() for _, _, v in s}
    if video_kosong:
        warn.append(f"Video di manifest tapi tidak ada gambarnya: {sorted(video_kosong)}")

    stem_img = {im.stem for im in imgs}
    label_yatim = [s for s in lbls if s not in stem_img]
    if label_yatim:
        warn.append(f"{len(label_yatim)} label tanpa gambar (diabaikan), contoh: {label_yatim[:3]}")

    stat = {s: Counter() for s in SPLITS}
    tanpa_label = 0
    for s, items in per_split.items():
        for im, lb, _ in items:
            if lb is None:
                tanpa_label += 1
                continue
            hit, err = cek_label(lb)
            stat[s].update(hit)
            fatal.extend(err[:5])
    if tanpa_label:
        warn.append(f"{tanpa_label} gambar tanpa file label -> dianggap background (tanpa kendaraan). "
                    "Pastikan memang kosong!")

    if fatal:
        print("\n=== KESALAHAN FATAL (penggabungan dibatalkan) ===")
        for e in fatal[:40]:
            print("  [X]", e)
        if len(fatal) > 40:
            print(f"  ... dan {len(fatal) - 40} lagi")
        for w in warn:
            print("  [!]", w)
        sys.exit(1)

    # ---------- 5. Gabung ----------
    if any((out / "images" / "train").glob("*.*")) and not args.overwrite:
        sys.exit(f"[STOP] {out} sudah berisi data. Tambahkan --overwrite untuk mengulang.")
    for kind in ("images", "labels"):
        for s in SPLITS:
            d = out / kind / s
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)

    # UA-DETRAC -> train saja
    n_uad, stat_uad = 0, Counter()
    for im in sorted((uad / "images" / "train").glob("*.jpg")):
        lb = uad / "labels" / "train" / f"{im.stem}.txt"
        shutil.copy2(im, out / "images" / "train" / im.name)
        shutil.copy2(lb, out / "labels" / "train" / lb.name)
        stat_uad.update(cek_label(lb)[0])
        n_uad += 1

    n_img = Counter()
    for s, items in per_split.items():
        k = args.oversample if s == "train" else 1
        for im, lb, _ in items:
            for rep in range(1, k + 1):
                stem = im.stem if rep == 1 else f"{im.stem}__os{rep}"
                shutil.copy2(im, out / "images" / s / f"{stem}{im.suffix.lower()}")
                dst_lb = out / "labels" / s / f"{stem}.txt"
                if lb is not None:
                    shutil.copy2(lb, dst_lb)
                else:
                    dst_lb.write_text("", encoding="utf-8")
            n_img[s] += 1

    cfg = {"path": out.resolve().as_posix(), "train": "images/train", "val": "images/val",
           "test": "images/test", "names": {i: n for i, n in enumerate(KELAS)}}
    with open(out / "data.yaml", "w", encoding="utf-8") as f:
        f.write("# Dataset gabungan. Kelas = KONTRAK. val/test hanya video YouTube.\n")
        yaml.safe_dump(cfg, f, sort_keys=False)

    # ---------- 6. Statistik ----------
    def baris_kelas(c):
        return "  ".join(f"{KELAS[i]}={c[i]}" for i in range(len(KELAS)))

    vids = {s: sorted({v for _, _, v in per_split.get(s, [])}) for s in SPLITS}
    lok_train_eff = n_img["train"] * args.oversample
    teks = [
        "=== STATISTIK DATASET GABUNGAN ===",
        f"TRAIN : UA-DETRAC {n_uad} gambar + lokal {n_img['train']} gambar x{args.oversample} "
        f"= {n_uad + lok_train_eff} gambar",
        f"        video lokal: {', '.join(vids['train'])}",
        f"        label UA-DETRAC : {baris_kelas(stat_uad)}",
        f"        label lokal (x1): {baris_kelas(stat['train'])}",
        f"VAL   : {n_img['val']} gambar, video {', '.join(vids['val'])}",
        f"        label: {baris_kelas(stat['val'])}",
        f"TEST  : {n_img['test']} gambar, video {', '.join(vids['test'])}",
        f"        label: {baris_kelas(stat['test'])}",
        f"Rasio gambar train UA-DETRAC : lokal (efektif) = {n_uad / max(lok_train_eff, 1):.1f} : 1",
    ]
    for s in ("val", "test"):
        nol = [KELAS[i] for i in range(len(KELAS)) if stat[s][i] == 0]
        if nol:
            warn.append(f"Kelas tanpa contoh di {s}: {nol} -> metrik kelas itu tidak bisa dinilai di {s}")
    if n_uad > 3 * lok_train_eff:
        warn.append("UA-DETRAC > 3x data lokal train. Pertimbangkan --oversample 2/3 "
                    "atau kurangi subset UA-DETRAC (tahap3_saring_subsample.py --target ...)")
    teks += ["", "Peringatan:"] + [f"  [!] {w}" for w in warn] if warn else []
    teks_str = "\n".join(teks)
    print("\n" + teks_str)
    (out / "statistik_gabungan.txt").write_text(teks_str + "\n", encoding="utf-8")
    print(f"\n[OK] Dataset gabungan siap di {out}. Lanjut: python tahap4_cek_kebocoran.py")


if __name__ == "__main__":
    main()
