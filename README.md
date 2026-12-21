# Vehicle Counting: deteksi dan hitung kendaraan dari video lalu lintas

Proyek tugas mata kuliah Deep Learning (BINUS). Sistem ini menghitung kendaraan yang lewat di video
lalu lintas, **per jenis kendaraan dan per arah**, dari kamera yang diam (CCTV atau kamera di atas jalan).

## 1. Cara kerja

```
video → YOLO (deteksi) → ByteTrack (tracking) → garis virtual (counting) → hitungan per kelas & arah
```

1. **Deteksi**: model YOLO26s hasil training sendiri mendeteksi kendaraan di setiap frame.
2. **Tracking**: ByteTrack memberi ID yang sama pada kendaraan yang sama dari frame ke frame.
3. **Counting**: kendaraan dihitung satu kali saat titik bawahnya menyeberangi garis virtual.
   Arah ditentukan dari sisi garis yang dilewati, dan kelas akhir ditentukan dengan voting
   sepanjang track.
4. **Evaluasi**: hasil sistem dibandingkan dengan hitung manual. Batas lolos: selisih ≤ 15% per
   kelas, atau selisih ≤ 3 kendaraan kalau hitungan manual < 20.

## 2. Kelas

| ID | Kelas | Termasuk |
|---|---|---|
| 0 | motorcycle | motor |
| 1 | car | mobil, van, SUV, pickup, angkot |
| 2 | bus | bus, minibus/elf |
| 3 | truck | truk, engkel, truk box |

Sepeda, sepeda listrik, becak, bajaj, dan gerobak tidak dihitung. Aturan lengkap ada di
[`docs/PANDUAN_ANOTASI.md`](docs/PANDUAN_ANOTASI.md).

Kontrak (jangan diubah): urutan kelas di atas; `ultralytics==8.4.218`; split **per video**;
val dan test hanya dari video YouTube; nama file frame `V03_000125.jpg`.

## 3. Tim

| Anggota | Bagian |
|---|---|
| Jotika | data lokal dari video (pilih video, ekstrak frame, anotasi), pipeline counting, hitung manual, evaluasi |
| Clarence | data UA-DETRAC, penggabungan dataset, training detektor, analisis error |
| Aika | README dan dokumentasi repo, arsip hasil evaluasi model v2 |
| Kezia | panduan counting, ringkasan hasil evaluasi, arsip hasil evaluasi baseline |

## 4. Struktur repo

```
scripts/                 pipeline data lokal + counting (00-12)
training/                training detektor (tahap0-7, dijalankan di folder kerja terpisah)
docs/                    panduan dan penjelasan (lihat bagian 6)
data/
  sumber_video.csv       daftar video, link, lisensi, split
  lines/                 garis virtual per video (<VIDEO_ID>.json)
  ground_truth/          hitung manual (<VIDEO_ID>_manual.csv, _manual_v2.csv) + windows.csv
  results/               hasil counting per video (summary, events, meta, comparison)
  hasil_evaluasi/        arsip evaluasi: baseline/ (model v1) dan model_v2/
  videos/                video mentah            (TIDAK di git)
  dataset/               frame + label YOLO      (TIDAK di git)
models/                  best.pt                 (TIDAK di git, ambil dari Google Drive)
```

Video, gambar, dataset, dan model (`.pt`) tidak masuk git. Semuanya ada di Google Drive tim.

## 5. Setup

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate

# Tanpa GPU: pasang torch versi CPU dulu
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts/00_check_env.py
```

Kalau ada `[X]` di hasil cek (misalnya versi ultralytics berbeda), perbaiki dulu.

## 6. Alur kerja dan panduan

| Tahap | Isi | Panduan |
|---|---|---|
| Data lokal | pilih video, ekstrak frame, pre-label, koreksi, paket dataset | [`docs/PANDUAN_DATA_LOKAL.md`](docs/PANDUAN_DATA_LOKAL.md), [`docs/PANDUAN_ANOTASI.md`](docs/PANDUAN_ANOTASI.md), [`docs/PANDUAN_CVAT.md`](docs/PANDUAN_CVAT.md) |
| Training | UA-DETRAC + data lokal → `best.pt` | [`training/README.md`](training/README.md), [`docs/TRAINING.md`](docs/TRAINING.md) |
| Garis + counting | `09_pick_line.py`, `10_count.py` | [`docs/PANDUAN_COUNTING.md`](docs/PANDUAN_COUNTING.md) |
| Hitung manual | `11_make_gt_template.py` | [`docs/PANDUAN_HITUNG_MANUAL.md`](docs/PANDUAN_HITUNG_MANUAL.md) |
| Evaluasi | `12_compare.py` | [`docs/PANDUAN_COUNTING.md`](docs/PANDUAN_COUNTING.md), [`docs/HASIL_EVALUASI.md`](docs/HASIL_EVALUASI.md) |

Contoh menjalankan counting di video test dengan model hasil training:

```bash
python scripts/10_count.py --video data/videos/V03.mp4 --video-id V03 --model models/best.pt \
    --imgsz 1280 --iou 0.5 --agnostic-nms --device 0 --save-video
python scripts/12_compare.py --video-id V03 --gt-suffix _v2
```

## 7. Ringkasan hasil

Hitungan sistem vs hitung manual, total semua garis dan arah. LOLOS = selisih ≤ 15%, atau ≤ 3
kendaraan kalau hitungan manual < 20.

| Video (split) | Model | motorcycle | car | bus | truck |
|---|---|---|---|---|---|
| V05 (val) | v1 | LOLOS | LOLOS | LOLOS | LOLOS |
| V07 (val) | v1 | LOLOS | LOLOS | LOLOS | LOLOS |
| V03 (test) | v1 | TIDAK | TIDAK | LOLOS | LOLOS |
| V03 (test) | v2 | TIDAK | TIDAK | LOLOS | LOLOS |
| V10 (test) | v1 | LOLOS | TIDAK | LOLOS | TIDAK |
| V10 (test) | v2 | LOLOS | TIDAK | LOLOS | LOLOS |

Test memakai hitung manual versi 2 (`_manual_v2.csv`). Angka lengkap, penjelasan, dan
keterbatasannya ada di [`docs/HASIL_EVALUASI.md`](docs/HASIL_EVALUASI.md). Metrik detektor (mAP)
ada di [`docs/TRAINING.md`](docs/TRAINING.md).
