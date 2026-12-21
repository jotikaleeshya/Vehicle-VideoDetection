# Panduan counting dan evaluasi (Tahap 5-8)

Panduan ini menjelaskan cara menghitung kendaraan di sebuah video dengan model hasil training, lalu
membandingkan hasilnya dengan hitung manual. Semua perintah dijalankan dari folder utama repo.

Yang perlu disiapkan:

- Video di `data/videos/<VIDEO_ID>.mp4` (ambil dari Google Drive, tidak ada di git).
- Model di `models/best.pt` (ambil dari Google Drive). Urutan kelas model harus
  `0 motorcycle, 1 car, 2 bus, 3 truck`. Kalau tidak sesuai, `10_count.py` akan berhenti.
- Environment sesuai bagian Setup di [`README.md`](../README.md).

## 1. Tentukan garis hitung (`09_pick_line.py`)

Garis virtual digambar di kode, jadi tidak perlu ada marka jalan.

```bash
python scripts/09_pick_line.py --video data/videos/V03.mp4 --video-id V03
```

Di jendela yang terbuka:

| Tombol | Fungsi |
|---|---|
| klik kiri 2 titik | 1 garis (titik 1 → titik 2) |
| `u` | batalkan titik/garis terakhir |
| `r` | ulang dari awal |
| `,` / `.` | mundur / maju 2 detik untuk memilih frame yang lebih jelas |
| `s` | simpan dan keluar |
| `q` | keluar tanpa menyimpan |

Hasilnya `data/lines/<VIDEO_ID>.json` (koordinat garis dalam piksel video asli) dan gambar cek
`data/lines/<VIDEO_ID>_preview.jpg`. Panah di gambar cek menunjukkan **`arah_1`**; arah sebaliknya
adalah **`arah_2`**.

> Garis untuk V01, V03, V05, V07, dan V10 sudah final. **Jangan diubah**, karena hitung manual
> dibuat berdasarkan garis yang sama.

## 2. Jalankan counting (`10_count.py`)

Pengaturan yang dipakai untuk hasil di repo ini:

```bash
# V03: seluruh video
python scripts/10_count.py --video data/videos/V03.mp4 --video-id V03 --model models/best.pt \
    --imgsz 1280 --iou 0.5 --agnostic-nms --device 0 --save-video

# V10: jendela 5 menit (detik 510-810)
python scripts/10_count.py --video data/videos/V10.mp4 --video-id V10 --model models/best.pt \
    --imgsz 1280 --iou 0.5 --agnostic-nms --device 0 --start-sec 510 --end-sec 810 --save-video
```

Argumen penting:

| Argumen | Default | Keterangan |
|---|---|---|
| `--model` | `yolo26s.pt` (COCO) | isi `models/best.pt` untuk model hasil training |
| `--conf` | 0.2 | ambang confidence. **Jangan diubah** untuk video test |
| `--imgsz` | 960 | pakai **1280**, sama dengan saat training |
| `--iou` | 0.7 | ambang NMS; hasil di repo memakai 0.5 |
| `--agnostic-nms` | mati | NMS lintas kelas, supaya 1 kendaraan tidak dapat 2 kotak beda kelas |
| `--device` | `cpu` | `0` untuk GPU |
| `--start-sec`, `--end-sec` | seluruh video | jendela waktu; harus sama dengan jendela hitung manual |
| `--vid-stride` | 1 | proses tiap N frame; lebih cepat tapi kurang akurat |
| `--anchor` | `bottom` | titik yang dicek menyeberang garis: bawah kotak (ban) |
| `--deadband` | 3 | abaikan getaran dalam N piksel dari garis |
| `--min-hits` | 3 | track harus terlihat minimal N frame sebelum dihitung |
| `--save-video` | mati | simpan `overlay.mp4` |
| `--out-dir` | `data/results/<VIDEO_ID>` | folder hasil |

> **Aturan video test (V03, V10):** jalankan dengan pengaturan di atas dan jangan menyetel ulang
> `conf` atau argumen lain berdasarkan hasil test. Menyetel berdasarkan test membuat hasil evaluasi
> tidak jujur.

## 3. Hitung manual dan bandingkan (`11_make_gt_template.py`, `12_compare.py`)

Cara mengisi hitung manual ada di [`PANDUAN_HITUNG_MANUAL.md`](PANDUAN_HITUNG_MANUAL.md).
Setelah lembar manual terisi:

```bash
python scripts/12_compare.py --video-id V03                    # pakai V03_manual.csv
python scripts/12_compare.py --video-id V03 --gt-suffix _v2    # pakai V03_manual_v2.csv
python scripts/12_compare.py --video-id V03 --results-name V03_baseline --gt-suffix _v2
```

- `--gt-suffix _v2` memakai hitung manual versi 2.
- `--results-name` memilih folder hasil lain di `data/results/`, misalnya hasil model lama
  (`V03_baseline`).
- Sistem hanya menghitung kejadian di dalam jendela waktu yang tercatat di
  `data/ground_truth/windows.csv`, jadi jendela manual boleh lebih pendek dari jendela yang
  dijalankan sistem.

Kriteria **LOLOS** per baris: selisih ≤ 15%, atau selisih ≤ 3 kendaraan kalau hitungan manual < 20.
Bisa diubah dengan `--tol-pct`, `--tol-abs`, dan `--small`, tapi untuk laporan tetap pakai default.

## 4. Arti file hasil

Semua ada di `data/results/<VIDEO_ID>/`.

| File | Isi |
|---|---|
| `summary.csv` | jumlah per garis × arah × kelas, ditambah baris `SEMUA` (total semua garis) |
| `events.csv` | satu baris per kendaraan yang menyeberang: `track_id`, `garis`, `arah`, `kelas`, `frame`, `detik` |
| `meta.json` | pengaturan yang dipakai (model, conf, iou, imgsz, jendela waktu, jumlah frame, durasi proses). **Cek file ini dulu** sebelum memakai angka hasil |
| `comparison.csv` | hasil `12_compare.py` dengan hitung manual versi 1 |
| `comparison_v2.csv` | hasil `12_compare.py` dengan hitung manual versi 2 |
| `overlay.mp4` | video dengan garis, kotak, ID track, dan hitungan berjalan (tidak di git) |

Kolom `comparison*.csv`:

| Kolom | Arti |
|---|---|
| `manual` | hitungan manual |
| `sistem` | hitungan sistem |
| `selisih` | sistem − manual (negatif = sistem kurang menghitung) |
| `persen` | \|selisih\| / manual × 100; kosong kalau manual = 0 |
| `hasil` | `LOLOS` atau `TIDAK` |

Untuk akurasi per kelas di laporan: **akurasi counting = 100% − persen**.
Contoh: manual 207, sistem 191 → selisih 16 (8%) → akurasi 92%.

Penjelasan hasil yang sudah ada ada di [`HASIL_EVALUASI.md`](HASIL_EVALUASI.md).
