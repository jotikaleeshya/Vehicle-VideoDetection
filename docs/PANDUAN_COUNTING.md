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

