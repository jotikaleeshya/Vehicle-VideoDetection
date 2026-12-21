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