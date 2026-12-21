# Training detektor kendaraan

Dokumen ini menjelaskan bagian deteksi pada pipeline
YOLO (deteksi) → ByteTrack (tracking) → garis virtual (counting): data apa yang dipakai,
bagaimana model dilatih, hasilnya di data validasi, dan error yang ditemukan.
Cara menjalankan skripnya ada di [`training/README.md`](../training/README.md).

## 1. Kelas

| ID | Kelas | Termasuk |
|---|---|---|
| 0 | motorcycle | motor (kotak hanya motornya) |
| 1 | car | mobil, van, SUV, pickup, angkot |
| 2 | bus | bus, minibus/elf |
| 3 | truck | truk, engkel, truk box |

Tidak diberi label (dianggap background): sepeda, sepeda listrik, becak, bajaj, gerobak.

## 2. Data

### UA-DETRAC (hanya untuk train)

UA-DETRAC adalah dataset CCTV jalan raya, tapi **tidak punya kelas motor**. Langkah yang dilakukan:

1. **Konversi XML → format YOLO** (`tahap2_konversi_detrac.py`). Dari 60 sequence, diambil tiap
   frame ke-5 karena frame berurutan hampir identik, sehingga diperoleh **16.439 gambar**.
   Area "ignored region" diisi abu-abu, dan kotak yang lebih dari 50% berada di area itu dibuang.
2. **Buang gambar yang ada motor/sepeda tak berlabel** (`tahap3_cek_motor_detrac.py`,
   `tahap3_saring_subsample.py`). Motor di UA-DETRAC tidak berlabel, jadi kalau gambarnya dipakai,
   model akan belajar bahwa motor itu background. Model COCO dipakai untuk mendeteksi motor/sepeda:
   **1.564 gambar dibuang**, sisa 14.875 gambar bersih.
3. **Subsample 2.000 gambar** secara merata dari 59 video (20–95 gambar per video). Semua 663 gambar
   bersih yang berisi truck selalu diikutkan karena truck langka di UA-DETRAC.

Label UA-DETRAC yang dipakai: car 13.210, bus 928, truck 677, motorcycle 0.

### Data lokal (video YouTube, dari Jotika)

Frame dari 10 video, dianotasi manual. Split **per video** supaya tidak ada kebocoran:

| Split | Video | Keterangan |
|---|---|---|
| train | V01, V02, V04, V06, V08, V09 | ditambah UA-DETRAC |
| val | V05, V07 | hanya video YouTube |
| test | V03, V10 | hanya video YouTube, tidak dipakai saat training |

Semua label motor berasal dari data lokal. Gambar lokal train digandakan 2× (`--oversample 2`)
supaya tidak tenggelam oleh UA-DETRAC.

### Dataset gabungan (label V2)

| Split | Gambar | motorcycle | car | bus | truck |
|---|---|---|---|---|---|
| train | 3.506 (2.000 UA-DETRAC + 753 lokal × 2) | 5.595 (lokal) | 13.210 + 8.881 | 928 + 457 | 677 + 1.188 |
| val | 152 | 1.391 | 1.315 | 25 | 178 |
| test | 346 | 724 | 2.336 | 0 | 38 |

Angka label lokal dihitung sekali (belum dikali 2). `tahap4_cek_kebocoran.py` memastikan setiap
video hanya ada di satu split, UA-DETRAC hanya di train, tidak ada gambar identik antar split,
dan setiap gambar punya label. Hasilnya: **LOLOS**.

Catatan: test **tidak punya bus**, jadi kelas bus tidak bisa dinilai di test.

## 3. Pengaturan training

Sama untuk model v1 dan v2:

| Pengaturan | Nilai |
|---|---|
| Model awal | YOLO26s, pretrained COCO |
| Ukuran gambar | 1280 (motor di video CCTV kecil) |
| Epoch | maks 100, **EarlyStopping patience 25** |
| Batch | 6 (otomatis ±70% VRAM pada v1, ditulis eksplisit pada v2) |
| Seed | 0 |
| Pemilihan `best.pt` | berdasarkan metrik **val** |
| Perangkat | RTX 5060 Ti 16 GB, ultralytics 8.4.218, torch 2.11.0+cu128 |

## 4. Model v1 dan v2

- **v1**: dilatih dengan label lokal versi pertama. Terbaik di epoch 7, berhenti di epoch 32.
- **v2**: dilatih dengan **label V2**, yaitu label lokal yang diperbaiki Jotika setelah analisis error
  (konsistensi truck/van/pickup dan bajaj). Pengaturan dan subset UA-DETRAC sama persis.
  Terbaik di epoch 10, berhenti di epoch 35, durasi ±78 menit.

Kedua model berhenti karena **EarlyStopping**: metrik val tidak membaik selama 25 epoch berturut-turut.
Ini perilaku normal, bukan error. Model sudah mencapai performa terbaiknya di awal, lalu mulai
menghafal data train (overfitting), sehingga `best.pt` yang disimpan adalah epoch terbaik di val.

### Hasil di val

Agar adil, **kedua model dievaluasi dengan label val V2**.

| Kelas | v1 P / R | v1 mAP50 | v2 P / R | v2 mAP50 |
|---|---|---|---|---|
| semua | 0.744 / 0.646 | 0.739 | 0.754 / 0.648 | 0.731 |
| motorcycle | 0.812 / 0.722 | 0.822 | 0.743 / 0.768 | 0.801 |
| car | 0.801 / 0.843 | 0.873 | 0.703 / 0.851 | 0.831 |
| bus (25 kotak) | 0.926 / 0.520 | 0.754 | 0.852 / 0.520 | 0.768 |
| truck | 0.436 / 0.500 | 0.508 | 0.717 / 0.455 | 0.522 |

File: `data/hasil_evaluasi/model_v2/perbandingan_v1_v2_val.csv`. Hasil v1 dengan label val lama ada di
`data/hasil_evaluasi/baseline/hasil_val_per_kelas.csv` (angkanya berbeda karena labelnya berbeda).

Cara membaca:

- Secara keseluruhan kedua model **hampir setara** (mAP50 0.739 vs 0.731).
- Precision truck v2 naik jauh (0.44 → 0.72) karena v2 belajar definisi truck yang baru: van/pickup
  masuk car. Gantinya, recall truck turun sedikit dan precision car turun.
- Precision dan recall dari YOLO diukur pada **satu** nilai confidence (yang membuat F1 rata-rata
  tertinggi), jadi bisa berubah banyak antar model. mAP tidak bergantung pada threshold, jadi lebih
  stabil untuk membandingkan model.
- Deteksi objek **tidak punya metrik "accuracy"** (true negative tidak bisa dihitung). Untuk akurasi
  proyek dipakai akurasi **counting**, lihat [`HASIL_EVALUASI.md`](HASIL_EVALUASI.md).

## 5. Analisis error (val)

`tahap7_analisis_error.py` mencocokkan setiap kotak label dengan prediksi (IoU ≥ 0.5), lalu
mengelompokkan error: kelas tertukar, kotak meleset, terlewat, dan salah deteksi.
Temuan utama pada model v1:

1. **Domain shift**: V05 (val) berasal dari India dan V03 (test) dari Thailand, sedangkan train
   tidak punya video dari kedua negara itu. Bajaj sering terdeteksi sebagai car.
2. **Label truck/van/pickup tidak konsisten** antar video. Inilah yang diperbaiki di label V2.
3. **Motor yang terlewat sebagian besar memang tidak terdeteksi**, bukan karena kotaknya meleset
   (kategori kotak meleset hanya ±5%). Satu motor yang **parkir** di V07 menyumbang 87 kotak
   terlewat karena muncul di banyak frame.
4. Objek diam yang muncul berulang di banyak frame membuat error val terlihat lebih besar daripada
   dampaknya ke counting, karena counting hanya menghitung kendaraan yang menyeberangi garis.

Keputusan tim: bajaj tetap background, van/pickup masuk car, dan performa di video luar Indonesia (India, Thailand) ditulis
sebagai **keterbatasan** di laporan.

## 6. Keterbatasan

- Val kecil (152 gambar, bus hanya 25 kotak), jadi selisih metrik yang kecil bisa jadi hanya noise.
- Tidak ada video India atau Thailand di train.
- Test (V03, V10) diuji dengan **dua model** (v1 dan v2). Pemilihan model sebaiknya tetap berdasarkan
  hasil val, bukan test.

## 7. File model

`best.pt` (v1) dan `best_v2.pt` (v2) disimpan di Google Drive tim, tidak di git. Konfigurasi lengkap
dan kurva training v2 ada di `data/hasil_evaluasi/model_v2/` (`args.yaml`, `results.csv`, `results.png`).
