# training/ — training detektor (bagian Clarence)

Skrip untuk menyiapkan data UA-DETRAC, menggabungkannya dengan data lokal dari video YouTube,
melatih YOLO, dan menganalisis error detektor. Penjelasan metode dan hasilnya ada di
[`docs/TRAINING.md`](../docs/TRAINING.md).

Hasil akhirnya adalah `best.pt` (kelas `0 motorcycle, 1 car, 2 bus, 3 truck`) yang dipakai
`scripts/10_count.py` untuk counting.

## Penting sebelum menjalankan

- **Jalankan dari folder kerja terpisah**, bukan dari dalam repo ini. Salin semua file di folder ini
  ke folder kerja (misalnya `C:\proyek-kendaraan`). Semua skrip memakai folder tempat skrip itu
  berada sebagai folder proyek, lalu menulis data ke `data\` dan hasil training ke `runs\` di sana.
- Data (UA-DETRAC, dataset gabungan, gambar) dan model (`.pt`) **tidak masuk git**. Model ada di
  Google Drive tim.
- Butuh GPU NVIDIA. Versi yang dipakai ada di `versi_library.txt`
  (Python 3.12, torch 2.11.0+cu128, **ultralytics 8.4.218**, sama dengan `requirements.txt`).

## Setup (sekali, PowerShell)

```powershell
cd C:\proyek-kendaraan
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics==8.4.218
```

Kalau aktivasi venv gagal, panggil Python venv langsung:
`& "C:\proyek-kendaraan\.venv\Scripts\python.exe" nama_skrip.py`.

## Urutan menjalankan

| Tahap | Perintah | Hasil |
|---|---|---|
| 0. Cek GPU | `python tahap0_cek_gpu.py` | `versi_library.txt` |
| 0. Tes inferensi | `python tahap0_tes_inferensi.py` | `runs\detect\predict*` |
| 1. Struktur folder | `python tahap1_struktur.py` | folder `data\...` + `data.yaml` |
| 2. Konversi UA-DETRAC | `python tahap2_konversi_detrac.py` | `data\ua_detrac_yolo\` (XML → YOLO, tiap frame ke-5) |
| 2. Cek visual | `python tahap2_cek_visual.py` | `data\ua_detrac_yolo\_cek_visual\_grid.jpg` |
| 3. Ukur motor tak berlabel | `python tahap3_cek_motor_detrac.py --conf 0.25` | `coco_cek_motor.csv` |
| 3. Saring + subsample | `python tahap3_saring_subsample.py --target 2000` | `data\ua_detrac_subset\` |
| 4. Gabung dengan data lokal | `python tahap4_impor_gabung.py --oversample 2 --overwrite` | `data\merged\` + `statistik_gabungan.txt` |
| 4. Cek kebocoran | `python tahap4_cek_kebocoran.py` | harus **LOLOS** |
| 5. Uji jalan (opsional) | `python tahap5_uji_jalan.py` | cek batch & waktu per epoch, angkanya **jangan** dipakai di laporan |
| 5. Training | `python tahap5_train.py --name <nama_run> --batch 6` | `runs\train\<nama_run>\weights\best.pt` |
| 7. Analisis error (val) | `python tahap7_analisis_error.py --run <nama_run>` | `analisis_error\<nama_run>\` |

Catatan per tahap:

- **Tahap 2**: data mentah UA-DETRAC (gambar + XML anotasi train) ditaruh di `data\raw\ua-detrac\`.
  Kalau letak XML berbeda, pakai `--anno-dir`.
- **Tahap 4**: taruh dulu `local_dataset.zip` dan `split_manifest.csv` dari Jotika (Google Drive) di
  `data\local\`. Skrip berhenti kalau ada kelas salah, nama file salah, atau satu video ada di lebih
  dari satu split.
- **Tahap 5**: kalau training terputus, lanjutkan dengan `python tahap5_train.py --name <nama_run> --resume`.
  Skrip menolak menimpa run yang sudah punya `last.pt`. Split **test tidak disentuh** di sini.
- **Tahap 7**: hanya memakai data **val**, bukan test.

Setelah training, salin `runs\train\<nama_run>\weights\best.pt` ke `models\` di repo counting
(folder `models\` tidak masuk git), lalu jalankan `scripts/10_count.py` dengan `--imgsz 1280`.
