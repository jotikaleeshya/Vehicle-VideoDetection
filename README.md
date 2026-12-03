# Vehicle Counting: bagian Jotika (data lokal dari video)

Proyek tugas mata kuliah Deep Learning (BINUS). Pipeline akhir:
YOLO (deteksi) → ByteTrack (tracking) → virtual line counting → hitungan per kelas.

Repo ini berisi **kode** untuk bagian Jotika (Tahap 0-4: menyiapkan data lokal dari video).
**Data (video, frame, label, zip) tidak masuk GitHub**; semuanya lewat Google Drive bersama
(`.gitignore` sudah mengatur ini).

## Pembagian

| Jotika | Clarence |
|---|---|
| Pilih dan catat video, ekstrak frame, anotasi, kirim dataset | UA-DETRAC (sudah: 4.000 gambar), gabung dataset, training |
| Pipeline counting + evaluasi vs hitung manual | Analisis error detektor |

Kontrak (jangan diubah): kelas `0 motorcycle, 1 car, 2 bus, 3 truck`; ultralytics `8.4.218`;
pecah per video; **val dan test hanya dari video YouTube**; nama file `V03_000125.jpg`.
Label motor **100% dari video-mu** (gambar UA-DETRAC yang ada motornya sudah dibuang Clarence).

## Struktur

```
scripts/           skrip tiap tahap
docs/              PANDUAN_ANOTASI.md
data/
  sumber_video.csv   <- dicatat di git (kecil, berguna untuk laporan)
  videos/            <- video mentah (TIDAK di git)
  dataset/images/    <- frame (TIDAK di git)
  dataset/labels/    <- label YOLO (TIDAK di git)
dist/              paket hasil, siap upload ke Drive (TIDAK di git)
```

## Langkah 0 — Setup (sekali)

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate

# Laptop tanpa GPU: pasang torch versi CPU dulu (lebih kecil)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts/00_check_env.py
```

Kalau ada `[X]` di hasilnya (misalnya versi ultralytics tidak sama), perbaiki dulu.
Tempel blok "UNTUK CLARENCE" ke chat sebagai konfirmasi.

## Langkah 1 — Pilih video

Target **sekitar 8-10 video berbeda** (±6 train, ±2 val, ±2 test). Jumlah video lebih
penting daripada jumlah frame.

Kriteria:
- **Kamera diam** (CCTV, jembatan penyeberangan, kamera di atas jalan). Bukan dashcam/handheld.
- Sudut dari atas atau diagonal, **minimal 720p**.
- Banyak motor, dan lokasi/kondisi bervariasi (siang/malam, sepi/ramai).
- **Pilih beberapa video yang banyak truknya** (jalan arteri, tol, kawasan industri):
  truk sangat sedikit di UA-DETRAC.
- Utamakan lisensi **Creative Commons (CC BY)** bila ada.

Unduh video sendiri (perhatikan ketentuan YouTube; untuk tugas/riset non-komersial umumnya
dipakai, tapi hak cipta tetap di pengunggah), simpan sebagai `data/videos/V01.mp4`, `V02.mp4`, ...
Jangan menyebarkan video mentah.

Daftarkan **setiap video** di `data/sumber_video.csv` (satu baris per video):

```
video_id,link,kanal,lisensi,split,judul,lokasi,kondisi,tanggal_akses
V01,https://www.youtube.com/watch?v=XXXX,NamaKanal,CC BY,train,Judul video,Jl. Contoh,siang ramai,2026-11-27
```

Isi `split` (train / val / test) **sekarang** dan jangan dipindah-pindah. Satu video hanya
boleh di satu split. Video untuk **test** jangan dipakai untuk apa pun selain evaluasi.

## Langkah 2 — Ekstrak frame (per video)

```bash
python scripts/02_extract_frames.py --video data/videos/V01.mp4 --video-id V01 --max-frames 150
```

- `--max-frames 150` menyebar frame merata sepanjang video. Patokan awal: 100-200 frame
  per video, supaya satu video tidak mendominasi. Naikkan nanti kalau perlu.
- Penyaringan frame mirip (`--diff-threshold`) **mati secara default**. Pada kamera diam,
  kendaraan yang berpindah posisi hanya mengubah sedikit piksel, jadi ambang besar bisa
  membuang hampir semua frame. Pakai hanya kalau banyak frame jalan kosong yang identik, dan
  mulai dari 0.5-1.0.

## Langkah 3 — Pre-label lalu koreksi manual

```bash
python scripts/03_prelabel.py --video-id V01
```

Ini **draf** dari model COCO. Koreksi manual wajib, ikuti **`docs/PANDUAN_ANOTASI.md`**
(skuter listrik, bajaj, angkot, minibus, motor bertumpuk, dll.). Setelah dikoreksi:

```bash
python scripts/preview_labels.py --video-id V01    # lihat kontak-sheet di data/preview/
python scripts/04_check_dataset.py
```

Ulangi langkah 2-3 untuk tiap video.

## Langkah 4 — Paket untuk Clarence (OPER 1)

```bash
python scripts/04_check_dataset.py --final
python scripts/05_make_package.py
```

Hasilnya di `dist/`: `local_dataset.zip`, `split_manifest.csv`, `sumber_video.csv`.
Upload ketiganya ke folder Google Drive bersama, lalu kabari Clarence.

**Cek sebelum kirim:**
- [ ] `04_check_dataset.py --final` tanpa error
- [ ] Tiap video hanya di satu split; ada video train, val, **dan** test
- [ ] Sudah melihat `preview_labels.py` untuk tiap video (bukan hanya satu)
- [ ] `sumber_video.csv`: link, kanal, lisensi terisi semua
- [ ] Hitungan box per kelas wajar (khususnya motorcycle dan truck)

## Push ke GitHub

```bash
git init   # kalau belum
git add .
git status   # pastikan TIDAK ada video, gambar, .pt, atau .zip yang ikut
git commit -m "Toolkit data lokal"
```

## Berikutnya (Tahap 5-6)

Selama Clarence training: bangun pipeline counting (ByteTrack + garis) memakai model COCO
dulu, dan siapkan hitung manual 5-10 menit per video test. Minta Claude melanjutkan ke Tahap 5
setelah paket terkirim.
