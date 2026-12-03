# Panduan CVAT (koreksi label draf)

Alur singkat:

```
03_prelabel.py  ->  06_make_cvat_zip.py  ->  [CVAT: impor, koreksi, ekspor]  ->  07_import_cvat_labels.py  ->  04_check_dataset.py
```

> Panduan ini disusun dari dokumentasi CVAT, bukan dari mencoba langsung akunmu. Nama menu
> bisa sedikit berbeda di versi terbaru. Kalau ada yang tidak cocok, ikuti yang tampil di
> layar dan kabari Claude.

Aturan anotasi yang dipakai: `docs/PANDUAN_ANOTASI.md`.

---

## A. Daftar akun

1. Buka **cvat.ai** dan daftar (Try for free / Sign up), lalu verifikasi email.
2. Masuk ke **app.cvat.ai**.
3. Paket gratis ("Free") cukup. Batasnya berbeda antar sumber; salah satunya menyebut
   sekitar **1 proyek, 3 task, 1 GB**. Cek halaman harga (cvat.ai/pricing) untuk angka
   terbaru, karena ini menentukan cara kamu membagi paket di langkah C.

## B. Buat project dan label (URUTAN PENTING)

1. **Projects** -> tombol **+** -> **Create a new project**. Nama bebas, misalnya `vehicle-counting`.
2. Tambahkan 4 label **persis seperti ini dan dalam urutan ini**, tipe **Rectangle**:

   | Urutan | Nama label |
   |---|---|
   | 1 | `motorcycle` |
   | 2 | `car` |
   | 3 | `bus` |
   | 4 | `truck` |

   Huruf kecil semua, tanpa spasi. Urutan ini menentukan ID kelas saat ekspor
   (0, 1, 2, 3). Kalau terbalik, semua label salah kelas. Skrip `07` akan menolak ekspor
   yang urutannya berbeda, tapi lebih baik benar sejak awal.
3. Klik **Submit & Open**.

## C. Buat paket impor

Pastikan pre-label sudah selesai (`python scripts/03_prelabel.py --conf 0.15 --imgsz 1280`).

**Uji dulu dengan satu video kecil:**
```powershell
python scripts/06_make_cvat_zip.py --video-id V01 --out dist/cvat_V01.zip
```

Satu zip yang diimpor menjadi **satu task**. Karena paket gratis membatasi jumlah task:
- Setelah uji coba, **hapus task uji coba** di CVAT supaya kuotanya kembali, lalu impor semua sekaligus.
- Paket semua video: `python scripts/06_make_cvat_zip.py`. Kalau skrip memperingatkan ukuran
  melebihi batas penyimpanan, pecah jadi beberapa zip dengan `--video-id` (misalnya
  V01-V05 dan V06-V10), dan ingat batas jumlah task.

## D. Impor ke project

1. Buka project -> menu titik tiga (**Actions**) -> **Import dataset**.
2. Pilih format **Ultralytics YOLO Detection 1.0**.
3. Unggah zip dari langkah C. Tunggu proses selesai.
4. Akan muncul **task baru** berisi gambar dan kotak draf.
5. Buka task -> buka **job** -> pastikan:
   - Kotak draf tampil di gambar.
   - Daftar label di panel kanan: motorcycle, car, bus, truck (sesuai urutan).

Kalau CVAT memprotes label tidak cocok, nama label di project harus sama persis dengan
`data.yaml` (huruf kecil: motorcycle, car, bus, truck).

## E. Koreksi

Ikuti tabel koreksi di `docs/PANDUAN_ANOTASI.md`. Ringkasnya:
- **Tambah** kotak untuk kendaraan yang terlewat (terutama motor).
- **Ganti kelas** yang salah (mobil terdeteksi truk, angkot, minibus, dll.).
- **Hapus** kotak pada sepeda, sepeda listrik, becak, bajaj, gerobak.
- **Semua kendaraan di tiap frame harus berkotak**, termasuk yang parkir atau antre.

Tips:
- Buka daftar pintasan keyboard dari menu CVAT (biasanya **F1**). Hafalkan pintasan untuk
  menggambar kotak, pindah frame, mengganti label, dan menghapus.
- **Simpan sering** (biasanya **Ctrl+S**). CVAT juga menyimpan otomatis berkala, tapi jangan
  mengandalkannya.
- Kerjakan **satu video sampai selesai** sebelum pindah, dan istirahat berkala supaya
  konsisten (kelelahan membuat kelas tertukar).
- Tidak perlu mengubah nama gambar di CVAT. Nama file harus tetap `V03_000125.jpg` dst.

## F. Ekspor hasil koreksi

1. Dari task (atau project): menu titik tiga -> **Export dataset**.
2. Format: **Ultralytics YOLO Detection 1.0**.
3. **Save images**: matikan. Paket gratis hanya mengizinkan ekspor anotasi, dan kita memang
   hanya butuh label (gambarnya sudah ada di laptopmu).
4. Unduh zip-nya dan taruh di folder `dist/`, misalnya `dist/export_cvat.zip`.

## G. Masukkan label kembali ke dataset

```powershell
# 1) Periksa dulu (tidak mengubah apa pun)
python scripts/07_import_cvat_labels.py --zip dist/export_cvat.zip --dry-run

# 2) Kalau ringkasannya masuk akal, jalankan sungguhan
python scripts/07_import_cvat_labels.py --zip dist/export_cvat.zip
```

Skrip ini:
- **Menolak** zip kalau urutan kelas di `data.yaml` ekspor berbeda dari kontrak.
- **Mencadangkan** label lama ke `data/dataset/labels_backup_<waktu>/`.
- Untuk video yang **ada di ekspor**, frame yang tidak muncul di ekspor dianggap tanpa kendaraan dan dibuat file label **kosong** (CVAT bisa tidak menulis file untuk frame tanpa anotasi). Video yang **tidak ada di ekspor tidak disentuh sama sekali**.

Setelah itu:
```powershell
python scripts/preview_labels.py --video-id V01
python scripts/04_check_dataset.py
```

> Jangan jalankan `03_prelabel.py --overwrite` setelah label dikoreksi. Itu akan menimpa
> kerja kerasmu.

## H. Masalah umum

| Masalah | Penyebab / solusi |
|---|---|
| Skrip 07: "URUTAN/NAMA KELAS BERBEDA" | Urutan label di project CVAT salah. Perbaiki urutan, ekspor ulang. |
| Impor gagal karena kuota | Hapus task lama atau pecah paket (`--video-id`). Cek batas di cvat.ai/pricing. |
| Kotak tidak muncul setelah impor | Cek format impor: harus Ultralytics YOLO Detection 1.0, bukan YOLO 1.1. |
| `04_check_dataset.py`: gambar belum punya label | Jalankan skrip 07 (membuat label kosong), atau ada gambar yang belum diekspor. |
| Ekspor berisi lebih sedikit gambar | Task di CVAT hanya berisi video yang kamu masukkan ke zip; ekspor per task. |
