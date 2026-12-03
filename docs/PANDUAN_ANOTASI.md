# Panduan Anotasi (bagian Jotika)

Sumber aturan: `keputusan_proyek.md` di Google Drive bersama (bagian 2 dan 3). Kalau ada
beda dengan file ini, **file di Drive yang benar**. Semua keputusan disetujui Clarence dan
Jotika pada 25 Nov 2026.

## Kelas (urutan = ID, jangan diubah)

| ID | Nama | Termasuk |
|---|---|---|
| 0 | motorcycle | semua sepeda motor **bermesin (berpelat nomor)**, termasuk yang berboncengan |
| 1 | car | sedan, SUV, MPV, van, pickup kecil, **angkot/mikrolet**, pickup bak terbuka (L300, Grand Max pickup) |
| 2 | bus | bus besar dan sedang, **minibus / elf / bus kecil** |
| 3 | truck | truk ringan sampai berat, **truk box kecil (engkel)** |

## Yang TIDAK dilabel (biarkan jadi background)

- **Semua sepeda, termasuk SEMUA sepeda listrik** (model sepeda maupun model skuter)
- Becak, gerobak
- Bajaj / bemo
- Pejalan kaki dan pengendara yang berdiri sendiri (bukan kelas kita)

## Aturan umum

1. **Semua kendaraan di tiap frame wajib dilabel**, termasuk motor yang bertumpuk atau
   tertutup sebagian. Satu kendaraan yang terlewat membuat model belajar "itu bukan
   kendaraan". Ini aturan paling penting.
2. **Terpotong di tepi frame:** label kalau yang terlihat sekitar **50% atau lebih**.
3. **Sangat kecil atau jauh:** label **kalau jenisnya masih jelas**. Kalau tidak bisa
   dibedakan motor atau sepeda listrik, jangan dilabel.
4. Satu kendaraan = satu box. Motor berboncengan = satu box `motorcycle`.
5. Frame tanpa kendaraan boleh ada. File label-nya dibiarkan **kosong** (file `.txt` kosong).
6. Konsisten dalam satu hal: ukuran box (lihat poin "Belum disepakati" di bawah).

## Hasil pre-label COCO yang SERING salah (cek satu per satu)

| Gejala di draf | Perbaikan |
|---|---|
| Skuter listrik / sepeda listrik diberi `motorcycle` | **Hapus** (aturan: semua sepeda listrik tidak dilabel) |
| Bajaj diberi `car` atau `motorcycle` | **Hapus** |
| Angkot diberi `bus` atau `truck` | Ganti jadi `car` |
| Minibus / elf diberi `car` atau `truck` | Ganti jadi `bus` |
| Pickup bak terbuka diberi `truck` | Ganti jadi `car` |
| Truk engkel diberi `car` | Ganti jadi `truck` |
| Motor bertumpuk hanya terdeteksi satu | **Tambah** box untuk yang terlewat |
| Satu kendaraan punya dua box (misalnya `car` dan `truck`) | Hapus yang salah, sisakan satu |
| Sepeda biasa atau gerobak diberi kelas apa pun | **Hapus** |

## Belum disepakati (bicarakan dengan Clarence, lalu catat di keputusan_proyek.md)

- **Apakah box motor mencakup pengendaranya?** Pre-label COCO biasanya mengikuti badan
  motor, kadang ikut pengendara. Yang penting **satu cara untuk semua video**. Kalau Clarence
  belum punya pilihan, usulan: ikuti hasil pre-label lalu rapikan agar konsisten (box
  mencakup motor dan pengendara yang duduk di atasnya).
- **Batas toleransi selisih hitungan** per kelas (baris terakhir di log keputusan masih kosong).

## Alur kerja koreksi yang disarankan

1. Jalankan `scripts/03_prelabel.py` untuk satu video.
2. Impor frame + label draf ke CVAT atau Roboflow (format YOLO). Cek dokumentasi tool
   untuk format impor yang tepat; `data/dataset/classes.txt` memuat urutan kelas.
3. Koreksi berdasarkan tabel di atas. Kerjakan **satu video sampai selesai**, jangan loncat-loncat.
4. Ekspor kembali ke format YOLO dan timpa isi `data/dataset/labels/` (nama file harus
   tetap sama dengan nama gambar).
5. Jalankan `scripts/preview_labels.py --video-id V0X` dan lihat hasilnya dengan mata.
6. Jalankan `scripts/04_check_dataset.py`.

> Jangan jalankan `03_prelabel.py --overwrite` pada video yang sudah dikoreksi. Tanpa
> `--overwrite`, skrip melewati label yang sudah ada sehingga koreksimu aman.
