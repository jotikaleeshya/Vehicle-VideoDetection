# Panduan hitung manual (ground truth) - Tahap 6

Tujuan: punya angka "yang benar" per video test (V03 dan V10) untuk dibandingkan dengan hitungan sistem di Tahap 8.
Hitung manual **hanya di video test**. Video latih/val tidak perlu.

## 1. Tentukan jendela waktu

- **V03**: seluruh video (±4:51), jadi `--start-sec 0 --end-sec 291`.
- **V10**: pilih **5 menit** yang lalu lintasnya representatif (ada motor, mobil, dan idealnya truck), bukan bagian sepi atau macet total.
  Catat detik mulai dan selesai (misal 600-900).
- Jendela yang sama dipakai untuk sistem (`10_count.py --start-sec ... --end-sec ...`) dan untuk hitung manual.

Buat lembar hitung (nama garis diambil otomatis dari file garis):

```powershell
python scripts/11_make_gt_template.py --video-id V03 --start-sec 0 --end-sec 291
python scripts/11_make_gt_template.py --video-id V10 --start-sec 600 --end-sec 900
```

Hasil: `data\ground_truth\V03_manual.csv` dan `V10_manual.csv`, berisi satu baris per **garis x arah**,
dengan kolom `motorcycle, car, bus, truck` yang kamu isi.

## 2. Aturan menghitung (samakan dengan sistem)

1. **Yang dihitung**: kendaraan yang titik kontaknya dengan jalan (bagian tengah-bawah, area ban) **menyeberangi garis** di dalam jendela waktu.
2. **Garis hanya segmen**: kendaraan yang lewat di luar ujung garis tidak dihitung.
3. **Arah**: `arah_1` = searah panah garis di `data\lines\<VIDEO>_preview.jpg`; `arah_2` = berlawanan.
   - V03 dan V10 (persimpangan): `arah_1` = **keluar** dari persimpangan, `arah_2` = **masuk**.
   - V01: lihat panah di preview, per garis.
4. **Satu kendaraan, satu hitungan per garis**: kalau berhenti lalu maju, atau mundur lalu maju lagi, tetap sekali.
5. **Satu kendaraan melewati dua garis** (misal masuk dari kaki A, keluar lewat kaki B): dihitung di **kedua** garis, sama seperti sistem.
6. **Kelas** (sama dengan aturan label):
   - motorcycle: motor (boncengan tetap **1**)
   - car: mobil pribadi, van, SUV, MPV, pickup, angkot
   - bus: bus, minibus, elf
   - truck: truk, engkel, box
   - **Tidak dihitung**: sepeda (termasuk sepeda listrik), becak, bajaj, gerobak, pejalan kaki, kendaraan parkir.
7. **Kendaraan ragu kelasnya**: pilih yang paling mungkin dan tulis di kolom `catatan` (misal "pickup box, mungkin truck").
8. **Kendaraan yang sedang di antara garis saat jendela mulai atau selesai**: hitung hanya yang menyeberang garis di dalam jendela.

## 3. Cara menghitung (supaya akurat)

- Putar video **pelan (0,5x)** dan **jeda** kalau ramai. Pemutar seperti VLC atau Media Player punya pengaturan kecepatan.
- Hitung **satu garis per putaran** (misal putaran 1: `kaki_kiri`, putaran 2: `kaki_atas`), bukan semua garis sekaligus. Hasilnya jauh lebih akurat.
- Gunakan gambar `data\lines\<VIDEO>_preview.jpg` untuk melihat letak garis. Garis tidak tergambar di video aslinya, jadi cocokkan dengan benda tetap (marka, tiang, tepi jalan).
- Catat tally pakai tanda garis di kertas atau di kolom CSV, lalu masukkan angka akhirnya.
- **Hitung ulang V03 sekali lagi** (putaran kedua, tanpa melihat hasil pertama). Kalau selisih antar-putaran > 5%, aturan kamu belum konsisten; cek lagi bagian yang berbeda. Idealnya Clarence ikut memeriksa satu video.

## 4. Kriteria "cukup baik" (usulan, disepakati dengan Clarence)

Dibandingkan di Tahap 8 per **kelas** (dan per garis x arah untuk diagnosis):

- selisih absolut = |sistem - manual|
- selisih persen = selisih absolut / manual
- **Lolos** kalau selisih persen **<= 15%** (target <= 10%), atau selisih absolut **<= 3 kendaraan** kalau jumlah manual kecil (< 20).

Kelas dengan jumlah manual sangat sedikit (misal bus di V03 dan V10) dilaporkan apa adanya, tapi tidak dijadikan syarat lolos.

## 5. Checklist selesai Tahap 6

- [ ] `windows.csv` berisi jendela V03 dan V10
- [ ] `V03_manual.csv` dan `V10_manual.csv` terisi semua baris (garis x arah x kelas)
- [ ] V03 sudah dihitung dua putaran, selisih <= 5%
- [ ] Batas toleransi disetujui Clarence
