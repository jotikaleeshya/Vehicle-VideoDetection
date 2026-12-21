# Hasil evaluasi counting

Dokumen ini menjelaskan isi folder hasil evaluasi dan cara membaca angkanya. Cara menjalankan
evaluasi ada di [`PANDUAN_COUNTING.md`](PANDUAN_COUNTING.md); metrik detektor (mAP) ada di
[`TRAINING.md`](TRAINING.md).

## 1. Dua model, dua versi hitung manual

**Model**

| Nama | File | Keterangan |
|---|---|---|
| v1 (baseline) | `best.pt` | dilatih dengan label lokal versi pertama |
| v2 | `best_v2.pt` | dilatih dengan label V2 (definisi truck/van/pickup diperbaiki), pengaturan sama |

**Hitung manual (ground truth)**

| File | Keterangan |
|---|---|
| `<VIDEO>_manual.csv` (gtv1) | hitung manual pertama |
| `<VIDEO>_manual_v2.csv` (gtv2) | car dan truck dihitung ulang dengan definisi kelas yang sama dengan label V2 (van/pickup = car) |

Perubahan terbesar ada di V03: truck 56 → 2 dan car 180 → 230 setelah pickup dan van dipindah ke car.
Di V10 perubahannya kecil (car 8 → 9, truck 31 → 28). Karena definisinya sama dengan label training,
**hasil utama memakai gtv2**.

Jendela waktu yang dihitung (`data/ground_truth/windows.csv`): V03 detik 0-291 (seluruh video),
V05 0-60, V07 0-60, V10 510-810.

## 2. Isi folder

| Folder | Isi |
|---|---|
| `data/results/V03`, `V10` | hasil counting **model v2** |
| `data/results/V03_baseline`, `V10_baseline` | hasil counting **model v1** |
| `data/results/V05`, `V07` | hasil counting model v1 di video val |
| `data/results/V01`, `V07_run1` | uji coba awal pipeline (tanpa `meta.json`, bukan hasil akhir) |
| `data/hasil_evaluasi/baseline/` | arsip model v1: `comparison_<VIDEO>_gtv1/gtv2.csv`, `meta_<VIDEO>.json`, metrik val, confusion matrix, `perbandingan_counting_v1_v2.csv` |
| `data/hasil_evaluasi/model_v2/` | arsip model v2: comparison V03/V10, `meta_*.json`, metrik val, `perbandingan_v1_v2_val.csv`, kurva training, `args.yaml`, `README_V2.md` |
| `data/hasil_evaluasi/ground_truth/` | salinan hitung manual yang dipakai saat evaluasi |

Selalu cek `meta.json` untuk memastikan model dan pengaturan yang dipakai sebuah hasil.

## 3. Hasil

Total semua garis dan arah. Format: manual / sistem (selisih %), lalu hasil.
LOLOS = selisih ≤ 15%, atau ≤ 3 kendaraan kalau manual < 20.

### Val (V05, V07): model v1

| Video | motorcycle | car | bus | truck |
|---|---|---|---|---|
| V05 | 14 / 15 (7%) LOLOS | 31 / 32 (3%) LOLOS | 0 / 0 LOLOS | 2 / 3 (50%) LOLOS* |
| V07 | 67 / 62 (7%) LOLOS | 10 / 10 (0%) LOLOS | 0 / 0 LOLOS | 3 / 2 (33%) LOLOS* |

\* lolos lewat aturan selisih ≤ 3 karena hitungan manual < 20.

### Test (V03, V10): v1 vs v2, hitung manual gtv2

| Video | Model | motorcycle | car | bus | truck |
|---|---|---|---|---|---|
| V03 | v1 | 19 / 9 (53%) TIDAK | 230 / 160 (30%) TIDAK | 0 / 1 LOLOS | 2 / 5 (150%) LOLOS* |
| V03 | v2 | 19 / 11 (42%) TIDAK | 230 / 160 (30%) TIDAK | 0 / 2 LOLOS | 2 / 2 (0%) LOLOS |
| V10 | v1 | 207 / 203 (2%) LOLOS | 9 / 18 (100%) TIDAK | 0 / 1 LOLOS | 28 / 16 (43%) TIDAK |
| V10 | v2 | 207 / 191 (8%) LOLOS | 9 / 17 (89%) TIDAK | 0 / 1 LOLOS | 28 / 28 (0%) LOLOS |

Per garis × arah × kelas (baris di `comparison_*.csv`):

| Video | Model | Baris LOLOS |
|---|---|---|
| V03 | v1 | 9 dari 13 |
| V03 | v2 | 8 dari 12 |
| V10 | v1 | 15 dari 21 |
| V10 | v2 | 19 dari 21 |

## 4. Cara membaca

- **Val lolos semua**, tapi jumlah kendaraannya kecil (jendela 60 detik), jadi belum kuat untuk
  menyimpulkan.
- **V03 (India)**: car kurang 70. Hampir semua kekurangan ada di garis `arah_kanan` (manual 149,
  sistem 80). Catatan hitung manual menyebut kendaraan di sudut layar terpotong sehingga kotaknya
  hilang sebelum menyeberang garis. Selain itu tidak ada video India di data train (domain shift),
  dan bajaj kadang terbaca car.
- **V10 (Indonesia)**: motor sudah lolos dengan kedua model. Model v2 memperbaiki truck
  (16 → 28, sama dengan manual) tapi motor sedikit turun (203 → 191, masih lolos). Car masih
  berlebih karena jumlah manualnya kecil (9), jadi beberapa kendaraan salah kelas sudah membuat
  persennya besar. Catatan manual menyebut pickup kadang terhitung dua kali dengan kelas berbeda,
  dan truck di dekat kamera tidak terlihat penuh.
- Persen besar pada kelas dengan hitungan kecil (misalnya car di V10) perlu dibaca bersama selisih
  absolutnya.

## 5. Akurasi counting

Deteksi objek tidak punya metrik "accuracy". Untuk laporan dipakai akurasi counting per kelas:

**akurasi = 100% − persen selisih** (persen dari kolom `persen` di `comparison*.csv`).

Contoh V10 model v2: motorcycle 92%, truck 100%.

## 6. Catatan kejujuran evaluasi

- Pengaturan counting (conf 0.2, iou 0.5, imgsz 1280, agnostic NMS) **tidak disetel berdasarkan test**.
- Garis V10 diperbaiki sekali agar sama dengan garis yang dipakai untuk hitung manual. Hasil dengan
  garis lama tidak dipakai.
- Test (V03, V10) diuji dengan **dua model**. Ini dilaporkan terbuka; pemilihan model sebaiknya
  berdasarkan val, bukan test.
