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

