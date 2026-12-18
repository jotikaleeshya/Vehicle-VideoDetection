# Model v2 (label diperbaiki) — perbandingan dengan v1

## Training v2
- Data: V2_Data dari Jotika (label truck/van/pickup/bajaj diperbaiki), split sama (train V01 V02 V04 V06 V08 V09, val V05 V07, test V03 V10).
- Pengaturan SAMA dengan v1: YOLO26s pretrained COCO, imgsz 1280, maks 100 epoch, patience 25, seed 0, batch 6 (v1 batch otomatis 70% memori = 6), UA-DETRAC subset 2.000 gambar yang sama, data lokal train oversample 2x.
- Train 3.506 gambar, val 152, test 346. Cek kebocoran: LOLOS.
- EarlyStopping: terbaik di epoch 10, berhenti di epoch 35 (v1: terbaik epoch 7, berhenti epoch 32). Durasi 78 menit.
- ultralytics 8.4.218, torch 2.11.0+cu128, RTX 5060 Ti.

## Perbandingan di val (KEDUA model dievaluasi dengan label val v2, jadi adil)
Lihat perbandingan_v1_v2_val.csv.

| Kelas | v1 P/R | v1 mAP50 | v2 P/R | v2 mAP50 |
|---|---|---|---|---|
| semua | 0.744 / 0.646 | 0.739 | 0.754 / 0.648 | 0.731 |
| motorcycle | 0.812 / 0.722 | 0.822 | 0.743 / 0.768 | 0.801 |
| car | 0.801 / 0.843 | 0.873 | 0.703 / 0.851 | 0.831 |
| bus (25 box) | 0.926 / 0.520 | 0.754 | 0.852 / 0.520 | 0.768 |
| truck | 0.436 / 0.500 | 0.508 | 0.717 / 0.455 | 0.522 |

Catatan: angka v1 di sini BEDA dengan angka v1 sebelumnya (mAP50 0.736) karena dulu dievaluasi dengan label val lama.

## Kesimpulan
- Secara keseluruhan hampir sama (selisih jauh lebih kecil dari naik-turunnya val antar epoch), jadi belum bisa dibilang mana yang lebih baik dari metrik deteksi.
- v2: truck jauh lebih presisi (0.44 -> 0.72), mAP truck naik sedikit; precision car & motor turun.
- Saran: pilih model berdasarkan HITUNGAN di video val (V05, V07), bukan test. V03/V10 sudah pernah dievaluasi dengan v1; kalau test dijalankan lagi dengan v2, tulis di laporan bahwa ada dua model yang diuji.

## Cara pakai
Sama seperti v1: `imgsz=1280`, kelas 0 motorcycle, 1 car, 2 bus, 3 truck. File model: best_v2.pt
