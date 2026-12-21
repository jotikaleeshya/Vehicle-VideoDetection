# Dashboard: cara pakai dan deploy

Rancangannya: **kode + file hasil kecil (CSV) di GitHub**, sedangkan **model (.pt) dan video demo di Hugging Face Hub** (privat), supaya aturan "jangan push data, video, model ke Git" tetap berlaku. Aplikasi Streamlit mengunduh file besar itu sendiri saat dibuka.

```
GitHub repo ──► Streamlit Community Cloud (menjalankan dashboard/app.py)
                     │  saat start, mengunduh
                     ▼
        Hugging Face (repo privat): best_v2.pt, best.pt, demo_*.mp4
```

## 0. Taruh file di repo

Salin isi folder ini ke root repo `Vehicle-VideoDetection` (struktur harus jadi):

```
.streamlit/config.toml        <- tema warna
packages.txt                  <- paket sistem untuk OpenCV
dashboard/app.py
dashboard/requirements.txt
dashboard/lib/...  dashboard/static/...  dashboard/tools/...
dashboard/assets/.gitkeep
```

Tambahkan baris ini di **akhir** `.gitignore`. `.gitignore`-mu memblokir semua `*.png`, jadi dua gambar kecil di `dashboard/static` harus dikecualikan, sedangkan video demo tetap diblokir:

```
!dashboard/static/*.png
dashboard/assets/*
!dashboard/assets/.gitkeep
```

## 1. Coba dulu di laptop

```powershell
.venv\Scripts\activate
pip install streamlit imageio-ffmpeg huggingface_hub
streamlit run dashboard/app.py
```

Browser terbuka di http://localhost:8501. Tab Ringkasan, Demo hasil, Baseline vs v2, dan Model sudah jalan tanpa video dan model (tab Demo hasil memberi peringatan kuning bila video belum ada).

## 2. Bikin video demo

Dari `overlay.mp4` hasil `10_count.py --save-video` (ada di `data\results\<video>\`):

- Klik kanan `dashboard\tools\make_demo_clips.ps1` lalu **Run with PowerShell**. Hasilnya 60 detik pertama tiap video, H.264, di `dashboard\assets\demo_<video>_<model>.mp4`.
- Kalau belum punya `overlay.mp4`, jalankan dulu `10_count.py` dengan `--save-video` (minta Clarence yang menjalankan di GPU kalau CPU-mu lambat).
- Nama file wajib seperti ini: `demo_V10_v2.mp4`, `demo_V10_baseline.mp4`, `demo_V03_v2.mp4`, `demo_V03_baseline.mp4`, `demo_V07_baseline.mp4`, `demo_V05_baseline.mp4`.

Setelah itu coba lagi `streamlit run dashboard/app.py`: videonya sudah tampil dari folder lokal.

## 3. Unggah model dan video ke Hugging Face

1. Daftar di https://huggingface.co (gratis).
2. Settings > Access Tokens > New token, tipe **Write**. Salin tokennya.
3. Minta Clarence kirim `best_v2.pt` (dan `best.pt` untuk baseline).
4. Di PowerShell:

```powershell
$env:HF_TOKEN = "hf_tokenWriteMu"
python dashboard/tools/upload_assets.py --repo USERNAMEMU/traffictally-assets --model C:\path\best_v2.pt --model C:\path\best.pt
```

Repo dibuat **privat** otomatis. Satu lagi: buat token kedua bertipe **Read** untuk dipakai server (jangan pakai token Write di server).

## 4. Push ke GitHub

```powershell
git checkout -b dashboard
git add .streamlit packages.txt dashboard .gitignore
git status
```

Cek `git status`: **tidak boleh ada** `.mp4` atau `.pt`. Lalu:

```powershell
git commit -m "Tambah dashboard Streamlit"
git push -u origin dashboard
```

Buka Pull Request, merge ke `main` (atau deploy langsung dari branch `dashboard`).

## 5. Deploy di Streamlit Community Cloud

1. Buka https://share.streamlit.io lalu **Continue with GitHub**, izinkan akses ke repo.
2. **Create app** > "Deploy a public app from GitHub".
3. Isi: Repository = `jotikaleeshya/Vehicle-VideoDetection`, Branch = `main`, **Main file path = `dashboard/app.py`**.
4. **Advanced settings**: Python version **3.11**, lalu isi Secrets:

```toml
HF_REPO = "USERNAMEMU/traffictally-assets"
HF_TOKEN = "hf_tokenReadMu"
ENABLE_UPLOAD = "true"
```

5. **Deploy**. Build pertama 5 sampai 10 menit (torch ikut terpasang). Lihat log di kanan bawah.

## 6. Kalau ada masalah

| Gejala | Penyebab dan solusi |
|---|---|
| Log: `libGL.so.1: cannot open shared object file` | `packages.txt` belum ada di root repo. |
| Aplikasi mati atau "Oh no" saat menekan Proses | Memori server habis. Ubah secret `ENABLE_UPLOAD = "false"` (Settings > Secrets). Halaman demo tidak butuh model dan tetap jalan. |
| Video demo tidak muncul (peringatan kuning) | Nama file salah, belum diunggah ke Hugging Face, atau `HF_REPO` / `HF_TOKEN` salah. |
| Build gagal di `torch` | Pastikan Python 3.11 dan baris `--extra-index-url ... /cpu` ada di baris pertama `dashboard/requirements.txt`. |
| Server tidak menemukan requirements | Streamlit memakai file di folder yang sama dengan app (`dashboard/`), kalau tidak ada baru di root. Lihat log untuk memastikan yang terbaca. |
| Aplikasi "tidur" | Aplikasi gratis tidur kalau lama tidak dibuka. Buka 5 menit sebelum presentasi dan klik "Wake up". |

## Catatan penting

- **Hak cipta video.** Video sumbernya berlisensi standar YouTube. Video demo yang tampil di aplikasi publik bisa dilihat siapa saja. Pertimbangkan: klip tetap pendek, cantumkan kanal sumber (ada di `data/sumber_video.csv`), atau jadikan aplikasi privat (Settings > Sharing, undang email penguji).
- **Hasil v2 di video test adalah ronde kedua**, bukan uji independen. Kalimat ini sudah ada di tab Ringkasan, jangan dihapus.
- **Mode unggah** hanya memproses 3 sampai 15 detik dengan garis yang kamu atur sendiri di tabel (nama, titik awal dan akhir dalam persen). Angkanya bukan evaluasi, jadi jangan dibandingkan dengan hasil resmi V03 dan V10.
- Mode unggah belum diuji dengan bobot model asli di sini (hanya dengan model tiruan). Coba sekali di laptop sebelum presentasi.
- Alternatif kalau memori Streamlit tidak cukup: **Hugging Face Spaces** (CPU gratis dengan RAM lebih besar). Kode `app.py` yang sama bisa dipakai, tinggal buat Space bertipe Streamlit.
