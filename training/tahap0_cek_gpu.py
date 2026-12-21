"""
Tahap 0 - Cek GPU + catat versi library (Clarence)

Jalankan dari folder proyek, dengan venv aktif:
    python tahap0_cek_gpu.py

Output:
    - Ringkasan di terminal
    - versi_library.txt  -> kirim isinya ke Jotika
"""
import platform
import sys
from datetime import datetime


def main():
    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log("=== CEK ENVIRONMENT (Tahap 0) ===")
    log(f"Tanggal          : {datetime.now():%Y-%m-%d %H:%M}")
    log(f"OS               : {platform.platform()}")
    log(f"Python           : {sys.version.split()[0]}")

    # --- PyTorch + CUDA ---
    try:
        import torch
    except ImportError:
        print("\n[GAGAL] PyTorch belum terpasang. Ikuti langkah install di README.")
        sys.exit(1)

    log(f"torch            : {torch.__version__}")
    log(f"CUDA (build)     : {torch.version.cuda}")
    cuda_ok = torch.cuda.is_available()
    log(f"CUDA tersedia    : {cuda_ok}")

    if not cuda_ok:
        print(
            "\n[GAGAL] GPU tidak terdeteksi oleh PyTorch.\n"
            "Kemungkinan besar torch versi CPU yang terpasang (contoh: versi '+cpu').\n"
            "Perbaikan: pip uninstall -y torch torchvision lalu install ulang\n"
            "pakai --index-url https://download.pytorch.org/whl/cu128"
        )
        sys.exit(1)

    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    arch_list = torch.cuda.get_arch_list()
    log(f"GPU              : {name}")
    log(f"Compute capability: sm_{cap[0]}{cap[1]}")
    log(f"VRAM             : {vram_gb:.1f} GB")
    log(f"Arch didukung    : {arch_list}")

    needed = f"sm_{cap[0]}{cap[1]}"
    if needed not in arch_list:
        print(
            f"\n[PERINGATAN] Build torch ini tidak menyertakan {needed}.\n"
            "RTX seri 50 butuh build CUDA 12.8 ke atas (cu128)."
        )

    # Tes komputasi kecil di GPU (memastikan kernel benar-benar jalan)
    try:
        a = torch.randn(2048, 2048, device="cuda")
        b = torch.randn(2048, 2048, device="cuda")
        c = (a @ b).sum().item()
        torch.cuda.synchronize()
        log(f"Tes matmul GPU   : OK (checksum {c:.2f})")
    except Exception as e:  # noqa: BLE001
        log(f"Tes matmul GPU   : GAGAL -> {e}")
        sys.exit(1)

    # --- Ultralytics ---
    try:
        import ultralytics
    except ImportError:
        print("\n[GAGAL] ultralytics belum terpasang: pip install ultralytics")
        sys.exit(1)
    log(f"ultralytics      : {ultralytics.__version__}")

    try:
        import cv2
        log(f"opencv           : {cv2.__version__}")
    except ImportError:
        log("opencv           : (belum terpasang)")

    log("")
    log("=== UNTUK JOTIKA ===")
    log(f"Pasang versi yang sama:  pip install ultralytics=={ultralytics.__version__}")
    log("(Jotika cukup torch versi CPU di laptop; yang wajib sama adalah ultralytics.)")

    with open("versi_library.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\nTersimpan: versi_library.txt")

    # Laporan lengkap bawaan Ultralytics (Python, torch, CUDA, device)
    print("\n=== ultralytics.checks() ===")
    ultralytics.checks()


if __name__ == "__main__":
    main()
