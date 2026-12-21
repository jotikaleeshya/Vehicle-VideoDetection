"""Unggah model dan video demo ke Hugging Face Hub (repo PRIVAT), bukan ke GitHub.

Sekali saja: buat token di https://huggingface.co/settings/tokens (tipe Write), lalu
    $env:HF_TOKEN = "hf_..."
    python dashboard/tools/upload_assets.py --repo USERNAME/vehicle-counting-assets --model C:\\proyek\\best_v2.pt --model C:\\proyek\\best.pt
Semua file di dashboard/assets/*.mp4 ikut diunggah.
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--model", action="append", default=[], type=Path, help="boleh diulang")
a = ap.parse_args()
api = HfApi(token=os.environ.get("HF_TOKEN"))
api.create_repo(a.repo, private=True, exist_ok=True)
files = list(a.model) + sorted((Path(__file__).resolve().parents[1] / "assets").glob("*.mp4"))
for f in files:
    print("upload", f.name)
    api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=a.repo)
print("selesai")
