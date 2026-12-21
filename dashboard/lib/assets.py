"""File besar (model .pt dan video demo) TIDAK ada di Git.

Urutan pencarian:
1. dashboard/assets/<nama>   (untuk dicoba di laptop)
2. Hugging Face Hub          (repo diisi lewat secrets: HF_REPO, HF_TOKEN)
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

LOCAL = Path(__file__).resolve().parents[1] / "assets"


def _secret(key: str) -> str | None:
    try:
        return st.secrets.get(key) or os.getenv(key)
    except Exception:  # tidak ada secrets.toml
        return os.getenv(key)


@st.cache_resource(show_spinner="Mengunduh file…", max_entries=16)
def _download(name: str, repo: str, token: str | None) -> str | None:
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo_id=repo, filename=name, token=token)
    except Exception:
        return None


def get_asset(name: str) -> str | None:
    local = LOCAL / name
    if local.exists():
        return str(local)
    repo = _secret("HF_REPO")
    if not repo:
        return None
    return _download(name, repo, _secret("HF_TOKEN"))


def upload_enabled() -> bool:
    flag = _secret("ENABLE_UPLOAD")
    return str(flag).lower() not in ("0", "false", "no")
