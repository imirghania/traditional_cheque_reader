"""
utils/api.py
============
All HTTP calls to the FastAPI backend are centralised here.
Every function returns the parsed JSON body on success, or None (with an
st.error side-effect) on failure, so callers never have to handle
requests exceptions themselves.
"""

from __future__ import annotations

from typing import Optional

import requests
import streamlit as st

API_BASE = "http://localhost:8000"


# ── Low-level helpers ──────────────────────────────────────────────────────────

def get(endpoint: str) -> Optional[dict | list]:
    try:
        r = requests.get(f"{API_BASE}{endpoint}", timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ API offline. Start: `uvicorn backend.main:app --reload`")
        return None
    except Exception as exc:
        st.error(f"API error [{endpoint}]: {exc}")
        return None


def post_json(endpoint: str, data: dict) -> Optional[dict]:
    try:
        r = requests.post(f"{API_BASE}{endpoint}", json=data, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"API POST error [{endpoint}]: {exc}")
        return None


def post_file(
    endpoint: str,
    file_bytes: bytes,
    filename: str,
    params: dict | None = None,
) -> Optional[dict]:
    try:
        r = requests.post(
            f"{API_BASE}{endpoint}",
            files={"file": (filename, file_bytes, "image/jpeg")},
            params=params or {},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ API offline.")
        return None
    except Exception as exc:
        st.error(f"API upload error: {exc}")
        return None


def delete(endpoint: str, params: dict | None = None) -> bool:
    try:
        r = requests.delete(f"{API_BASE}{endpoint}", params=params or {}, timeout=15)
        return r.status_code in (200, 204)
    except Exception:
        return False


# ── Domain helpers ─────────────────────────────────────────────────────────────

def fetch_health() -> Optional[dict]:
    return get("/health")


def fetch_banks() -> list[dict]:
    data = get("/banks/")
    return data if isinstance(data, list) else []


def fetch_bank_images(bank_id: str) -> list[str]:
    data = get(f"/banks/{bank_id}/images")
    return data if isinstance(data, list) else []


def fetch_bank_templates(bank_id: str) -> list[dict]:
    data = get(f"/banks/{bank_id}/templates")
    return data if isinstance(data, list) else []


def fetch_all_templates() -> list[dict]:
    data = get("/templates/")
    return data if isinstance(data, list) else []


def fetch_template(template_id: str) -> Optional[dict]:
    return get(f"/templates/{template_id}")


def create_bank(name: str) -> Optional[dict]:
    return post_json("/banks/", {"name": name})


def delete_bank(bank_id: str) -> bool:
    return delete(f"/banks/{bank_id}")


def delete_template(template_id: str) -> bool:
    return delete(f"/templates/{template_id}")


def upload_template(
    file_bytes: bytes,
    filename: str,
    bank_id: str,
) -> Optional[dict]:
    return post_file(
        "/templates/upload",
        file_bytes,
        filename,
        params={"bank_id": bank_id},
    )


def save_annotations(template_id: str, annotations: list[dict]) -> Optional[dict]:
    return post_json(
        f"/templates/{template_id}/annotate",
        {"annotations": annotations},
    )


def process_cheque(
    file_bytes: bytes,
    filename: str,
    similarity_threshold: float,
    bank_id: str | None = None,
) -> Optional[dict]:
    params: dict = {"similarity_threshold": similarity_threshold}
    if bank_id:
        params["bank_id"] = bank_id
    try:
        r = requests.post(
            f"{API_BASE}/process/",
            files={"file": (filename, file_bytes, "image/jpeg")},
            params=params,
            timeout=180,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ API offline.")
        return None
    except Exception as exc:
        st.error(f"Processing failed: {exc}")
        return None