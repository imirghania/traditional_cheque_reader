"""
utils/session.py
================
Centralised session-state initialisation and reset helpers.
Import and call init_session_defaults() once at app startup.
"""

from __future__ import annotations

import streamlit as st


def init_session_defaults() -> None:
    """Populate st.session_state with default values on first run."""
    defaults: dict = {
        "active_bank": None,
        "sidebar_bank_idx": 0,
        # ── Template Manager ──────────────────────────────────────────
        "tmpl_template_id": None,
        "tmpl_image": None,           # PIL Image (preprocessed)
        "tmpl_image_filename": None,
        "tmpl_annotations": [],       # list[{field_name, x_min, …}]
        "tmpl_last_bank": None,
        "tmpl_canvas_key": 0,         # increment → forces canvas reset
        "tmpl_pending_rects": [],     # canvas rects awaiting field names
        "tmpl_mode": "rect",
        # ── Pending field-name assignment ─────────────────────────────
        "pending_name_idx": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_template_state() -> None:
    """Clear all Template Manager state (call when the active bank or image changes)."""
    st.session_state.tmpl_template_id     = None
    st.session_state.tmpl_image           = None
    st.session_state.tmpl_image_filename  = None
    st.session_state.tmpl_annotations     = []
    st.session_state.tmpl_pending_rects   = []
    st.session_state.tmpl_canvas_key     += 1
    st.session_state.pending_name_idx     = None