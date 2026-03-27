"""
utils/styles.py
===============
Injects the shared CSS stylesheet into the Streamlit page.
Call inject_styles() once at the top of app.py.
"""

import streamlit as st

CSS = """
<style>
/* ── Global cards ─────────────────────────────────────────────────── */
.main-header {
    background: linear-gradient(135deg, #1a237e 0%, #283593 100%);
    padding: 1.5rem 2rem; border-radius: 12px;
    margin-bottom: 1.5rem; color: white;
}
.bank-card {
    background: white; padding: 1rem; border-radius: 8px;
    border-left: 5px solid #1a237e; margin-bottom: 0.75rem;
    box-shadow: 0 1px 4px rgba(0,0,0,0.12);
}
.info-badge {
    display: inline-block; background: #e3f2fd; color: #1565c0;
    padding: 0.2rem 0.6rem; border-radius: 12px; font-size: 0.8rem;
    font-weight: 600; margin: 0.15rem;
}
.success-card {
    background: #e8f5e9; padding: 1rem; border-radius: 8px;
    border-left: 4px solid #2e7d32; margin-bottom: 1rem;
}
.warn-card {
    background: #fff8e1; padding: 0.75rem; border-radius: 8px;
    border-left: 4px solid #f9a825; margin-bottom: 0.75rem;
    font-size: 0.88rem;
}
.coord-mono {
    background: #263238; color: #80cbc4; padding: 0.6rem 0.9rem;
    border-radius: 6px; font-family: monospace; font-size: 0.82rem;
    line-height: 1.6; margin-top: 0.3rem;
}

/* ── Annotation table ─────────────────────────────────────────────── */
.ann-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
.ann-table th {
    background: #1a237e; color: white; padding: 0.45rem 0.7rem;
    text-align: left; font-weight: 600;
}
.ann-table td { padding: 0.4rem 0.7rem; border-bottom: 1px solid #e0e0e0; }
.ann-table tr:nth-child(even) td { background: #f5f5f5; }
.ann-table tr:hover td { background: #e8eaf6; }
.color-dot {
    display: inline-block; width: 12px; height: 12px;
    border-radius: 50%; margin-right: 6px; vertical-align: middle;
}

/* ── Canvas instruction strip ─────────────────────────────────────── */
.canvas-instructions {
    background: #f3f4f6; border: 1px solid #d1d5db;
    padding: 0.6rem 1rem; border-radius: 8px;
    font-size: 0.84rem; margin-bottom: 0.5rem; color: #374151;
}
.canvas-instructions kbd {
    background: white; border: 1px solid #9ca3af;
    border-radius: 4px; padding: 1px 5px; font-size: 0.8rem;
}

/* ── Step header ──────────────────────────────────────────────────── */
.step-header {
    background: #f8f9ff; border-left: 4px solid #3949ab;
    padding: 0.6rem 1rem; border-radius: 0 8px 8px 0;
    margin: 1.2rem 0 0.8rem; font-weight: 600; color: #1a237e;
}

/* ── Home feature cards ───────────────────────────────────────────── */
.feature-card {
    background: white; padding: 1.2rem; border-radius: 10px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.10); text-align: center;
    height: 100%;
}
.feature-card h2 { margin-bottom: 0.25rem; }
.feature-card h4 { margin: 0.25rem 0; color: #1a237e; }
.feature-card p  { font-size: 0.84rem; color: #555; margin: 0; }
</style>
"""


def inject_styles() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)