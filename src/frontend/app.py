"""
Bank Cheque OCR System — Streamlit Frontend (v3)
=================================================

Library choice: streamlit-drawable-canvas
-----------------------------------------
Selected over streamlit-image-annotation and streamlit-img-label for these reasons:

    1. MATURITY  – 1000+ GitHub stars, active maintenance, stable API since 2021.
                    The other two are either abandoned or have breaking-change histories.

    2. FLEXIBILITY – Supports rect, circle, freedraw, polygon, and transform modes
                    from a single component; we use "rect" but can extend to polygon
                    for non-rectangular fields (e.g. signature boxes) later.

    3. JSON OUTPUT – Returns every drawn object as structured Fabric.js JSON, making
                    coordinate extraction deterministic and library-version-stable.
                    No regex scraping of SVG or DOM state.

    4. EDITING    – Built-in transform mode lets users move/resize drawn rectangles
                    without redrawing from scratch (critical for fine-tuning coords).

    5. SCALING    – The canvas is rendered at a configurable pixel size independent
                    of the source image; we track the scale factor explicitly and
                    apply it during coordinate conversion, so mapping is always exact.

    6. BACKGROUND – Accepts a PIL Image or URL as background, allowing us to pass
                    the preprocessed (de-skewed, perspective-corrected) image directly
                    as the annotation surface.

Coordinate scaling contract
---------------------------
    canvas_w, canvas_h  – the pixel dimensions of the canvas widget in the browser
    img_w, img_h        – the actual pixel dimensions of the cheque image

    scale_x = img_w / canvas_w
    scale_y = img_h / canvas_h

    For each Fabric.js rect object:
        left   → canvas pixels from left edge (top-left corner of rect)
        top    → canvas pixels from top edge
        width  → canvas-space rect width  (must be multiplied by scaleX if set)
        height → canvas-space rect height (must be multiplied by scaleY if set)

    Pixel coords on actual image:
        x_min_px = left   * scale_x
        y_min_px = top    * scale_y
        x_max_px = (left  + width)  * scale_x
        y_max_px = (top   + height) * scale_y

    Relative coords (stored in MongoDB):
        x_min_rel = clamp(x_min_px / img_w, 0, 1)
        x_max_rel = clamp(x_max_px / img_w, 0, 1)
        y_min_rel = clamp(y_min_px / img_h, 0, 1)
        y_max_rel = clamp(y_max_px / img_h, 0, 1)

Pages
-----
    🏠 Home              – Overview and quickstart
    🏦 Manage Banks      – Create, view, delete banks
    📋 Template Manager  – Upload + interactive annotation (drawable-canvas)
    🔍 Process Cheque    – Full OCR inference pipeline
    📊 Templates Gallery – Browse templates with annotation overlays
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Optional

import requests
import streamlit as st
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

API_BASE = "http://localhost:8000"

# Canvas display width (px). Height is computed from image aspect ratio.
# Must be wide enough to show cheque detail but fit in the Streamlit column.
CANVAS_DISPLAY_W = 900

# Predefined field names for the dropdown (user can also type custom)
PRESET_FIELDS = [
    "payee_name",
    "amount",
    "amount_words",
    "date",
    "account_number",
    "sort_code",
    "cheque_number",
    "bank_name",
    "branch_address",
    "micr_line",
    "signature",
]

# Color palette for annotation overlays (one per field, cycling)
BOX_COLORS = [
    "#e53935", "#00897b", "#1e88e5", "#8e24aa",
    "#f4511e", "#039be5", "#43a047", "#d81b60",
    "#6d4c41", "#00acc1", "#7cb342", "#fb8c00",
]

# ─── Page setup ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Bank Cheque OCR",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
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
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Utility: coordinate math
# ═══════════════════════════════════════════════════════════════════════════════

def canvas_rect_to_relative(
    obj: dict,
    canvas_w: int,
    canvas_h: int,
    img_w: int,
    img_h: int,
) -> Optional[dict[str, float]]:
    """
    Convert a single Fabric.js rect object from the canvas JSON into relative
    [0, 1] coordinates mapped onto the actual image.

    Fabric.js stores rects with:
        left, top      – top-left corner in canvas pixels
        width, height  – dimensions in canvas pixels (before any transform)
        scaleX, scaleY – additional scale factors applied by the transform tool
                        (default 1.0 if the rect was only drawn, not resized)
        angle          – rotation; we ignore rotated boxes (warn instead)

    Returns None if the rect is degenerate (zero area, out of bounds).
    """
    try:
        left   = float(obj.get("left",   0))
        top    = float(obj.get("top",    0))
        width  = float(obj.get("width",  0)) * float(obj.get("scaleX", 1))
        height = float(obj.get("height", 0)) * float(obj.get("scaleY", 1))
        angle  = float(obj.get("angle",  0))

        if abs(angle) > 1.0:
            # Rotated rects produce non-axis-aligned bboxes – warn but continue
            # by using the bounding box of the rotated rect
            rad = math.radians(angle)
            cos_a, sin_a = abs(math.cos(rad)), abs(math.sin(rad))
            bbox_w = width * cos_a + height * sin_a
            bbox_h = width * sin_a + height * cos_a
            cx = left + width / 2
            cy = top  + height / 2
            left   = cx - bbox_w / 2
            top    = cy - bbox_h / 2
            width  = bbox_w
            height = bbox_h

        if width <= 2 or height <= 2:
            return None  # Degenerate / accidental click

        # Scale factors: canvas → actual image pixels
        sx = img_w / canvas_w
        sy = img_h / canvas_h

        x_min_px = left         * sx
        y_min_px = top          * sy
        x_max_px = (left + width)  * sx
        y_max_px = (top  + height) * sy

        def clamp(v: float) -> float:
            return round(max(0.0, min(1.0, v)), 6)

        x_min_rel = clamp(x_min_px / img_w)
        y_min_rel = clamp(y_min_px / img_h)
        x_max_rel = clamp(x_max_px / img_w)
        y_max_rel = clamp(y_max_px / img_h)

        if x_max_rel <= x_min_rel or y_max_rel <= y_min_rel:
            return None  # Zero-area after clamping

        return {
            "x_min": x_min_rel,
            "y_min": y_min_rel,
            "x_max": x_max_rel,
            "y_max": y_max_rel,
        }
    except Exception as exc:
        logger.warning(f"[canvas_rect_to_relative] Failed on obj {obj}: {exc}")
        return None


def draw_relative_annotations(
    image: Image.Image,
    annotations: list[dict],
    alpha: int = 40,
) -> Image.Image:
    """
    Overlay filled+outlined bounding boxes on a PIL image using relative coords.
    Returns a new RGB image; original is not mutated.
    """
    img = image.copy().convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    for i, ann in enumerate(annotations):
        color_hex = BOX_COLORS[i % len(BOX_COLORS)]
        r, g, b = int(color_hex[1:3], 16), int(color_hex[3:5], 16), int(color_hex[5:7], 16)

        x0 = int(ann["x_min"] * w)
        y0 = int(ann["y_min"] * h)
        x1 = int(ann["x_max"] * w)
        y1 = int(ann["y_max"] * h)

        # Filled rect with transparency
        draw.rectangle([x0, y0, x1, y1], fill=(r, g, b, alpha))
        # Solid border
        draw.rectangle([x0, y0, x1, y1], outline=(r, g, b, 230), width=3)

        # Label background + text
        label = ann.get("field_name", "?")
        label_x = x0 + 4
        label_y = max(0, y0 - 20)
        text_w = min(len(label) * 8 + 8, w - label_x)
        draw.rectangle(
            [label_x, label_y, label_x + text_w, label_y + 18],
            fill=(r, g, b, 210),
        )
        draw.text((label_x + 4, label_y + 2), label, fill=(255, 255, 255, 255))

    composited = Image.alpha_composite(img, overlay)
    return composited.convert("RGB")


# ═══════════════════════════════════════════════════════════════════════════════
# API helpers
# ═══════════════════════════════════════════════════════════════════════════════

def api_get(endpoint: str) -> Optional[dict | list]:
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


def api_post_json(endpoint: str, data: dict) -> Optional[dict]:
    try:
        r = requests.post(f"{API_BASE}{endpoint}", json=data, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"API POST error [{endpoint}]: {exc}")
        return None


def api_post_file(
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


def api_delete(endpoint: str, params: dict | None = None) -> bool:
    try:
        r = requests.delete(f"{API_BASE}{endpoint}", params=params or {}, timeout=15)
        return r.status_code in (200, 204)
    except Exception:
        return False


def fetch_banks() -> list[dict]:
    data = api_get("/banks/")
    return data if isinstance(data, list) else []


def fetch_bank_images(bank_id: str) -> list[str]:
    data = api_get(f"/banks/{bank_id}/images")
    return data if isinstance(data, list) else []


def fetch_bank_templates(bank_id: str) -> list[dict]:
    data = api_get(f"/banks/{bank_id}/templates")
    return data if isinstance(data, list) else []


def pil_from_bank_image(bank: dict, filename: str) -> Optional[Image.Image]:
    img_path = Path(bank["directory"]) / filename
    try:
        return Image.open(img_path).convert("RGB")
    except Exception:
        return None


def pil_from_path(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# Session-state helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _init_session_defaults():
    defaults = {
        "active_bank": None,
        "sidebar_bank_idx": 0,
        # Template Manager state
        "tmpl_template_id": None,
        "tmpl_image": None,          # PIL Image (PROCESSED by preprocessor)
        "tmpl_image_filename": None,
        "tmpl_annotations": [],      # list of {"field_name", "x_min", ...}
        "tmpl_last_bank": None,
        "tmpl_canvas_key": 0,        # increment to force canvas reset
        "tmpl_pending_rects": [],    # raw canvas rects waiting for field names
        "tmpl_mode": "rect",         # "rect" | "transform"
        # Pending field-name assignment
        "pending_name_idx": None,    # index into tmpl_pending_rects to name next
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_defaults()


def reset_template_state():
    """Clear all template-manager state (call when bank or image changes)."""
    st.session_state.tmpl_template_id  = None
    st.session_state.tmpl_image        = None
    st.session_state.tmpl_image_filename = None
    st.session_state.tmpl_annotations  = []
    st.session_state.tmpl_pending_rects = []
    st.session_state.tmpl_canvas_key   += 1
    st.session_state.pending_name_idx  = None


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🏦 Cheque OCR System")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🏠 Home", "🏦 Manage Banks", "📋 Template Manager",
         "🔍 Process Cheque", "📊 Templates Gallery"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### API Status")
    health = api_get("/health")
    if health:
        st.success("✅ Connected")
        col_a, col_b = st.columns(2)
        col_a.caption(f"OCR: **{health.get('ocr_engine', '?')}**")
        col_b.caption(f"Storage: **{health.get('storage_backend', '?')}**")
        preproc = health.get("preprocessing_enabled", True)
        st.caption(f"Preprocessing: {'✅ On' if preproc else '⚠️ Off'}")
        st.caption(f"GPU: {'✅' if health.get('cuda_available') else '❌ CPU'}")
    else:
        st.error("❌ API Offline")

    st.markdown("---")
    st.markdown("### Active Bank")
    banks = fetch_banks()

    if banks:
        bank_names = [b["name"] for b in banks]
        sel_idx = st.selectbox(
            "bank_select",
            range(len(bank_names)),
            format_func=lambda i: bank_names[i],
            key="sidebar_bank_idx",
            label_visibility="collapsed",
        )
        new_active = banks[sel_idx]
        if st.session_state.active_bank != new_active:
            st.session_state.active_bank = new_active
            reset_template_state()
    else:
        st.info("No banks yet. Create one →")
        st.session_state.active_bank = None


# ═══════════════════════════════════════════════════════════════════════════════
# HOME
# ═══════════════════════════════════════════════════════════════════════════════

if page == "🏠 Home":
    st.markdown("""
    <div class="main-header">
        <h1>🏦 Bank Cheque OCR System</h1>
        <p>Multi-bank template management · Siamese Network matching · Interactive annotation · Automated field extraction</p>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, icon, title, desc in [
        (c1, "🏦", "Banks",    "Organise templates by financial institution"),
        (c2, "🖊️", "Annotate", "Draw bounding boxes interactively on preprocessed cheques"),
        (c3, "🧠", "Match",    "Siamese network finds the best template via cosine similarity"),
        (c4, "🔍", "Extract",  "OCR reads each annotated field and returns structured JSON"),
    ]:
        col.markdown(
            f"<div style='background:white;padding:1rem;border-radius:8px;"
            f"box-shadow:0 1px 3px rgba(0,0,0,.1);text-align:center'>"
            f"<h2>{icon}</h2><h4>{title}</h4>"
            f"<p style='font-size:0.85rem;color:#555'>{desc}</p></div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 🚀 Quickstart")
    st.markdown("""
    1. **🏦 Manage Banks** → Create a bank (e.g. *HSBC*, *Barclays*)
    2. **📋 Template Manager** → Upload a cheque image for that bank
        - The image is automatically de-skewed, perspective-corrected, and oriented by the preprocessor
    3. **📋 Template Manager → Step 2** → Draw bounding boxes with the interactive canvas
        - Select a field name for each drawn box
        - Coordinates are auto-converted from canvas pixels → relative floats → MongoDB
    4. *(Optional)* Train the Siamese network: `python -m training.train_siamese`
    5. **🔍 Process Cheque** → Upload any cheque → extracted fields appear instantly
    """)

    st.info(
        "**Coordinate storage**: annotations are relative floats `[0, 1]` normalised "
        "to the *preprocessed* image dimensions. The OCR pipeline converts back to "
        "absolute pixels at inference time."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MANAGE BANKS
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🏦 Manage Banks":
    st.markdown("## 🏦 Manage Banks")

    with st.expander("➕ Create New Bank", expanded=not bool(banks)):
        new_name = st.text_input("Bank name", placeholder="e.g. HSBC, Barclays, NatWest")
        if st.button("Create Bank", type="primary"):
            if new_name.strip():
                result = api_post_json("/banks/", {"name": new_name.strip()})
                if result:
                    st.success(f"✅ Bank **{result['name']}** created!")
                    st.caption(f"Directory: `{result['directory']}`")
                    st.rerun()
            else:
                st.warning("Please enter a bank name.")

    st.markdown("---")
    banks = fetch_banks()
    if not banks:
        st.info("No banks yet. Create your first bank above.")
    else:
        st.markdown(f"### {len(banks)} Bank(s)")
        for bank in banks:
            with st.expander(
                f"🏦 **{bank['name']}** — "
                f"{bank['template_count']} template(s), {bank['image_count']} image(s)"
            ):
                col_info, col_del = st.columns([4, 1])
                with col_info:
                    st.markdown(
                        f'<div class="bank-card">'
                        f"**ID:** `{bank['id']}`<br>"
                        f"**Directory:** `{bank['directory']}`<br>"
                        f"**Created:** {bank['created_at'][:10]}<br>"
                        f"**Templates:** {bank['template_count']} &nbsp;|&nbsp; "
                        f"**Images on disk:** {bank['image_count']}"
                        f"</div>", unsafe_allow_html=True
                    )
                    images = fetch_bank_images(bank["id"])
                    if images:
                        st.markdown("**Images:** " + " &nbsp; ".join(
                            f'`{n}`' for n in images
                        ), unsafe_allow_html=True)
                with col_del:
                    if st.button("🗑️ Delete", key=f"del_bank_{bank['id']}"):
                        if api_delete(f"/banks/{bank['id']}"):
                            st.success("Deleted.")
                            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# TEMPLATE MANAGER
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📋 Template Manager":
    # ── Import canvas here so the rest of the app doesn't fail if not installed ─
    try:
        from streamlit_drawable_canvas import st_canvas   #type: ignore
        # works with both the original and the fix fork
    except ImportError:
        st.error(
            "**streamlit-drawable-canvas-fix** is not installed.\n\n"
            "Run: `pip install streamlit-drawable-canvas-fix`\n\n"
            "*(The original `streamlit-drawable-canvas` is archived and broken on Streamlit ≥ 1.38 "
            "due to the `image_to_url` removal. Use the fix fork instead.)*"
        )
        st.stop()

    st.markdown("## 📋 Template Manager")

    active_bank = st.session_state.active_bank
    if not active_bank:
        st.warning("⚠️ No banks exist yet. Go to **🏦 Manage Banks** to create one first.")
        st.stop()

    # Bank context header
    st.markdown(
        f'<div class="bank-card">'
        f'🏦 Active bank: <strong>{active_bank["name"]}</strong>'
        f' &nbsp;|&nbsp; <code>{active_bank["directory"]}</code>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Reset state if bank changed
    if st.session_state.tmpl_last_bank != active_bank["id"]:
        reset_template_state()
        st.session_state.tmpl_last_bank = active_bank["id"]

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1 — SELECT / UPLOAD IMAGE
    # ══════════════════════════════════════════════════════════════════════════

    st.markdown('<div class="step-header">Step 1 — Select Cheque Image</div>', unsafe_allow_html=True)

    mode = st.radio(
        "source_mode",
        ["📤 Upload new cheque image", "📂 Annotate existing image"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode == "📤 Upload new cheque image":
        uploaded = st.file_uploader(
            "Choose cheque image",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            key="new_cheque_upload",
        )

        if uploaded:
            preview_img = Image.open(uploaded).convert("RGB")
            col_prev, col_btn = st.columns([3, 1])
            with col_prev:
                st.image(preview_img,
                        caption=f"{uploaded.name}  ({preview_img.width}×{preview_img.height} px)",
                        width="stretch")
            with col_btn:
                st.markdown("**Actions**")
                if st.button("📤 Upload & Preprocess", type="primary", use_container_width=True,
                            help="Uploads to API → preprocessor runs → template record created"):
                    with st.spinner("Uploading → preprocessing → embedding…"):
                        uploaded.seek(0)
                        result = api_post_file(
                            "/templates/upload",
                            uploaded.read(),
                            uploaded.name,
                            params={"bank_id": active_bank["id"]},
                        )
                    if result:
                        # Load the PROCESSED image stored by the backend
                        processed_img = pil_from_path(result["image_path"]) or preview_img
                        reset_template_state()
                        st.session_state.tmpl_last_bank       = active_bank["id"]
                        st.session_state.tmpl_template_id     = result["id"]
                        st.session_state.tmpl_image           = processed_img
                        st.session_state.tmpl_image_filename  = result["image_filename"]
                        st.success(
                            f"✅ Template created (ID: `{result['id']}`). "
                            f"Proceed to **Step 2** below."
                        )
                        st.rerun()

    else:  # Annotate existing
        existing_images = fetch_bank_images(active_bank["id"])
        if not existing_images:
            st.info(
                f"No images in `{active_bank['directory']}`. "
                "Use the upload option above."
            )
        else:
            col_sel, col_act = st.columns([3, 1])
            with col_sel:
                selected_img = st.selectbox("Select image", existing_images)
            with col_act:
                st.markdown("&nbsp;", unsafe_allow_html=True)  # vertical align spacer
                load_btn = st.button("📂 Load Image", type="primary", use_container_width=True)

            if selected_img and load_btn:
                image = pil_from_bank_image(active_bank, selected_img)
                if not image:
                    st.error(f"Cannot open `{active_bank['directory']}/{selected_img}`")
                else:
                    # Look for existing template record
                    templates_data = fetch_bank_templates(active_bank["id"])
                    existing_tmpl = next(
                        (t for t in templates_data if t["image_filename"] == selected_img),
                        None,
                    )
                    if existing_tmpl:
                        # Load full template to get annotations
                        full = api_get(f"/templates/{existing_tmpl['id']}") or {}
                        reset_template_state()
                        st.session_state.tmpl_last_bank       = active_bank["id"]
                        st.session_state.tmpl_template_id     = existing_tmpl["id"]
                        st.session_state.tmpl_image           = image
                        st.session_state.tmpl_image_filename  = selected_img
                        st.session_state.tmpl_annotations     = full.get("annotations", [])
                        st.success(
                            f"Loaded template `{existing_tmpl['id']}` with "
                            f"{len(st.session_state.tmpl_annotations)} existing annotation(s)."
                        )
                        st.rerun()
                    else:
                        # Create a new template record for this image file
                        with st.spinner("Creating template record…"):
                            img_path = Path(active_bank["directory"]) / selected_img
                            with open(img_path, "rb") as f:
                                result = api_post_file(
                                    "/templates/upload",
                                    f.read(),
                                    selected_img,
                                    params={"bank_id": active_bank["id"]},
                                )
                        if result:
                            processed_img = pil_from_path(result["image_path"]) or image
                            reset_template_state()
                            st.session_state.tmpl_last_bank       = active_bank["id"]
                            st.session_state.tmpl_template_id     = result["id"]
                            st.session_state.tmpl_image           = processed_img
                            st.session_state.tmpl_image_filename  = selected_img
                            st.success("Template created. Proceed to Step 2.")
                            st.rerun()

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 2 — INTERACTIVE ANNOTATION CANVAS
    # ══════════════════════════════════════════════════════════════════════════

    if not st.session_state.tmpl_template_id or st.session_state.tmpl_image is None:
        st.info("👆 Complete Step 1 to load an image before annotating.")
        st.stop()

    st.markdown('<div class="step-header">Step 2 — Draw Bounding Boxes</div>', unsafe_allow_html=True)

    img: Image.Image = st.session_state.tmpl_image
    img_w, img_h = img.width, img.height

    # ── Canvas sizing (preserves aspect ratio, caps at CANVAS_DISPLAY_W) ──────
    canvas_w = min(CANVAS_DISPLAY_W, img_w)
    canvas_h = int(canvas_w * img_h / img_w)

    # Compose background: the processed cheque with any confirmed annotations overlaid
    if st.session_state.tmpl_annotations:
        bg_img = draw_relative_annotations(img, st.session_state.tmpl_annotations)
    else:
        bg_img = img.copy()

    # Resize background for the canvas widget
    bg_resized = bg_img.resize((canvas_w, canvas_h), Image.LANCZOS)

    # ── Toolbar row ───────────────────────────────────────────────────────────
    col_mode, col_stroke, col_width, col_spacer, col_clear, col_transform = st.columns(
        [1.5, 1, 1, 1.5, 1, 1]
    )
    with col_mode:
        draw_mode = st.selectbox(
            "Draw mode",
            ["rect", "transform"],
            key="canvas_draw_mode",
            help="rect: draw new boxes  |  transform: move/resize existing boxes",
        )
    with col_stroke:
        stroke_color = st.color_picker("Box color", "#e53935", key="canvas_stroke_color")
    with col_width:
        stroke_width = st.slider("Border px", 1, 6, 2, key="canvas_stroke_width")
    with col_spacer:
        st.markdown("&nbsp;")  # visual spacing
    with col_clear:
        if st.button("🗑️ Clear canvas", use_container_width=True,
                     help="Removes ALL drawn shapes from the canvas (does not delete saved annotations)"):
            st.session_state.tmpl_canvas_key   += 1
            st.session_state.tmpl_pending_rects = []
            st.rerun()
    with col_transform:
        if st.button("🔄 Reset annotations", use_container_width=True,
                     help="Clear confirmed annotations and start fresh"):
            st.session_state.tmpl_annotations   = []
            st.session_state.tmpl_pending_rects = []
            st.session_state.tmpl_canvas_key   += 1
            st.rerun()

    # ── Instructions strip ────────────────────────────────────────────────────
    st.markdown(
        '<div class="canvas-instructions">'
        '📐 <strong>Draw mode</strong>: click-drag to draw a rectangle. &nbsp; '
        '🔀 <strong>Transform mode</strong>: click a box to move or resize it. &nbsp; '
        '<kbd>Del</kbd> removes the selected box. &nbsp; '
        'Draw a box, then <strong>assign a field name</strong> in the panel below.'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── Context info strip ────────────────────────────────────────────────────
    col_ctx1, col_ctx2, col_ctx3 = st.columns(3)
    col_ctx1.markdown(
        f'<span class="info-badge">🏦 {active_bank["name"]}</span>'
        f'<span class="info-badge">📄 {st.session_state.tmpl_image_filename}</span>',
        unsafe_allow_html=True,
    )
    col_ctx2.markdown(
        f'<span class="info-badge">📐 {img_w}×{img_h} px (actual)</span>'
        f'<span class="info-badge">🖥️ {canvas_w}×{canvas_h} px (canvas)</span>',
        unsafe_allow_html=True,
    )
    col_ctx3.markdown(
        f'<span class="info-badge">✅ {len(st.session_state.tmpl_annotations)} saved</span>'
        f'<span class="info-badge">⏳ {len(st.session_state.tmpl_pending_rects)} pending</span>',
        unsafe_allow_html=True,
    )

    # ── The canvas ────────────────────────────────────────────────────────────
    canvas_result = st_canvas(
        fill_color="rgba(229, 57, 53, 0.12)",   # Light red fill
        stroke_width=stroke_width,
        stroke_color=stroke_color,
        background_image=bg_resized,
        update_streamlit=True,
        width=canvas_w,
        height=canvas_h,
        drawing_mode=draw_mode,
        key=f"annotation_canvas_{st.session_state.tmpl_canvas_key}",
        display_toolbar=True,
    )

    # ── Parse canvas output ───────────────────────────────────────────────────
    raw_objects: list[dict] = []
    if canvas_result and canvas_result.json_data:
        try:
            objs = canvas_result.json_data.get("objects", [])
            raw_objects = [o for o in objs if o.get("type") == "rect"]
        except Exception as exc:
            logger.warning(f"Canvas JSON parse error: {exc}")
            st.warning(f"Canvas returned unexpected data: {exc}")

    # Convert all canvas rects to relative-coord dicts
    canvas_rects: list[dict] = []
    for obj in raw_objects:
        rel = canvas_rect_to_relative(obj, canvas_w, canvas_h, img_w, img_h)
        if rel is not None:
            canvas_rects.append(rel)

    # Store pending rects for naming (only update if count changed, to avoid
    # wiping the user's in-progress naming on every rerun)
    if len(canvas_rects) != len(st.session_state.tmpl_pending_rects):
        # Preserve existing names for indices that already had them
        old_pending = st.session_state.tmpl_pending_rects
        new_pending = []
        for i, rect in enumerate(canvas_rects):
            if i < len(old_pending):
                # Keep the coords fresh but preserve the field_name if already named
                rect["field_name"] = old_pending[i].get("field_name", "")
            else:
                rect["field_name"] = ""
            new_pending.append(rect)
        st.session_state.tmpl_pending_rects = new_pending

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 3 — FIELD NAME ASSIGNMENT PANEL
    # ══════════════════════════════════════════════════════════════════════════

    pending = st.session_state.tmpl_pending_rects
    confirmed = st.session_state.tmpl_annotations

    if pending:
        st.markdown('<div class="step-header">Step 3 — Assign Field Names to Drawn Boxes</div>',
                    unsafe_allow_html=True)
        st.markdown(
            f"You have drawn **{len(pending)}** box(es). "
            "Assign a field name to each, then click **Confirm All** to add them to the saved list."
        )

        col_L, col_R = st.columns([2, 1])

        with col_L:
            for i, rect in enumerate(pending):
                color = BOX_COLORS[i % len(BOX_COLORS)]
                # Show a compact preview of the pixel bbox
                px_x0 = int(rect["x_min"] * img_w)
                px_y0 = int(rect["y_min"] * img_h)
                px_x1 = int(rect["x_max"] * img_w)
                px_y1 = int(rect["y_max"] * img_h)

                row_cols = st.columns([0.08, 0.42, 0.5])
                with row_cols[0]:
                    st.markdown(
                        f'<div style="width:20px;height:20px;border-radius:4px;'
                        f'background:{color};margin-top:8px"></div>',
                        unsafe_allow_html=True,
                    )
                with row_cols[1]:
                    # Field name widget: selectbox + optional custom override
                    existing_name = rect.get("field_name", "")
                    if existing_name and existing_name not in PRESET_FIELDS:
                        initial_option = "✏️ Custom"
                    elif existing_name in PRESET_FIELDS:
                        initial_option = existing_name
                    else:
                        initial_option = PRESET_FIELDS[0]

                    options = PRESET_FIELDS + ["✏️ Custom"]
                    chosen = st.selectbox(
                        f"Box {i+1} field",
                        options,
                        index=options.index(initial_option) if initial_option in options else 0,
                        key=f"field_select_{i}_{st.session_state.tmpl_canvas_key}",
                        label_visibility="visible",
                    )
                    if chosen == "✏️ Custom":
                        custom_val = st.text_input(
                            f"Custom name for box {i+1}",
                            value=existing_name if existing_name not in PRESET_FIELDS else "",
                            key=f"field_custom_{i}_{st.session_state.tmpl_canvas_key}",
                            placeholder="e.g. reference_number",
                            label_visibility="collapsed",
                        )
                        final_name = custom_val.strip()
                    else:
                        final_name = chosen

                    # Persist name back to pending list
                    st.session_state.tmpl_pending_rects[i]["field_name"] = final_name

                with row_cols[2]:
                    st.markdown(
                        f'<div class="coord-mono">'
                        f"rel: ({rect['x_min']:.4f}, {rect['y_min']:.4f}, "
                        f"{rect['x_max']:.4f}, {rect['y_max']:.4f})<br>"
                        f"px:  ({px_x0}, {px_y0}) → ({px_x1}, {px_y1})"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        with col_R:
            st.markdown("**Confirm drawn boxes**")

            # Validation checks
            final_names = [r.get("field_name", "") for r in pending]
            missing = [i + 1 for i, n in enumerate(final_names) if not n]
            all_confirmed = set(a["field_name"] for a in confirmed)
            duplicates = [n for n in final_names if n and n in all_confirmed]

            if missing:
                st.markdown(
                    f'<div class="warn-card">⚠️ Box(es) {missing} have no field name.</div>',
                    unsafe_allow_html=True,
                )
            if duplicates:
                st.markdown(
                    f'<div class="warn-card">⚠️ Duplicate field name(s): '
                    f'{list(set(duplicates))}. These will overwrite existing annotations.</div>',
                    unsafe_allow_html=True,
                )

            can_confirm = not missing
            if st.button(
                f"✅ Confirm {len(pending)} box(es)",
                type="primary",
                disabled=not can_confirm,
                use_container_width=True,
            ):
                new_anns = []
                for rect in pending:
                    name = rect.get("field_name", "")
                    if not name:
                        continue
                    new_anns.append({
                        "field_name": name,
                        "x_min": rect["x_min"],
                        "y_min": rect["y_min"],
                        "x_max": rect["x_max"],
                        "y_max": rect["y_max"],
                    })

                # Merge: overwrite any same-named existing annotations
                existing_names_map = {
                    a["field_name"]: a for a in confirmed
                }
                for ann in new_anns:
                    existing_names_map[ann["field_name"]] = ann

                st.session_state.tmpl_annotations   = list(existing_names_map.values())
                st.session_state.tmpl_pending_rects = []
                st.session_state.tmpl_canvas_key   += 1  # reset canvas
                logger.info(
                    f"Confirmed {len(new_anns)} annotations for "
                    f"template {st.session_state.tmpl_template_id}"
                )
                st.success(f"✅ {len(new_anns)} annotation(s) confirmed.")
                st.rerun()

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4 — SAVED ANNOTATIONS TABLE + PERSIST TO MONGODB
    # ══════════════════════════════════════════════════════════════════════════

    confirmed = st.session_state.tmpl_annotations
    if confirmed:
        st.markdown(
            '<div class="step-header">'
            f'Step 4 — Review & Save ({len(confirmed)} annotation(s))'
            '</div>',
            unsafe_allow_html=True,
        )

        col_table, col_actions = st.columns([3, 1])

        with col_table:
            # Build HTML annotation table
            rows_html = ""
            for i, ann in enumerate(confirmed):
                color = BOX_COLORS[i % len(BOX_COLORS)]
                px_x0 = int(ann["x_min"] * img_w)
                px_y0 = int(ann["y_min"] * img_h)
                px_x1 = int(ann["x_max"] * img_w)
                px_y1 = int(ann["y_max"] * img_h)
                rows_html += (
                    f"<tr>"
                    f"<td><span class='color-dot' style='background:{color}'></span>{i+1}</td>"
                    f"<td><strong>{ann['field_name']}</strong></td>"
                    f"<td>{ann['x_min']:.5f}</td>"
                    f"<td>{ann['y_min']:.5f}</td>"
                    f"<td>{ann['x_max']:.5f}</td>"
                    f"<td>{ann['y_max']:.5f}</td>"
                    f"<td style='color:#666;font-size:0.78rem'>"
                    f"({px_x0},{px_y0})→({px_x1},{px_y1})</td>"
                    f"</tr>"
                )

            st.markdown(
                f"<table class='ann-table'>"
                f"<thead><tr>"
                f"<th>#</th><th>Field name</th>"
                f"<th>x_min</th><th>y_min</th><th>x_max</th><th>y_max</th>"
                f"<th>Pixels (actual image)</th>"
                f"</tr></thead>"
                f"<tbody>{rows_html}</tbody>"
                f"</table>",
                unsafe_allow_html=True,
            )

        with col_actions:
            st.markdown("**Actions**")

            # Individual delete
            del_target = st.selectbox(
                "Delete annotation",
                ["— select —"] + [a["field_name"] for a in confirmed],
                key="del_ann_select",
            )
            if st.button("🗑️ Remove selected", use_container_width=True):
                if del_target != "— select —":
                    st.session_state.tmpl_annotations = [
                        a for a in confirmed if a["field_name"] != del_target
                    ]
                    logger.info(f"Removed annotation '{del_target}'")
                    st.rerun()

            st.markdown("---")

            # Reload from DB
            if st.button("🔃 Reload from DB", use_container_width=True,
                        help="Discard local changes and reload annotations from MongoDB"):
                tmpl = api_get(f"/templates/{st.session_state.tmpl_template_id}")
                if tmpl:
                    st.session_state.tmpl_annotations   = tmpl.get("annotations", [])
                    st.session_state.tmpl_pending_rects = []
                    st.session_state.tmpl_canvas_key   += 1
                    st.success("Reloaded from database.")
                    st.rerun()

            st.markdown("---")

            # Save to MongoDB
            if st.button(
                f"💾 Save to MongoDB",
                type="primary",
                use_container_width=True,
                help="Send all annotations to the FastAPI backend",
            ):
                payload = {"annotations": confirmed}
                logger.info(
                    f"Saving {len(confirmed)} annotations for "
                    f"template {st.session_state.tmpl_template_id}: {payload}"
                )
                with st.spinner("Saving…"):
                    result = api_post_json(
                        f"/templates/{st.session_state.tmpl_template_id}/annotate",
                        payload,
                    )
                if result:
                    st.markdown(
                        f'<div class="success-card">'
                        f"✅ <strong>Saved {len(confirmed)} annotations</strong> "
                        f"to MongoDB for template "
                        f"<code>{st.session_state.tmpl_template_id}</code>."
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    logger.info(
                        f"Successfully saved {len(confirmed)} annotations "
                        f"for template {st.session_state.tmpl_template_id}"
                    )

        # Preview: annotated image
        with st.expander("🖼️ Annotation preview", expanded=True):
            preview = draw_relative_annotations(img, confirmed)
            st.image(preview, caption="Annotations overlaid on processed cheque", width="stretch")

        # JSON preview
        with st.expander("📦 Annotation JSON (what gets sent to API)"):
            st.json({"annotations": confirmed})

    # Bottom: clear everything
    st.markdown("---")
    if st.button("🔄 Clear & Start Over", help="Reset the entire template manager state"):
        reset_template_state()
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PROCESS CHEQUE
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🔍 Process Cheque":
    st.markdown("## 🔍 Process Cheque")
    st.markdown("Upload a cheque image — the system preprocesses it, matches a template, and extracts all annotated fields.")

    col_upload, col_settings = st.columns([3, 1])

    with col_settings:
        threshold = st.slider(
            "Match threshold", 0.1, 1.0, 0.5, 0.05,
            help="Minimum cosine similarity (0 = loose, 1 = strict)"
        )
        banks_for_filter = fetch_banks()
        bank_filter_opts = ["All banks"] + [b["name"] for b in banks_for_filter]
        bank_filter_sel = st.selectbox("Restrict to bank", bank_filter_opts)
        bank_filter_id = None
        if bank_filter_sel != "All banks":
            matched = next((b for b in banks_for_filter if b["name"] == bank_filter_sel), None)
            if matched:
                bank_filter_id = matched["id"]

    with col_upload:
        cheque_file = st.file_uploader(
            "Upload cheque image",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            key="process_upload",
        )

    if cheque_file:
        preview = Image.open(cheque_file).convert("RGB")
        st.image(preview, caption="Raw uploaded cheque (preprocessing runs server-side)", width="stretch")

        if st.button("🚀 Run OCR Pipeline", type="primary", use_container_width=True):
            with st.spinner("🔄 Preprocessing → Embedding → Matching → OCR…"):
                cheque_file.seek(0)
                params: dict = {"similarity_threshold": threshold}
                if bank_filter_id:
                    params["bank_id"] = bank_filter_id
                try:
                    r = requests.post(
                        f"{API_BASE}/process/",
                        files={"file": (cheque_file.name, cheque_file.read(), "image/jpeg")},
                        params=params,
                        timeout=180,
                    )
                    r.raise_for_status()
                    result = r.json()
                except requests.exceptions.ConnectionError:
                    st.error("❌ API offline.")
                    result = None
                except Exception as exc:
                    st.error(f"Processing failed: {exc}")
                    result = None

            if result:
                if result.get("error"):
                    st.error(f"⚠️ {result['error']}")
                else:
                    st.markdown("---")
                    st.markdown("### ✅ Extraction Results")

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Bank",       result.get("matched_bank_name", "?"))
                    m2.metric("Template",   (result.get("matched_template_filename") or "?")[:24])
                    m3.metric("Similarity", f"{result.get('similarity_score', 0):.1%}")
                    m4.metric("Time",       f"{result.get('processing_time_ms', 0):.0f} ms")

                    steps = result.get("preprocessing_steps", [])
                    if steps:
                        with st.expander("🔬 Preprocessing audit log"):
                            for s in steps:
                                st.markdown(f"- `{s}`")
                            st.caption(
                                f"Skew corrected: **{result.get('preprocessing_skew_deg', 0):.2f}°** | "
                                f"Orientation rotated: **{result.get('preprocessing_orientation', 0)}°**"
                            )

                    st.markdown("---")
                    fields = result.get("extracted_fields", {})
                    if fields:
                        st.markdown("### 📄 Extracted Fields")
                        for fname, fval in fields.items():
                            c1, c2 = st.columns([1, 2])
                            c1.markdown(
                                f'<div style="background:#f0f4ff;padding:0.5rem 0.75rem;'
                                f'border-left:4px solid #3949ab;border-radius:4px;'
                                f'font-size:0.85rem;font-weight:600">'
                                f'{fname.replace("_", " ").title()}</div>',
                                unsafe_allow_html=True,
                            )
                            c2.text_input(
                                "", value=fval or "*(not detected)*",
                                key=f"res_{fname}", label_visibility="collapsed",
                            )
                    else:
                        st.warning("No fields extracted — check that the matched template has annotations.")

                    with st.expander("📦 Raw JSON response"):
                        st.json(result)

                    st.download_button(
                        "⬇️ Download JSON",
                        data=json.dumps(result, indent=2),
                        file_name="cheque_result.json",
                        mime="application/json",
                    )


# ═══════════════════════════════════════════════════════════════════════════════
# TEMPLATES GALLERY
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Templates Gallery":
    st.markdown("## 📊 Templates Gallery")

    banks = fetch_banks()
    if not banks:
        st.info("No banks yet. Go to **🏦 Manage Banks** to create one first.")
        st.stop()

    templates_all = api_get("/templates/") or []
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("Total Banks",     len(banks))
    col_m2.metric("Total Templates", len(templates_all))
    st.markdown("---")

    by_bank: dict[str, list] = {}
    for t in templates_all:
        by_bank.setdefault(t.get("bank_name", "Unknown"), []).append(t)

    if not by_bank:
        st.info("No templates yet. Use **📋 Template Manager** to add some.")
    else:
        for bname, tmpls in sorted(by_bank.items()):
            st.markdown(
                f'<div class="bank-card">🏦 <strong>{bname}</strong>'
                f' — {len(tmpls)} template(s)</div>',
                unsafe_allow_html=True,
            )

            n_cols = min(3, len(tmpls))
            cols = st.columns(n_cols)
            for idx, tmpl in enumerate(tmpls):
                with cols[idx % n_cols]:
                    with st.container():
                        # Try to load and overlay annotations on stored processed image
                        try:
                            img = Image.open(tmpl["image_path"]).convert("RGB")
                            if tmpl.get("annotations"):
                                display_img = draw_relative_annotations(img, tmpl["annotations"])
                            else:
                                display_img = img
                            st.image(display_img, width="stretch")
                        except Exception:
                            st.caption("📷 Image file not accessible")

                        st.caption(f"**{tmpl['image_filename']}**")
                        col_a, col_b = st.columns(2)
                        col_a.caption(f"Fields: {tmpl['annotation_count']}")
                        col_b.caption(f"Embedding: {'✅' if tmpl['has_embedding'] else '❌'}")

                        if tmpl.get("annotations"):
                            with st.expander("📐 Annotations"):
                                for ann in tmpl["annotations"]:
                                    st.markdown(
                                        f"**{ann['field_name']}**: "
                                        f"({ann['x_min']:.4f}, {ann['y_min']:.4f}, "
                                        f"{ann['x_max']:.4f}, {ann['y_max']:.4f})"
                                    )

                        if st.button("🗑️ Delete template", key=f"del_tmpl_{tmpl['id']}"):
                            if api_delete(f"/templates/{tmpl['id']}"):
                                st.rerun()

            st.markdown("---")