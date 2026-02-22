"""
Bank Cheque OCR System — Streamlit Frontend (v2)

Pages:
    🏠 Home              — Overview and quick-start guide
    🏦 Manage Banks      — Create banks, view directory structure
    📋 Template Manager  — Upload new / annotate existing cheque images (per bank)
    🔍 Process Cheque    — Upload cheque → OCR extraction results
    📊 Templates Gallery — Browse all templates organized by bank
"""

import json
from pathlib import Path
from typing import Optional

import requests
import streamlit as st
from PIL import Image, ImageDraw

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Bank Cheque OCR",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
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
.field-card {
    background: #f0f4ff; padding: 0.75rem; border-radius: 6px;
    border-left: 4px solid #3949ab; margin-bottom: 0.4rem;
    font-family: monospace; font-size: 0.85rem;
}
.success-card {
    background: #e8f5e9; padding: 1rem; border-radius: 8px;
    border-left: 4px solid #2e7d32; margin-bottom: 1rem;
}
.warning-card {
    background: #fff8e1; padding: 1rem; border-radius: 8px;
    border-left: 4px solid #f9a825; margin-bottom: 1rem;
}
.coord-display {
    background: #263238; color: #80cbc4; padding: 0.75rem;
    border-radius: 6px; font-family: monospace; font-size: 0.82rem;
}
</style>
""", unsafe_allow_html=True)


# ─── API Helpers ──────────────────────────────────────────────────────────────

def api_get(endpoint: str) -> Optional[dict | list]:
    try:
        r = requests.get(f"{API_BASE}{endpoint}", timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ API offline. Start FastAPI: `uvicorn backend.main:app --reload`")
        return None
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


def api_post_json(endpoint: str, data: dict) -> Optional[dict]:
    try:
        r = requests.post(f"{API_BASE}{endpoint}", 
                        json=data, 
                        timeout=30
                        )
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


def api_post_file(endpoint: str, 
                file_bytes: bytes, 
                filename: str, 
                params: dict | None = None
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
        st.error(f"API error: {exc}")
        return None


def api_delete(endpoint: str, 
            params: dict | None = None) -> bool:
    try:
        r = requests.delete(f"{API_BASE}{endpoint}", params=params or {}, timeout=15)
        return r.status_code in (200, 204)
    except Exception:
        return False


# ─── Utilities ────────────────────────────────────────────────────────────────

FIELD_COLORS = [
    "#e53935", "#00897b", "#1e88e5", "#8e24aa",
    "#f4511e", "#039be5", "#43a047", "#d81b60",
]


def draw_relative_annotations(
    image: Image.Image, annotations: list[dict]
) -> Image.Image:
    """
    Draw bounding boxes on image using RELATIVE coordinates.
    Converts [0,1] fractions → pixels before drawing.
    """
    img = image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    for i, ann in enumerate(annotations):
        color = FIELD_COLORS[i % len(FIELD_COLORS)]
        # Convert relative → pixel
        x0 = int(ann["x_min"] * w)
        y0 = int(ann["y_min"] * h)
        x1 = int(ann["x_max"] * w)
        y1 = int(ann["y_max"] * h)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        label = ann["field_name"]
        text_y = max(0, y0 - 18)
        draw.rectangle([x0, text_y, x0 + len(label) * 7 + 8, text_y + 16], fill=color)
        draw.text((x0 + 4, text_y + 2), label, fill="white")
    return img


def relative_to_pixels(
    x_min_rel: float, y_min_rel: float,
    x_max_rel: float, y_max_rel: float,
    img_w: int, img_h: int,
) -> tuple[int, int, int, int]:
    return (
        int(x_min_rel * img_w), int(y_min_rel * img_h),
        int(x_max_rel * img_w), int(y_max_rel * img_h),
    )


def fetch_banks() -> list[dict]:
    data = api_get("/banks")
    return data if data else []


def fetch_bank_images(bank_id: str) -> list[str]:
    data = api_get(f"/banks/{bank_id}/images")
    return data if data else []


def pil_from_bank_image(bank: dict, filename: str) -> Optional[Image.Image]:
    """Load a PIL image from a bank's directory path."""
    img_path = Path(bank["directory"]) / filename
    try:
        return Image.open(img_path).convert("RGB")
    except Exception:
        return None


# ─── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.markdown("## 🏦 Cheque OCR System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "🏦 Manage Banks", "📋 Template Manager",
    "🔍 Process Cheque", "📊 Templates Gallery"],
    label_visibility="collapsed",
)

with st.sidebar:
    st.markdown("### API Status")
    health = api_get("/health")
    if health:
        st.success("✅ Connected")
        st.caption(f"OCR: **{health.get('ocr_engine','?')}**")
        st.caption(f"DB: **{health.get('mongo_db','?')}**")
        st.caption(f"GPU: {'✅' if health.get('cuda_available') else '❌ CPU'}")
    else:
        st.error("❌ API Offline")

    # Quick bank selector used across pages
    st.markdown("---")
    st.markdown("### Active Bank")
    banks = fetch_banks()
    if banks:
        bank_names = [b["name"] for b in banks]
        sel_idx = st.selectbox(
            "Select bank", range(len(bank_names)),
            format_func=lambda i: bank_names[i],
            key="sidebar_bank_idx",
            label_visibility="collapsed",
        )
        st.session_state["active_bank"] = banks[sel_idx]
    else:
        st.info("No banks yet. Create one →")
        st.session_state["active_bank"] = None


# ═══════════════════════════════════════════════════════════════════════════════
# HOME
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div class="main-header">
        <h1>🏦 Bank Cheque OCR System</h1>
        <p>Multi-bank template management · Siamese Network matching · Automated field extraction</p>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, icon, title, desc in [
        (c1, "🏦", "Banks", "Organize templates by financial institution"),
        (c2, "📋", "Annotate", "Draw relative bounding boxes on cheque fields"),
        (c3, "🧠", "Match", "Siamese network finds the right template"),
        (c4, "🔍", "Extract", "OCR reads each annotated field"),
    ]:
        col.markdown(
            f"<div style='background:white;padding:1rem;border-radius:8px;"
            f"box-shadow:0 1px 3px rgba(0,0,0,.1);text-align:center'>"
            f"<h2>{icon}</h2><h4>{title}</h4><p style='font-size:0.85rem'>{desc}</p></div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 🚀 Quickstart")
    st.markdown("""
    1. **🏦 Manage Banks** → Create a bank (e.g. "HSBC")
    2. **📋 Template Manager** → Upload cheque images for that bank
    3. **📋 Template Manager** → Annotate fields with bounding boxes *(relative coords)*
    4. *(Optional)* Train the Siamese network: `python -m training.train_siamese`
    5. **🔍 Process Cheque** → Upload any cheque → get extracted fields
    """)
    st.markdown("---")
    st.info(
        "**Coordinate System**: All annotations are stored as relative floats `[0.0, 1.0]`. "
        "`x_min=0.12` means 12% from the left edge. The system converts to pixels automatically during OCR."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MANAGE BANKS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🏦 Manage Banks":
    st.markdown("## 🏦 Manage Banks")

    # ── Create new bank ───────────────────────────────────────────────────────
    with st.expander("➕ Create New Bank", expanded=not bool(banks)):
        new_name = st.text_input(
            "Bank name", placeholder="e.g. HSBC, Barclays, NatWest"
        )
        if st.button("Create Bank", type="primary"):
            if new_name.strip():
                result = api_post_json("/banks", {"name": new_name.strip()})
                if result:
                    st.success(f"✅ Bank **{result['name']}** created!")
                    st.caption(f"Directory: `{result['directory']}`")
                    st.rerun()
            else:
                st.warning("Please enter a bank name.")

    st.markdown("---")

    # ── List banks ────────────────────────────────────────────────────────────
    banks = fetch_banks()
    if not banks:
        st.info("No banks yet. Create your first bank above.")
    else:
        st.markdown(f"### {len(banks)} Bank(s)")
        for bank in banks:
            with st.expander(
                f"🏦 **{bank['name']}** — "
                f"{bank['template_count']} template(s), "
                f"{bank['image_count']} image(s)"
            ):
                col_info, col_actions = st.columns([3, 1])
                with col_info:
                    st.markdown(
                        f'<div class="bank-card">'
                        f"**ID:** `{bank['id']}`<br>"
                        f"**Directory:** `{bank['directory']}`<br>"
                        f"**Created:** {bank['created_at'][:10]}<br>"
                        f"**Templates:** {bank['template_count']} &nbsp; "
                        f"**Images on disk:** {bank['image_count']}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    # Show image files
                    images = fetch_bank_images(bank["id"])
                    if images:
                        st.markdown("**Images in directory:**")
                        for img_name in images:
                            st.markdown(f"  • `{img_name}`")

                with col_actions:
                    if st.button(
                        "🗑️ Delete bank", key=f"del_bank_{bank['id']}"
                    ):
                        deleted = api_delete(f"/banks/{bank['id']}")
                        if deleted:
                            st.success("Deleted.")
                            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# TEMPLATE MANAGER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Template Manager":
    st.markdown("## 📋 Template Manager")

    active_bank = st.session_state.get("active_bank")
    if not active_bank:
        st.warning("⚠️ No banks exist yet. Go to **🏦 Manage Banks** to create one first.")
        st.stop()

    st.markdown(
        f'<div class="bank-card">Working with bank: <strong>{active_bank["name"]}</strong> '
        f'&nbsp;|&nbsp; Directory: <code>{active_bank["directory"]}</code></div>',
        unsafe_allow_html=True,
    )

    # ── Initialize session state ───────────────────────────────────────────────
    if "tmpl_annotations" not in st.session_state:
        st.session_state.tmpl_annotations = []
    if "tmpl_template_id" not in st.session_state:
        st.session_state.tmpl_template_id = None
    if "tmpl_image" not in st.session_state:
        st.session_state.tmpl_image = None
    if "tmpl_image_filename" not in st.session_state:
        st.session_state.tmpl_image_filename = None

    # Reset state when bank changes
    if st.session_state.get("tmpl_last_bank") != active_bank["id"]:
        st.session_state.tmpl_annotations = []
        st.session_state.tmpl_template_id = None
        st.session_state.tmpl_image = None
        st.session_state.tmpl_last_bank = active_bank["id"]

    # ── Step 1: Choose image source ────────────────────────────────────────────
    st.markdown("### Step 1 — Select Image")
    mode = st.radio(
        "Image source",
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
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption=f"{uploaded.name} ({image.width}×{image.height}px)",
                    width="stretch")

            if st.button("📤 Upload & Create Template", type="primary"):
                with st.spinner("Uploading and generating embedding…"):
                    uploaded.seek(0)
                    result = api_post_file(
                        "/templates/upload",
                        uploaded.read(),
                        uploaded.name,
                        params={"bank_id": active_bank["id"]},
                    )
                if result:
                    st.session_state.tmpl_template_id = result["id"]
                    st.session_state.tmpl_image = image
                    st.session_state.tmpl_image_filename = uploaded.name
                    st.session_state.tmpl_annotations = []
                    st.success(
                        f"✅ Template created! ID: `{result['id']}`\n\n"
                        f"Now proceed to **Step 2** to annotate fields."
                    )
                    st.rerun()

    else:  # Annotate existing
        existing_images = fetch_bank_images(active_bank["id"])
        if not existing_images:
            st.info(
                f"No images found in `{active_bank['directory']}`. "
                "Upload one using the other option above."
            )
        else:
            selected_img = st.selectbox(
                "Select image to annotate", existing_images
            )
            if selected_img:
                image = pil_from_bank_image(active_bank, selected_img)
                if image:
                    st.image(
                        image,
                        caption=f"{selected_img} ({image.width}×{image.height}px)",
                        width="stretch",
                    )

                    # Check if a template already exists for this image
                    templates_data = api_get(
                        f"/banks/{active_bank['id']}/templates"
                    ) or []
                    existing_tmpl = next(
                        (t for t in templates_data
                        if t["image_filename"] == selected_img),
                        None,
                    )

                    if existing_tmpl:
                        if st.button(
                            f"📝 Edit annotations for '{selected_img}'",
                            type="primary",
                        ):
                            # Load existing annotations
                            tmpl_full = api_get(
                                f"/templates/{existing_tmpl['id']}"
                            )
                            st.session_state.tmpl_template_id = existing_tmpl["id"]
                            st.session_state.tmpl_image = image
                            st.session_state.tmpl_image_filename = selected_img
                            st.session_state.tmpl_annotations = (
                                tmpl_full.get("annotations", [])
                                if tmpl_full else []
                            )
                            st.rerun()
                    else:
                        st.info(
                            "No template record yet for this image. "
                            "Create one to enable annotation."
                        )
                        if st.button("➕ Create Template for This Image"):
                            img_path = str(
                                Path(active_bank["directory"]) / selected_img
                            )
                            # Re-upload as template via API
                            with open(img_path, "rb") as f:
                                result = api_post_file(
                                    "/templates/upload",
                                    f.read(),
                                    selected_img,
                                    params={"bank_id": active_bank["id"]},
                                )
                            if result:
                                st.session_state.tmpl_template_id = result["id"]
                                st.session_state.tmpl_image = image
                                st.session_state.tmpl_image_filename = selected_img
                                st.session_state.tmpl_annotations = []
                                st.success("Template created. Proceed to annotation below.")
                                st.rerun()
                else:
                    st.error(f"Cannot load image from disk: `{active_bank['directory']}/{selected_img}`")

    # ── Step 2: Annotation interface ───────────────────────────────────────────
    if st.session_state.tmpl_template_id and st.session_state.tmpl_image:
        st.markdown("---")
        st.markdown(
            f"### Step 2 — Annotate Fields"
            f" &nbsp;*(Template ID: `{st.session_state.tmpl_template_id}`)*"
        )

        img: Image.Image = st.session_state.tmpl_image
        img_w, img_h = img.width, img.height

        # Show image with current annotations overlaid
        if st.session_state.tmpl_annotations:
            annotated_preview = draw_relative_annotations(
                img, st.session_state.tmpl_annotations
            )
            st.image(annotated_preview, caption="Current annotations", width="stretch")
        else:
            st.image(img, caption="No annotations yet", width="stretch")

        st.markdown(
            f'<div class="warning-card">'
            f"Image size: <strong>{img_w} × {img_h} px</strong><br>"
            f"Enter coordinates as <strong>relative fractions [0.0 → 1.0]</strong>. "
            f"x values are fractions of width ({img_w}px); y values of height ({img_h}px)."
            f"</div>",
            unsafe_allow_html=True,
        )

        # ── Add annotation form ────────────────────────────────────────────────
        with st.expander("➕ Add New Annotation", expanded=True):
            col_name, col_coords = st.columns([1, 2])

            with col_name:
                field_options = [
                    "payee_name", "amount", "amount_words", "date",
                    "account_number", "sort_code", "cheque_number",
                    "bank_name", "signature", "custom",
                ]
                field_choice = st.selectbox("Field name", field_options)
                if field_choice == "custom":
                    field_choice = st.text_input("Custom field name")

            with col_coords:
                st.markdown("**Relative coordinates** *(hover image to read pixel position, then divide)*")
                col_x, col_y = st.columns(2)
                with col_x:
                    x_min_r = st.number_input(
                        "x_min (left)", 0.0, 1.0, 0.10, 0.01, format="%.3f",
                        help=f"Fraction of width. E.g. 0.10 = {int(0.10*img_w)}px"
                    )
                    x_max_r = st.number_input(
                        "x_max (right)", 0.0, 1.0, 0.50, 0.01, format="%.3f",
                        help=f"Fraction of width. E.g. 0.50 = {int(0.50*img_w)}px"
                    )
                with col_y:
                    y_min_r = st.number_input(
                        "y_min (top)", 0.0, 1.0, 0.45, 0.01, format="%.3f",
                        help=f"Fraction of height. E.g. 0.45 = {int(0.45*img_h)}px"
                    )
                    y_max_r = st.number_input(
                        "y_max (bottom)", 0.0, 1.0, 0.65, 0.01, format="%.3f",
                        help=f"Fraction of height. E.g. 0.65 = {int(0.65*img_h)}px"
                    )

            # Live pixel preview
            if x_max_r > x_min_r and y_max_r > y_min_r:
                px = relative_to_pixels(x_min_r, y_min_r, x_max_r, y_max_r, img_w, img_h)
                st.markdown(
                    f'<div class="coord-display">'
                    f"Relative: ({x_min_r:.3f}, {y_min_r:.3f}) → ({x_max_r:.3f}, {y_max_r:.3f})<br>"
                    f"Pixels:   ({px[0]}, {px[1]}) → ({px[2]}, {px[3]})"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            col_add, col_hint = st.columns([1, 2])
            with col_add:
                add_btn = st.button("➕ Add Annotation", use_container_width=True)
            with col_hint:
                st.caption(
                    "Tip: Use image zoom tools or GIMP to read pixel coordinates, "
                    "then divide by image dimensions."
                )

            if add_btn:
                if not field_choice:
                    st.warning("Enter a field name.")
                elif x_max_r <= x_min_r or y_max_r <= y_min_r:
                    st.error("x_max must be > x_min and y_max must be > y_min.")
                else:
                    st.session_state.tmpl_annotations.append({
                        "field_name": field_choice,
                        "x_min": round(x_min_r, 6),
                        "y_min": round(y_min_r, 6),
                        "x_max": round(x_max_r, 6),
                        "y_max": round(y_max_r, 6),
                    })
                    st.success(f"Added: **{field_choice}**")
                    st.rerun()

        # ── Current annotation list ────────────────────────────────────────────
        if st.session_state.tmpl_annotations:
            st.markdown(f"#### {len(st.session_state.tmpl_annotations)} Annotation(s)")

            for i, ann in enumerate(st.session_state.tmpl_annotations):
                px = relative_to_pixels(
                    ann["x_min"], ann["y_min"],
                    ann["x_max"], ann["y_max"],
                    img_w, img_h,
                )
                c_ann, c_del = st.columns([5, 1])
                with c_ann:
                    st.markdown(
                        f'<div class="field-card">'
                        f'<span style="color:#1a237e;font-weight:bold">'
                        f'{ann["field_name"]}</span> &nbsp;|&nbsp; '
                        f'rel: ({ann["x_min"]:.3f}, {ann["y_min"]:.3f}, '
                        f'{ann["x_max"]:.3f}, {ann["y_max"]:.3f})'
                        f' &nbsp;→&nbsp; '
                        f'px: ({px[0]}, {px[1]}, {px[2]}, {px[3]})'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with c_del:
                    if st.button("🗑️", key=f"del_ann_{i}"):
                        st.session_state.tmpl_annotations.pop(i)
                        st.rerun()

            # ── Save button ────────────────────────────────────────────────────
            if st.button(
                f"💾 Save {len(st.session_state.tmpl_annotations)} Annotations",
                type="primary", use_container_width=True,
            ):
                result = api_post_json(
                    f"/templates/{st.session_state.tmpl_template_id}/annotate",
                    {"annotations": st.session_state.tmpl_annotations},
                )
                if result:
                    st.markdown(
                        '<div class="success-card">'
                        f"✅ Saved {len(st.session_state.tmpl_annotations)} annotations "
                        f"(relative coordinates) to MongoDB!"
                        "</div>",
                        unsafe_allow_html=True,
                    )

        col_reset, _ = st.columns([1, 3])
        with col_reset:
            if st.button("🔄 Clear & Start Over"):
                st.session_state.tmpl_annotations = []
                st.session_state.tmpl_template_id = None
                st.session_state.tmpl_image = None
                st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PROCESS CHEQUE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Process Cheque":
    st.markdown("## 🔍 Process Cheque")
    st.markdown("Upload a cheque to automatically identify it and extract all fields via OCR.")

    col_upload, col_settings = st.columns([3, 1])

    with col_settings:
        threshold = st.slider(
            "Match threshold", 0.1, 1.0, 0.5, 0.05,
            help="Minimum cosine similarity (0=loose, 1=strict)"
        )
        # Optional bank filter
        banks = fetch_banks()
        bank_filter_opts = ["All banks"] + [b["name"] for b in banks]
        bank_filter_sel = st.selectbox("Restrict to bank", bank_filter_opts)
        bank_filter_id = None
        if bank_filter_sel != "All banks":
            matched_bank = next(
                (b for b in banks if b["name"] == bank_filter_sel), None
            )
            if matched_bank:
                bank_filter_id = matched_bank["id"]

    with col_upload:
        cheque_file = st.file_uploader(
            "Upload cheque image",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            key="process_upload",
        )

    if cheque_file:
        image = Image.open(cheque_file).convert("RGB")
        st.image(image, caption="Uploaded cheque", use_column_width=True)

        if st.button("🚀 Run OCR Pipeline", type="primary", use_container_width=True):
            with st.spinner("🔄 Embedding → Matching → OCR…"):
                cheque_file.seek(0)
                params = {"similarity_threshold": threshold}
                if bank_filter_id:
                    params["bank_id"] = bank_filter_id
                try:
                    r = requests.post(
                        f"{API_BASE}/process/",
                        files={"file": (cheque_file.name, cheque_file.read(), "image/jpeg")},
                        params=params,
                        timeout=120,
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
                    m1.metric("Bank", result.get("matched_bank_name", "?"))
                    m2.metric("Template", result.get("matched_template_filename", "?")[:20])
                    m3.metric("Similarity", f"{result.get('similarity_score',0):.1%}")
                    m4.metric("Time", f"{result.get('processing_time_ms',0):.0f} ms")

                    st.markdown("---")

                    fields = result.get("extracted_fields", {})
                    if fields:
                        st.markdown("### 📄 Extracted Fields")
                        for fname, fval in fields.items():
                            c1, c2 = st.columns([1, 2])
                            c1.markdown(
                                f'<div class="field-card" style="border-left-color:#1a237e">'
                                f'<strong>{fname.replace("_"," ").title()}</strong>'
                                f'</div>', unsafe_allow_html=True
                            )
                            c2.text_input(
                                "", value=fval or "*(not detected)*",
                                key=f"res_{fname}", label_visibility="collapsed"
                            )
                    else:
                        st.warning("No fields extracted.")

                    with st.expander("📦 Raw JSON"):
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
        st.info("No banks yet. Go to **🏦 Manage Banks** first.")
        st.stop()

    templates_all = api_get("/templates/") or []
    st.metric("Total Templates", len(templates_all))
    st.markdown("---")

    # Group by bank
    by_bank: dict[str, list] = {}
    for t in templates_all:
        bname = t.get("bank_name", "Unknown")
        by_bank.setdefault(bname, []).append(t)

    if not by_bank:
        st.info("No templates yet. Use **📋 Template Manager** to add some.")
    else:
        for bname, tmpls in sorted(by_bank.items()):
            st.markdown(
                f'<div class="bank-card">🏦 <strong>{bname}</strong>'
                f" — {len(tmpls)} template(s)</div>",
                unsafe_allow_html=True,
            )

            cols = st.columns(min(3, len(tmpls)))
            for col, tmpl in zip(cols * 10, tmpls):
                with col:
                    with st.container():
                        # Try to load image
                        try:
                            img = Image.open(tmpl["image_path"]).convert("RGB")
                            if tmpl["annotations"]:
                                img = draw_relative_annotations(img, tmpl["annotations"])
                            st.image(img, use_column_width=True)
                        except Exception:
                            st.caption("📷 Image not accessible")

                        st.caption(f"**{tmpl['image_filename']}**")
                        st.caption(
                            f"Fields: {tmpl['annotation_count']} | "
                            f"Embedding: {'✅' if tmpl['has_embedding'] else '❌'}"
                        )

                        # Show relative annotations
                        if tmpl["annotations"]:
                            with st.expander("View annotations"):
                                for ann in tmpl["annotations"]:
                                    st.markdown(
                                        f"**{ann['field_name']}**: "
                                        f"({ann['x_min']:.3f}, {ann['y_min']:.3f}, "
                                        f"{ann['x_max']:.3f}, {ann['y_max']:.3f})"
                                    )

                        if st.button("🗑️ Delete", key=f"del_tmpl_{tmpl['id']}"):
                            api_delete(f"/templates/{tmpl['id']}")
                            st.rerun()

            st.markdown("---")