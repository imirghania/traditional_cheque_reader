"""
utils/image.py
==============
PIL-level helpers: annotation overlays and coordinate math.
No Streamlit imports here — these are pure image-processing functions.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

# Canvas display width (px). Height is computed from image aspect ratio.
CANVAS_DISPLAY_W = 900

# Color palette for annotation overlays (one per field, cycling)
BOX_COLORS = [
    "#e53935", "#00897b", "#1e88e5", "#8e24aa",
    "#f4511e", "#039be5", "#43a047", "#d81b60",
    "#6d4c41", "#00acc1", "#7cb342", "#fb8c00",
]

# Predefined field names for the dropdown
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


# ── Coordinate math ────────────────────────────────────────────────────────────

def canvas_rect_to_relative(
    obj: dict,
    canvas_w: int,
    canvas_h: int,
    img_w: int,
    img_h: int,
) -> Optional[dict[str, float]]:
    """
    Convert a Fabric.js rect object → relative [0,1] coordinates on the actual image.

    Handles:
    - scaleX / scaleY transform factors applied by the transform tool
    - Rotated boxes (replaced by bounding box of the rotated rect with a warning)
    - Degenerate / accidental clicks (returns None)

    Coordinate contract
    -------------------
    scale_x = img_w / canvas_w
    scale_y = img_h / canvas_h

    x_min_px  = left              * scale_x
    x_max_px  = (left + width)    * scale_x
    y_min_px  = top               * scale_y
    y_max_px  = (top  + height)   * scale_y

    x_min_rel = clamp(x_min_px / img_w, 0, 1)
    … (similarly for the other three corners)
    """
    try:
        left   = float(obj.get("left",   0))
        top    = float(obj.get("top",    0))
        width  = float(obj.get("width",  0)) * float(obj.get("scaleX", 1))
        height = float(obj.get("height", 0)) * float(obj.get("scaleY", 1))
        angle  = float(obj.get("angle",  0))

        if abs(angle) > 1.0:
            rad = math.radians(angle)
            cos_a, sin_a = abs(math.cos(rad)), abs(math.sin(rad))
            bbox_w = width * cos_a + height * sin_a
            bbox_h = width * sin_a + height * cos_a
            cx = left + width / 2
            cy = top  + height / 2
            left, top, width, height = cx - bbox_w / 2, cy - bbox_h / 2, bbox_w, bbox_h

        if width <= 2 or height <= 2:
            return None  # Degenerate / accidental click

        sx = img_w / canvas_w
        sy = img_h / canvas_h

        def clamp(v: float) -> float:
            return round(max(0.0, min(1.0, v)), 6)

        return {
            "x_min": clamp((left         ) * sx / img_w),
            "y_min": clamp((top          ) * sy / img_h),
            "x_max": clamp((left + width ) * sx / img_w),
            "y_max": clamp((top  + height) * sy / img_h),
        }
    except Exception as exc:
        logger.warning(f"[canvas_rect_to_relative] Failed on obj {obj}: {exc}")
        return None


# ── Overlay rendering ──────────────────────────────────────────────────────────

def draw_relative_annotations(
    image: Image.Image,
    annotations: list[dict],
    alpha: int = 40,
) -> Image.Image:
    """
    Overlay filled + outlined bounding boxes on a PIL image.
    Uses relative [0,1] coordinates stored in each annotation dict.
    Returns a new RGB image; original is not mutated.
    """
    img = image.copy().convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    for i, ann in enumerate(annotations):
        hex_color = BOX_COLORS[i % len(BOX_COLORS)]
        r, g, b = (
            int(hex_color[1:3], 16),
            int(hex_color[3:5], 16),
            int(hex_color[5:7], 16),
        )
        x0, y0 = int(ann["x_min"] * w), int(ann["y_min"] * h)
        x1, y1 = int(ann["x_max"] * w), int(ann["y_max"] * h)

        draw.rectangle([x0, y0, x1, y1], fill=(r, g, b, alpha))
        draw.rectangle([x0, y0, x1, y1], outline=(r, g, b, 230), width=3)

        label   = ann.get("field_name", "?")
        lx, ly  = x0 + 4, max(0, y0 - 20)
        text_w  = min(len(label) * 8 + 8, w - lx)
        draw.rectangle([lx, ly, lx + text_w, ly + 18], fill=(r, g, b, 210))
        draw.text((lx + 4, ly + 2), label, fill=(255, 255, 255, 255))

    return Image.alpha_composite(img, overlay).convert("RGB")


# ── PIL I/O helpers ────────────────────────────────────────────────────────────

def pil_from_path(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def pil_from_bank_image(bank: dict, filename: str) -> Optional[Image.Image]:
    img_path = Path(bank["directory"]) / filename
    return pil_from_path(str(img_path))