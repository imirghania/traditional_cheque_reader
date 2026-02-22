"""
Image utility functions for cropping annotation regions from cheque images.

Coordinate System:
    Annotations are stored as RELATIVE floats in [0.0, 1.0].
    Before cropping, they must be converted to absolute pixels:
        x_min_px = int(x_min_rel * image_width)
        y_min_px = int(y_min_rel * image_height)
        ... etc.
"""

import logging
from PIL import Image
from src.backend.models.cheque_template import Annotation

logger = logging.getLogger(__name__)


def crop_annotation_region(
    image: Image.Image, annotation: Annotation
) -> Image.Image:
    """
    Crop a bounding box region from a PIL image.

    Converts relative [0,1] annotation coordinates to absolute pixel
    coordinates before cropping.

    Args:
        image: Full cheque PIL image
        annotation: Annotation with RELATIVE x_min, y_min, x_max, y_max
    Returns:
        Cropped PIL Image

    Example:
        image size = 1000 × 400 px
        annotation: x_min=0.10, y_min=0.52, x_max=0.42, y_max=0.65
        → crop: (100, 208, 420, 260)
    """
    img_width, img_height = image.size

    # Convert relative → pixel coordinates via the model helper
    x_min_px, y_min_px, x_max_px, y_max_px = annotation.to_pixels(
        img_width, img_height
    )

    # Clamp to image bounds
    x_min_px = max(0, x_min_px)
    y_min_px = max(0, y_min_px)
    x_max_px = min(img_width, x_max_px)
    y_max_px = min(img_height, y_max_px)

    if x_max_px <= x_min_px or y_max_px <= y_min_px:
        logger.warning(
            f"Invalid crop region for '{annotation.field_name}' after conversion: "
            f"relative=({annotation.x_min:.3f},{annotation.y_min:.3f},"
            f"{annotation.x_max:.3f},{annotation.y_max:.3f}) "
            f"→ pixels=({x_min_px},{y_min_px},{x_max_px},{y_max_px}) "
            f"on {img_width}×{img_height} image. Returning full image."
        )
        return image

    logger.debug(
        f"Crop '{annotation.field_name}': "
        f"rel=({annotation.x_min:.3f},{annotation.y_min:.3f},"
        f"{annotation.x_max:.3f},{annotation.y_max:.3f}) "
        f"→ px=({x_min_px},{y_min_px},{x_max_px},{y_max_px})"
    )
    return image.crop((x_min_px, y_min_px, x_max_px, y_max_px))


def preprocess_for_ocr(image: Image.Image) -> Image.Image:
    """
    Preprocess a cropped region to improve OCR accuracy.

    Steps:
        1. Convert to grayscale (removes color noise)
        2. Scale up if too small (OCR performs better at higher resolutions)
        3. Apply mild sharpening
    """
    from PIL import ImageFilter

    img = image.convert("L")  # Grayscale

    # Scale up to at least 200px height for better OCR
    w, h = img.size
    if h < 200:
        scale = 200 / h
        img = img.resize((int(w * scale), 200), Image.Resampling.LANCZOS)

    # Mild sharpening
    img = img.filter(ImageFilter.SHARPEN)

    return img