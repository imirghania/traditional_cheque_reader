"""
OCR Package
===========

Public API:
    from backend.ocr import get_ocr_engine, list_engines
    from backend.ocr.base import BaseOCREngine
    from backend.ocr.image_utils import crop_annotation_region, preprocess_for_ocr

Engine selection:
    engine_cls = get_ocr_engine("tesseract")   # returns the CLASS
    engine     = engine_cls()                   # instantiate
    text       = engine.extract_text(img_array)
"""

from src.backend.ocr.registry import get_ocr_engine, list_engines, register_ocr_engine
from src.backend.ocr.base import BaseOCREngine
from src.backend.ocr.image_utils import crop_annotation_region, preprocess_for_ocr

__all__ = [
    "get_ocr_engine",
    "list_engines",
    "register_ocr_engine",
    "BaseOCREngine",
    "crop_annotation_region",
    "preprocess_for_ocr",
]