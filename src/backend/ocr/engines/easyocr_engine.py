"""
EasyOCR Engine
==============

Deep-learning OCR backend.  Significantly better than Tesseract on:
    - Handwritten or stylised text (signatures, cursive amounts-in-words)
    - Noisy / low-contrast scans
    - Multi-script cheques (non-Latin character sets)

Trade-offs vs Tesseract
-----------------------
    + Higher accuracy on degraded images
    + 80+ languages out of the box
    - ~500 MB model download on first use
    - ~2–4× slower than Tesseract on CPU
    - Requires PyTorch (already a project dependency)

Installation
------------
    pip install easyocr

The engine self-registers as ``"easyocr"`` when imported.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

from src.backend.ocr.base import BaseOCREngine
from src.backend.ocr.registry import register_ocr_engine

logger = logging.getLogger(__name__)


@register_ocr_engine("easyocr")
class EasyOCREngine(BaseOCREngine):
    """
    EasyOCR backend.

    Parameters
    ----------
    languages : list[str]
        ISO 639-1 language codes. Default ``["en"]``.
        Examples: ``["en", "fr"]``, ``["ar"]``, ``["zh_tra", "en"]``.
    gpu : bool
        Use GPU if available (default False to be safe on CPU-only hosts).
    detail : int
        EasyOCR detail level: 0 = text only (used here), 1 = full bboxes.
    """

    name = "easyocr"

    def __init__(
        self,
        languages: List[str] | None = None,
        gpu: bool = True,
        detail: int = 0,
    ) -> None:
        languages = languages or ["en"]
        try:
            import easyocr # type: ignore[import]

            logger.info(
                f"[EasyOCREngine] Initializing reader "
                f"(languages={languages}, gpu={gpu}) – "
                "model download may occur on first use…"
            )
            self._reader = easyocr.Reader(languages, gpu=gpu)
            self._detail = detail
            logger.info("[EasyOCREngine] Ready.")
        except ImportError as exc:
            raise RuntimeError(
                "EasyOCR is not installed. Run: pip install easyocr"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"EasyOCR initialisation failed: {exc}"
            ) from exc

    def extract_text(self, image: np.ndarray) -> str:
        """
        Run EasyOCR on an image region.

        Accepts uint8 numpy arrays (H,W) or (H,W,3).  Converts greyscale
        to RGB internally since EasyOCR works better in colour mode.

        Returns stripped joined text; ``""`` on failure.
        """
        try:
            if image.ndim == 2:
                # Greyscale → RGB (EasyOCR expects colour)
                image = np.stack([image] * 3, axis=-1)

            results: List[str] = self._reader.readtext(
                image, detail=self._detail
            )
            text = " ".join(str(r) for r in results).strip()
            logger.debug(f"[EasyOCREngine] Extracted: {text!r}")
            return text
        except Exception as exc:
            logger.error(f"[EasyOCREngine] extract_text failed: {exc}")
            return ""