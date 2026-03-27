"""
Tesseract OCR Engine
====================

Default engine.  Fast, accurate for printed text, runs fully offline.

Installation
------------
    Ubuntu/Debian: sudo apt-get install tesseract-ocr tesseract-ocr-eng
    macOS:         brew install tesseract
    Windows:       https://github.com/UB-Mannheim/tesseract/wiki

The engine is automatically registered as ``"tesseract"`` when this module
is imported by the registry's auto-loader.

Configuration (via environment or pytesseract config string)
------------------------------------------------------------
    PSM 7  – Single text line       (good for narrow cheque fields)
    PSM 6  – Assume a single block  (better for multi-word fields like payee)
    OEM 3  – LSTM + legacy          (best accuracy on modern Tesseract)
"""

from __future__ import annotations

import logging

import numpy as np
from PIL import Image

from src.backend.ocr.base import BaseOCREngine
from src.backend.ocr.registry import register_ocr_engine

logger = logging.getLogger(__name__)


@register_ocr_engine("tesseract")
class TesseractEngine(BaseOCREngine):
    """
    Tesseract 4/5 OCR engine via pytesseract.

    Parameters
    ----------
    psm : int
        Page segmentation mode (default 7 – single line).
        Use 6 for multi-line / block fields.
    oem : int
        OCR engine mode (default 3 – LSTM + legacy).
    lang : str
        Language(s) to use, e.g. ``"eng"`` or ``"eng+fra"``.
    whitelist : str or None
        If provided, passed as ``tessedit_char_whitelist`` to restrict
        recognised characters (e.g. ``"0123456789"`` for amount fields).
    """

    name = "tesseract"

    def __init__(
        self,
        psm: int = 7,
        oem: int = 3,
        lang: str = "eng",
        whitelist: str | None = None,
    ) -> None:
        try:
            import pytesseract #type: ignore[import]

            pytesseract.get_tesseract_version()  # Validate binary exists
            self._tess = pytesseract
            logger.info(
                f"[TesseractEngine] Initialized "
                f"(psm={psm}, oem={oem}, lang={lang!r})"
            )
        except Exception as exc:
            raise RuntimeError(
                f"Tesseract binary not found or pytesseract not installed: {exc}. "
                "Install: sudo apt-get install tesseract-ocr"
            ) from exc

        self.psm = psm
        self.oem = oem
        self.lang = lang
        self.whitelist = whitelist

    def extract_text(self, image: np.ndarray) -> str:
        """
        Run Tesseract on an image region.

        Accepts:
            - numpy uint8 array (H, W) greyscale or (H, W, 3) RGB/BGR
            - PIL Image (passed through unchanged)

        Returns stripped text string; returns ``""`` on any failure.
        """
        try:
            pil_image = self._to_pil(image)
            config = f"--psm {self.psm} --oem {self.oem}"
            if self.whitelist:
                config += f" -c tessedit_char_whitelist={self.whitelist}"

            text = self._tess.image_to_string(
                pil_image, lang=self.lang, config=config
            )
            result = text.strip()
            logger.debug(f"[TesseractEngine] Extracted: {result!r}")
            return result
        except Exception as exc:
            logger.error(f"[TesseractEngine] extract_text failed: {exc}")
            return ""

    # ── Private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _to_pil(image: np.ndarray | Image.Image) -> Image.Image:
        if isinstance(image, Image.Image):
            return image
        if image.ndim == 2:
            return Image.fromarray(image, mode="L")
        if image.ndim == 3 and image.shape[2] == 3:
            return Image.fromarray(image, mode="RGB")
        raise ValueError(f"Unsupported image shape: {image.shape}")