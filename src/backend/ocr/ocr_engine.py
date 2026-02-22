"""
OCR Engine abstraction layer.

Supports:
    - Tesseract (via pytesseract) — default, fast, well-tested
    - EasyOCR — deep-learning based, better accuracy for noisy images

Configure via OCR_ENGINE environment variable: "tesseract" or "easyocr"

Installation:
    Tesseract: sudo apt-get install tesseract-ocr
    EasyOCR:   pip install easyocr (models download on first use)
"""

import logging
from abc import ABC, abstractmethod
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class BaseOCREngine(ABC):
    """Abstract OCR engine interface."""

    @abstractmethod
    def extract_text(self, image: Image.Image) -> str:
        """Extract text from a PIL image region."""
        pass


class TesseractOCREngine(BaseOCREngine):
    """
    Tesseract OCR engine using pytesseract.

    Config flags used:
        --psm 7  : Single line of text (good for cheque fields)
        --oem 3  : LSTM + legacy engine (best accuracy)
    """

    def __init__(self):
        try:
            import pytesseract
            self._tesseract = pytesseract
            # Verify installation
            pytesseract.get_tesseract_version()
            logger.info("TesseractOCREngine initialized.")
        except Exception as e:
            raise RuntimeError(
                f"Tesseract not available: {e}. "
                "Install with: sudo apt-get install tesseract-ocr"
            )

    def extract_text(self, image: Image.Image) -> str:
        """
        Args:
            image: PIL Image of the cropped cheque region
        Returns:
            Extracted text string (stripped)
        """
        config = "--psm 7 --oem 3"
        try:
            text = self._tesseract.image_to_string(image, config=config)
            return text.strip()
        except Exception as e:
            logger.error(f"Tesseract OCR failed: {e}")
            return ""


class EasyOCREngine(BaseOCREngine):
    """
    EasyOCR engine — deep-learning based OCR.
    Better for handwritten text and noisy images.
    First run downloads ~500MB of models.
    """

    def __init__(self, languages: list[str] = ["en"]):
        try:
            import easyocr
            self._reader = easyocr.Reader(languages, gpu=False)
            logger.info("EasyOCREngine initialized.")
        except ImportError:
            raise RuntimeError(
                "EasyOCR not installed. Run: pip install easyocr"
            )

    def extract_text(self, image: Image.Image) -> str:
        """
        Args:
            image: PIL Image of the cropped cheque region
        Returns:
            Extracted text string (joined from all detected regions)
        """
        try:
            img_array = np.array(image)
            results = self._reader.readtext(img_array, detail=0)
            return " ".join(results).strip()
        except Exception as e:
            logger.error(f"EasyOCR failed: {e}")
            return ""


def get_ocr_engine(engine_name: str = "tesseract") -> BaseOCREngine:
    """
    Factory function to instantiate the configured OCR engine.

    Args:
        engine_name: "tesseract" or "easyocr"
    Returns:
        Instantiated OCR engine
    """
    engines = {
        "tesseract": TesseractOCREngine,
        "easyocr": EasyOCREngine,
    }
    engine_cls = engines.get(engine_name.lower())
    if engine_cls is None:
        raise ValueError(
            f"Unknown OCR engine '{engine_name}'. Choose: {list(engines.keys())}"
        )
    return engine_cls()