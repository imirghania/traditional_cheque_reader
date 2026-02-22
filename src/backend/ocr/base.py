"""
Base OCR Engine Interface
=========================

All OCR engines must inherit from BaseOCREngine and implement
``extract_text()``.  The class-level ``name`` attribute is the key used
for registry lookup and the OCR_ENGINE environment variable.

Using an abstract base class rather than duck-typing gives us:
    - Strict contract enforcement at import time
    - IDE auto-complete for engine authors
    - A single place to add future cross-engine concerns (e.g. confidence,
    bounding-box results, language hints)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np

logger = logging.getLogger(__name__)


class BaseOCREngine(ABC):
    """
    Abstract OCR engine.

    Subclasses MUST:
        1. Set the class variable ``name`` to a unique string identifier.
        2. Implement ``extract_text(image)`` accepting a uint8 numpy array.

    Subclasses SHOULD:
        - Raise ``RuntimeError`` in ``__init__`` if required dependencies are
            missing, so the registry can report a clear error at selection time.
        - Log at DEBUG level inside ``extract_text`` for traceability.
    """

    #: Registry key – must be set by every concrete subclass.
    name: str = ""

    @abstractmethod
    def extract_text(self, image: np.ndarray) -> str:
        """
        Extract text from a preprocessed image region.

        Parameters
        ----------
        image : np.ndarray
            Uint8 array, shape (H, W) greyscale or (H, W, 3) RGB/BGR.
            The caller is responsible for any region-cropping and
            OCR-oriented preprocessing (contrast, scaling, etc.) before
            this call.

        Returns
        -------
        str
            Extracted text, stripped of leading/trailing whitespace.
            Returns ``""`` on empty or unreadable regions; never raises.
        """
        ...

    def __repr__(self) -> str:  # pragma: no cover
        return f"<OCREngine name={self.name!r}>"