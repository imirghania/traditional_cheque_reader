"""
OCR Engine Registry
===================

Why registry pattern?
---------------------
The Registry Pattern decouples *selection* of an OCR backend from its
*implementation*.  Benefits:

  1. **Open/Closed Principle** – adding a new engine (EasyOCR, PaddleOCR,
    AWS Textract …) requires zero changes to the caller; only a new file
    in ``backend/ocr/engines/`` is needed.

  2. **Runtime selection** – the active engine is chosen via an environment
    variable (``OCR_ENGINE``), making deployment-time swaps trivial without
    redeployment.

  3. **Lazy initialisation** – heavy models (EasyOCR downloads ~500 MB) are
    only loaded when that engine is first requested, not at import time.

  4. **Self-registration via decorators** – engines advertise themselves by
    decorating their class; the registry never needs manual updates.

Usage
-----
    # Defining an engine (in engines/my_engine.py):
    from backend.ocr.registry import register_ocr_engine
    from backend.ocr.base import BaseOCREngine

    @register_ocr_engine("myengine")
    class MyEngine(BaseOCREngine):
        name = "myengine"
        def extract_text(self, image): ...

    # Selecting + instantiating (in service code):
    from backend.ocr.registry import get_ocr_engine
    engine = get_ocr_engine("tesseract")()
    text   = engine.extract_text(image_array)

Auto-loading
------------
All files in ``backend/ocr/engines/`` are imported automatically when this
module is first loaded, ensuring every engine self-registers.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import Dict, Type

from src.backend.ocr.base import BaseOCREngine

logger = logging.getLogger(__name__)

# Global registry: engine_name → engine class (NOT an instance)
OCR_REGISTRY: Dict[str, Type[BaseOCREngine]] = {}


def register_ocr_engine(name: str):
    """
    Class decorator that registers an OCR engine class under the given name.

    Example
    -------
    @register_ocr_engine("tesseract")
    class TesseractEngine(BaseOCREngine):
        ...
    """
    def decorator(cls: Type[BaseOCREngine]) -> Type[BaseOCREngine]:
        if name in OCR_REGISTRY:
            logger.warning(
                f"[OCR Registry] Engine '{name}' is being overwritten by {cls}"
            )
        cls.name = name
        OCR_REGISTRY[name] = cls
        logger.debug(f"[OCR Registry] Registered engine: '{name}' → {cls.__name__}")
        return cls

    return decorator


def get_ocr_engine(name: str) -> Type[BaseOCREngine]:
    """
    Look up and return the engine *class* for ``name``.

    Triggers auto-loading of all engine modules on first call so engines
    don't need to be imported manually.

    Parameters
    ----------
    name : str
        Registry key (e.g. ``"tesseract"``, ``"easyocr"``).

    Returns
    -------
    Type[BaseOCREngine]
        The engine class – call ``get_ocr_engine("tesseract")()`` to
        instantiate.

    Raises
    ------
    ValueError
        If ``name`` is not found after auto-loading all engine modules.
    """
    _ensure_engines_loaded()

    engine_cls = OCR_REGISTRY.get(name)
    if engine_cls is None:
        available = list(OCR_REGISTRY.keys())
        raise ValueError(
            f"OCR engine '{name}' not found in registry. "
            f"Available engines: {available}. "
            f"Check OCR_ENGINE in your .env file."
        )

    logger.info(f"[OCR Registry] Selected engine: '{name}' ({engine_cls.__name__})")
    return engine_cls


def list_engines() -> list[str]:
    """Return the names of all registered OCR engines."""
    _ensure_engines_loaded()
    return sorted(OCR_REGISTRY.keys())


# ─── Auto-loader ─────────────────────────────────────────────────────────────

_engines_loaded = False

# engines/tesseract_engine.py
# tesseract_engine.py
def _ensure_engines_loaded() -> None:
    """
    Import every module inside ``src.backend.ocr.engines`` exactly once.
    Each module is expected to register its engine(s) via the decorator.
    """
    global _engines_loaded
    if _engines_loaded:
        return
    
    import src.backend.ocr.engines as engines_pkg
    
    for finder, module_name, _ in pkgutil.iter_modules(engines_pkg.__path__):
        full_name = f"src.backend.ocr.engines.{module_name}"
        try:
            importlib.import_module(full_name)
            logger.debug(f"[OCR Registry] Auto-loaded: {full_name}")
        except Exception as exc:
            logger.warning(
                f"[OCR Registry] Failed to load engine module '{full_name}': {exc}"
            )
    
    _engines_loaded = True
    logger.info(
        f"[OCR Registry] Engines available after auto-load: {list(OCR_REGISTRY.keys())}"
    )