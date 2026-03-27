"""
Storage Backend Registry
========================

Same decorator-based Registry Pattern used for OCR engines, applied to
storage backends.  This lets us select ``local`` vs ``s3`` vs ``azure``
purely via the ``STORAGE_BACKEND`` environment variable.

Usage (defining a backend)
--------------------------
    from backend.storage.registry import register_storage
    from backend.storage.base import BaseStorage

    @register_storage("mybackend")
    class MyBackend(BaseStorage):
        name = "mybackend"
        async def save(...): ...
        async def load(...): ...
        async def delete(...): ...

Usage (selecting + using)
-------------------------
    from backend.storage.registry import get_storage
    storage = get_storage("local")()
    saved_path = await storage.save(image_bytes, "templates/HSBC/img.jpg")
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import Dict, Type

from src.backend.storage.base import BaseStorage

logger = logging.getLogger(__name__)

STORAGE_REGISTRY: Dict[str, Type[BaseStorage]] = {}


def register_storage(name: str):
    """Decorator that registers a storage backend class."""
    
    def decorator(cls: Type[BaseStorage]) -> Type[BaseStorage]:
        if name in STORAGE_REGISTRY:
            logger.warning(
                f"[Storage Registry] '{name}' overwritten by {cls}"
            )
        cls.name = name
        STORAGE_REGISTRY[name] = cls
        logger.debug(
            f"[Storage Registry] Registered backend: '{name}' → {cls.__name__}"
        )
        return cls
    
    return decorator


def get_storage(name: str) -> Type[BaseStorage]:
    """
    Return the storage backend *class* for ``name``.
    
    Triggers auto-loading of all backend modules on first call.
    
    Raises
    ------
    ValueError
        If ``name`` is not found.
    """
    _ensure_backends_loaded()
    
    backend_cls = STORAGE_REGISTRY.get(name)
    if backend_cls is None:
        available = list(STORAGE_REGISTRY.keys())
        raise ValueError(
            f"Storage backend '{name}' not found. "
            f"Available: {available}. "
            f"Check STORAGE_BACKEND in your .env file."
        )
    
    logger.info(
        f"[Storage Registry] Selected backend: '{name}' ({backend_cls.__name__})"
    )
    return backend_cls


def list_backends() -> list[str]:
    """Return names of all registered storage backends."""
    _ensure_backends_loaded()
    return sorted(STORAGE_REGISTRY.keys())


# ─── Auto-loader ─────────────────────────────────────────────────────────────

_backends_loaded = False


def _ensure_backends_loaded() -> None:
    """Import all modules in ``src.backend.storage`` (except base and registry)."""
    global _backends_loaded
    if _backends_loaded:
        return
    
    import src.backend.storage as storage_pkg
    
    skip = {"base", "registry"}
    for finder, module_name, _ in pkgutil.iter_modules(storage_pkg.__path__):
        if module_name in skip:
            continue
        full_name = f"src.backend.storage.{module_name}"
        try:
            importlib.import_module(full_name)
            logger.debug(f"[Storage Registry] Auto-loaded: {full_name}")
        except Exception as exc:
            logger.warning(
                f"[Storage Registry] Failed to load '{full_name}': {exc}"
            )
    
    _backends_loaded = True
    logger.info(
        f"[Storage Registry] Backends available: {list(STORAGE_REGISTRY.keys())}"
    )