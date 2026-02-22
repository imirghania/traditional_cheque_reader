"""
Storage backends package.

Import ``get_storage`` from here to select a backend at runtime:

    from backend.storage import get_storage
    storage = get_storage("local")()
    await storage.save(data, "path/to/file.jpg")
"""

from src.backend.storage.registry import get_storage, list_backends, register_storage
from src.backend.storage.base import BaseStorage

__all__ = ["get_storage", "list_backends", "register_storage", "BaseStorage"]