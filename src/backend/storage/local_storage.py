"""
Local Filesystem Storage Backend
=================================

Saves files to the local disk under a configurable base directory.
This is the default backend for development and single-node deployments.

Registration key: ``"local"``

Environment variables used
--------------------------
    STORAGE_BASE_DIR   Root directory for all stored files.
                        Defaults to the project root (empty string / CWD).

Path convention
---------------
The logical ``path`` passed to ``save()`` is always treated as relative to
``STORAGE_BASE_DIR``.  Leading slashes are stripped.  The full chain:

    save("templates/HSBC/cheque1.jpg")
    → <STORAGE_BASE_DIR>/templates/HSBC/cheque1.jpg

The returned value from ``save()`` is the resolved absolute path string,
which is what gets stored in MongoDB as ``image_path``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import aiofiles #type: ignore

from src.backend.storage.base import BaseStorage
from src.backend.storage.registry import register_storage

logger = logging.getLogger(__name__)


@register_storage("local")
class LocalStorage(BaseStorage):
    """
    Async-compatible local disk storage.
    
    Uses ``aiofiles`` for non-blocking file I/O so FastAPI's event loop
    stays unblocked during large image writes.
    
    Parameters
    ----------
    base_dir : str
        Root directory under which all files are stored.
        Defaults to the current working directory if empty.
    """
    
    name = "local"
    
    def __init__(self, base_dir: str = "") -> None:
        self.base_dir = Path(base_dir).resolve() if base_dir else Path.cwd()
        logger.info(f"[LocalStorage] base_dir={self.base_dir}")
    
    # ── Interface implementation ──────────────────────────────────────────────
    
    async def save(self, file_bytes: bytes, path: str) -> str:
        """
        Write ``file_bytes`` to ``<base_dir>/<path>`` asynchronously.
        
        Parent directories are created automatically.
        Returns the absolute path string.
        """
        dest = self._resolve(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        
        async with aiofiles.open(dest, "wb") as f:
            await f.write(file_bytes)
        
        logger.info(f"[LocalStorage] Saved: {dest} ({len(file_bytes):,} bytes)")
        return str(dest)
    
    async def load(self, path: str) -> bytes:
        """
        Read and return raw bytes from ``<base_dir>/<path>``.
        
        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        src = self._resolve(path)
        if not src.exists():
            raise FileNotFoundError(f"[LocalStorage] Not found: {src}")
        
        async with aiofiles.open(src, "rb") as f:
            data = await f.read()
        
        logger.debug(f"[LocalStorage] Loaded: {src} ({len(data):,} bytes)")
        return data
    
    async def delete(self, path: str) -> None:
        """
        Remove the file at ``<base_dir>/<path>``.  No-ops if missing.
        """
        target = self._resolve(path)
        if target.exists():
            target.unlink()
            logger.info(f"[LocalStorage] Deleted: {target}")
        else:
            logger.debug(f"[LocalStorage] Delete skipped (not found): {target}")
    
    # ── Helpers ───────────────────────────────────────────────────────────────
    
    def _resolve(self, path: str) -> Path:
        """Strip leading slashes and join with base_dir."""
        clean = path.lstrip("/\\")
        return self.base_dir / clean