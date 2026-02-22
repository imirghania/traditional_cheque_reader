"""
Base Storage Interface
======================

Why storage abstraction improves scalability
--------------------------------------------
1. **Horizontal scaling** – local disk storage ties the app to a single
    machine.  Abstracting behind an interface lets the same codebase run
    on a single node (local), a container fleet (S3), or a serverless
    function (GCS / Azure Blob) without changing any service or route code.

2. **Deployment flexibility** – staging/prod can use S3 while developers
    use LocalStorage; a single environment variable controls the switch.

3. **Testability** – unit tests inject a MemoryStorage stub instead of
    hitting real cloud APIs, making tests fast and free.

4. **Future-proofing** – adding Azure Blob or GCS requires only a new file
    that implements this interface; zero changes to callers.

5. **Consistent interface** – all storage operations are async, keeping
    FastAPI's event loop unblocked regardless of backend latency.

Interface contract
------------------
Every concrete implementation must:
    - Make ``save()`` idempotent (overwriting the same path is acceptable).
    - Return the canonical, dereferenceable path/URL from ``save()``.
    - Raise ``FileNotFoundError`` from ``load()`` if the object is missing.
    - Silently succeed (or log) in ``delete()`` if the object is already gone.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseStorage(ABC):
    """Abstract file-storage backend."""
    
    #: Registry key – must be set on every concrete subclass.
    name: str = ""
    
    @abstractmethod
    async def save(self, file_bytes: bytes, path: str) -> str:
        """
        Persist ``file_bytes`` at the given logical ``path``.
        
        Parameters
        ----------
        file_bytes : bytes
            Raw binary content of the file to store.
        path : str
            Backend-relative path/key, e.g. ``"templates/HSBC/cheque1.jpg"``.
            Leading slashes are stripped internally by implementations.
        
        Returns
        -------
        str
            The canonical path or URL at which the file can later be
            retrieved – e.g. ``"/abs/path/to/file"`` or
            ``"s3://bucket/key"``.
        """
        ...
    
    @abstractmethod
    async def load(self, path: str) -> bytes:
        """
        Load and return the raw bytes stored at ``path``.

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist in this backend.
        """
        ...
    
    @abstractmethod
    async def delete(self, path: str) -> None:
        """
        Remove the object at ``path``.
        
        Implementations should silently no-op if the object is already
        absent, rather than raising an error.
        """
        ...
    
    def __repr__(self) -> str:  # pragma: no cover
        return f"<Storage name={self.name!r}>"