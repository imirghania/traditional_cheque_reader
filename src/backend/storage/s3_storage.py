"""
AWS S3 Storage Backend
=======================

Production storage backend for multi-instance deployments.

Registration key: ``"s3"``

Environment variables required
------------------------------
    S3_BUCKET          Target S3 bucket name (required)
    S3_REGION          AWS region, e.g. ``"eu-west-1"`` (default: ``"us-east-1"``)
    AWS_ACCESS_KEY_ID  AWS credentials (optional if using IAM role / env)
    AWS_SECRET_ACCESS_KEY
    S3_PREFIX          Optional key prefix, e.g. ``"cheque-ocr/"``
    S3_ENDPOINT_URL    Override endpoint for MinIO / LocalStack testing

Why S3?
-------
    - Decouples storage from compute – all app instances share one bucket
    - Native versioning, lifecycle policies, and cross-region replication
    - Pre-signed URLs allow direct client downloads without proxying
    - Works with MinIO for local testing (set S3_ENDPOINT_URL)

Testing with MinIO (local S3 equivalent)
-----------------------------------------
    docker run -d -p 9000:9000 -p 9001:9001 \\
        -e MINIO_ROOT_USER=admin \\
        -e MINIO_ROOT_PASSWORD=password \\
        minio/minio server /data --console-address ":9001"

    # .env
    STORAGE_BACKEND=s3
    S3_BUCKET=cheque-ocr
    S3_ENDPOINT_URL=http://localhost:9000
    AWS_ACCESS_KEY_ID=admin
    AWS_SECRET_ACCESS_KEY=password
"""

from __future__ import annotations

import logging
import os
from typing import Optional
import boto3

from src.backend.storage.base import BaseStorage
from src.backend.storage.registry import register_storage

logger = logging.getLogger(__name__)


@register_storage("s3")
class S3Storage(BaseStorage):
    """
    Async-compatible AWS S3 storage using aioboto3.

    Falls back to synchronous boto3 calls wrapped in ``asyncio.to_thread``
    when aioboto3 is not installed (boto3 is always available with the AWS SDK).

    Parameters
    ----------
    bucket : str
        S3 bucket name. Overrides ``S3_BUCKET`` env var.
    region : str
        AWS region. Overrides ``S3_REGION`` env var.
    prefix : str
        Key prefix prepended to all paths (default ``""``).
    endpoint_url : str or None
        Custom endpoint – use for MinIO / LocalStack.
    """

    name = "s3"

    def __init__(
        self,
        bucket: str = "",
        region: str = "",
        prefix: str = "",
        endpoint_url: Optional[str] = None,
    ) -> None:
        self.bucket = bucket or os.environ.get("S3_BUCKET", "")
        self.region = region or os.environ.get("S3_REGION", "us-east-1")
        self.prefix = prefix or os.environ.get("S3_PREFIX", "")
        self.endpoint_url = endpoint_url or os.environ.get("S3_ENDPOINT_URL")

        if not self.bucket:
            raise RuntimeError(
                "S3 bucket name is required. Set S3_BUCKET in your environment."
            )

        self._boto3_kwargs: dict = dict(region_name=self.region)
        if self.endpoint_url:
            self._boto3_kwargs["endpoint_url"] = self.endpoint_url

        # Validate boto3 is importable
        try:
            import boto3  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "boto3 is required for S3 storage. Run: pip install boto3"
            ) from exc

        logger.info(
            f"[S3Storage] bucket={self.bucket!r}, region={self.region!r}, "
            f"prefix={self.prefix!r}, endpoint={self.endpoint_url or 'AWS default'}"
        )

    # ── Interface implementation ──────────────────────────────────────────────

    async def save(self, file_bytes: bytes, path: str) -> str:
        """Upload bytes to S3. Returns the s3:// URI."""
        import asyncio
        key = self._key(path)
        await asyncio.to_thread(self._sync_upload, file_bytes, key)
        uri = f"s3://{self.bucket}/{key}"
        logger.info(f"[S3Storage] Uploaded: {uri} ({len(file_bytes):,} bytes)")
        return uri

    async def load(self, path: str) -> bytes:
        """Download bytes from S3."""
        import asyncio
        key = self._key(path)
        try:
            data = await asyncio.to_thread(self._sync_download, key)
            logger.debug(f"[S3Storage] Downloaded: {key} ({len(data):,} bytes)")
            return data
        except Exception as exc:
            raise FileNotFoundError(
                f"[S3Storage] Object not found: s3://{self.bucket}/{key}"
            ) from exc

    async def delete(self, path: str) -> None:
        """Delete an object from S3. No-ops if not found."""
        import asyncio
        key = self._key(path)
        try:
            await asyncio.to_thread(self._sync_delete, key)
            logger.info(f"[S3Storage] Deleted: s3://{self.bucket}/{key}")
        except Exception as exc:
            logger.warning(f"[S3Storage] Delete failed (ignored): {exc}")

    # ── Synchronous helpers (run in thread pool) ──────────────────────────────

    def _sync_upload(self, data: bytes, key: str) -> None:
        import boto3
        client = boto3.client("s3", **self._boto3_kwargs)
        client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def _sync_download(self, key: str) -> bytes:
        import boto3
        client = boto3.client("s3", **self._boto3_kwargs)
        response = client.get_object(Bucket=self.bucket, Key=key)
        return response["Body"].read()

    def _sync_delete(self, key: str) -> None:
        import boto3
        client = boto3.client("s3", **self._boto3_kwargs)
        client.delete_object(Bucket=self.bucket, Key=key)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def _key(self, path: str) -> str:
        """Compose full S3 key from optional prefix + logical path."""
        clean = path.lstrip("/\\")
        return f"{self.prefix}{clean}" if self.prefix else clean

    def presigned_url(self, path: str, expires_in: int = 3600) -> str:
        """
        Generate a pre-signed GET URL for direct client access.

        Parameters
        ----------
        path : str
            Logical path (same as used in save/load).
        expires_in : int
            URL expiry in seconds (default 1 hour).

        Returns
        -------
        str
            HTTPS URL valid for ``expires_in`` seconds.
        """
        import boto3
        client = boto3.client("s3", **self._boto3_kwargs)
        key = self._key(path)
        url = client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_in,
        )
        return url