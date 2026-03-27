"""
ChequeService  —  v3
====================

Orchestrates the complete cheque ingestion and OCR pipeline with three
new subsystems wired in:

    ┌─────────────────────────────────────────────────────────────────────┐
    │ 1. DocumentPreprocessor  → extract / deskew / orient uploaded image │
    │ 2. StorageBackend        → persist processed image (local / S3 / …) │
    │ 3. OCR Registry          → select engine by name (tesseract / easy) │
    └─────────────────────────────────────────────────────────────────────┘

Template-upload flow
--------------------
    raw bytes → [Preprocessor] → processed PIL image
            → [Storage.save()] → canonical path stored in MongoDB
            → [EmbeddingService] → embedding stored in MongoDB

Inference flow
--------------
    raw bytes → [Preprocessor] → processed PIL image (temp path)
                → [EmbeddingService] → query embedding
                → cosine-similarity match across templates
                → for each annotation:
                    crop relative region from processed image
                    [OCREngine.extract_text()] → field text
                → return structured result dict
"""

from __future__ import annotations

import asyncio
import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
from beanie import PydanticObjectId
from PIL import Image

from src.backend.core.config import upload_settings, storage_settings, ocr_settings
from src.backend.ml.embedding_service import EmbeddingService
from src.backend.models.cheque_template import Annotation, Bank, ChequeTemplate
from src.backend.ocr.image_utils import (crop_annotation_region,
                                        preprocess_for_ocr)
from src.backend.ocr.registry import get_ocr_engine
from src.backend.services.document_preprocessor import (DocumentPreprocessor,
                                                        PreprocessResult)
from src.backend.storage import get_storage
from src.backend.storage.base import BaseStorage

logger = logging.getLogger(__name__)


# ─── Singletons ───────────────────────────────────────────────────────────────

def _build_preprocessor() -> DocumentPreprocessor:
    return DocumentPreprocessor(
        min_doc_area_ratio=ocr_settings.PREPROCESS_MIN_AREA_RATIO,
        max_skew_deg=ocr_settings.PREPROCESS_MAX_SKEW_DEG,
        enable_osd=ocr_settings.PREPROCESS_ENABLE_OSD,
    )


def _build_storage() -> BaseStorage:
    backend_cls = get_storage(storage_settings.STORAGE_BACKEND)
    if storage_settings.settings is not None:
        return backend_cls(**storage_settings.settings)
    return backend_cls()


class ChequeService:
    """Service layer for cheque template management and OCR field extraction."""
    # Tune via env var; default to CPU count — OCR is CPU-bound and
    # releases the GIL, so matching physical cores is a reasonable ceiling.
    _OCR_THREAD_WORKERS = ocr_settings.THREAD_WORKERS or 4
    _threadpool = ThreadPoolExecutor(
        max_workers=_OCR_THREAD_WORKERS,
        thread_name_prefix="ocr-worker",
    )

    def __init__(self) -> None:
        self.embedding_service = EmbeddingService.get_instance()
        self._preprocessor: Optional[DocumentPreprocessor] = None
        self._storage: Optional[BaseStorage] = None
        self._ocr = None  # lazy
        # Long-lived executor — created once, reused across all requests.
        self._executor = self.__class__._threadpool
        logger.info(
            f"[ChequeService] OCR thread pool ready "
            f"(workers={self._OCR_THREAD_WORKERS})"
        )

    # ── Lazy properties ───────────────────────────────────────────────────────

    @property
    def preprocessor(self) -> DocumentPreprocessor:
        if self._preprocessor is None:
            self._preprocessor = _build_preprocessor()
            logger.info(
                f"[ChequeService] Preprocessor ready "
                f"(enabled={ocr_settings.PREPROCESS_ENABLED})"
            )
        return self._preprocessor

    @property
    def storage(self) -> BaseStorage:
        if self._storage is None:
            self._storage = _build_storage()
            logger.info(
                f"[ChequeService] Storage backend: {self._storage.name!r}"
            )
        return self._storage

    @property
    def ocr_engine(self):
        """Instantiate OCR engine on first use."""
        if self._ocr is None:
            engine_cls = get_ocr_engine(ocr_settings.OCR_ENGINE)
            self._ocr = engine_cls()
            logger.info(
                f"[ChequeService] OCR engine: {self._ocr.name!r}"
            )
        return self._ocr

    # ──────────────────────────────────────────────────────────────────────────
    # Preprocessing helper
    # ──────────────────────────────────────────────────────────────────────────

    def _preprocess(self, image: Image.Image) -> tuple[Image.Image, PreprocessResult]:
        """
        Conditionally run the DocumentPreprocessor pipeline.

        If PREPROCESS_ENABLED=False, returns the original image unmodified
        (useful for perfectly clean scans or unit tests).
        """
        if not ocr_settings.PREPROCESS_ENABLED:
            logger.debug("[ChequeService] Preprocessing disabled; skipping")
            result = PreprocessResult(
                image=image,
                original_size=image.size,
                processed_size=image.size,
                steps=["[SKIP] Preprocessing disabled via PREPROCESS_ENABLED=False"],
            )
            return image, result

        result = self.preprocessor.process(image)
        return result.image, result

    # ──────────────────────────────────────────────────────────────────────────
    # Template management
    # ──────────────────────────────────────────────────────────────────────────

    async def ingest_template_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        bank: Bank,
    ) -> ChequeTemplate:
        """
        Full template ingestion pipeline:

            raw_bytes
                → PIL image
                → [DocumentPreprocessor] → clean image
                → [Storage.save()] → canonical path
                → [EmbeddingService] → embedding vector
                → ChequeTemplate (MongoDB insert)

        Parameters
        ----------
        file_bytes : bytes   Raw bytes from the multipart upload.
        filename   : str     Original filename (used as storage key basename).
        bank       : Bank    Parent Bank document.

        Returns
        -------
        ChequeTemplate  The newly created, fully embedded template document.
        """
        logger.info(
            f"[ChequeService] Ingesting template '{filename}' "
            f"for bank '{bank.name}'"
        )

        # 1. Decode
        raw_image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        logger.debug(f"[ChequeService] Raw size: {raw_image.size}")

        # 2. Preprocess
        processed_image, prep_result = self._preprocess(raw_image)
        logger.info(
            f"[ChequeService] Preprocessing steps: {prep_result.steps}"
        )

        # 3. Encode processed image back to bytes for storage
        buf = io.BytesIO()
        processed_image.save(buf, format="JPEG", quality=95)
        processed_bytes = buf.getvalue()

        # 4. Persist via storage backend
        storage_path = f"{upload_settings.TEMPLATES_DIR}/{bank.name}/{filename}"
        saved_path = await self.storage.save(processed_bytes, storage_path)
        logger.info(f"[ChequeService] Saved to storage: {saved_path}")

        # 5. Generate embedding from the PROCESSED image
        embedding = self.embedding_service.generate_embedding_from_pil(
            processed_image
        )

        # 6. Persist to MongoDB
        template = ChequeTemplate(
            image_filename=filename,
            image_path=saved_path,
            bank_id=bank,
            bank_name=bank.name,
            annotations=[],
            embedding_vector=embedding,
        )
        await template.insert()
        logger.info(f"[ChequeService] Template stored: id={template.id}")
        return template

    async def save_template(
        self,
        image_filename: str,
        image_path: str,
        bank: Bank,
    ) -> ChequeTemplate:
        """
        Legacy path: called when the file has already been saved to disk
        (e.g. re-indexing existing images).  Reads bytes → runs pipeline.
        """
        file_bytes = Path(image_path).read_bytes()
        return await self.ingest_template_bytes(file_bytes, image_filename, bank)

    async def update_annotations(
        self,
        template_id: str,
        annotations: list[Annotation],
    ) -> Optional[ChequeTemplate]:
        """Replace all annotations on a template (relative coordinates)."""
        template = await ChequeTemplate.get(PydanticObjectId(template_id))
        if not template:
            logger.warning(f"Template not found: {template_id}")
            return None
        template.annotations = annotations
        await template.save()
        logger.info(
            f"Saved {len(annotations)} annotations for template {template_id}"
        )
        return template

    async def list_templates(
        self, bank_id: Optional[str] = None
    ) -> list[ChequeTemplate]:
        if bank_id:
            bank_name = await self._resolve_bank_name(bank_id)
            return await ChequeTemplate.find(
                ChequeTemplate.bank_name == bank_name
            ).to_list()
        return await ChequeTemplate.find_all().to_list()

    async def get_template(self, template_id: str) -> Optional[ChequeTemplate]:
        return await ChequeTemplate.get(PydanticObjectId(template_id))

    async def delete_template(self, template_id: str) -> bool:
        template = await ChequeTemplate.get(PydanticObjectId(template_id))
        if not template:
            return False
        # Optionally delete from storage backend
        try:
            await self.storage.delete(template.image_path)
        except Exception as exc:
            logger.warning(
                f"Could not delete image from storage: {exc}"
            )
        await template.delete()
        logger.info(f"Template deleted: {template_id}")
        return True

    async def list_templates_for_bank(self, bank_id: str) -> list[ChequeTemplate]:
        bank = await Bank.get(PydanticObjectId(bank_id))
        if not bank:
            return []
        return await ChequeTemplate.find(
            ChequeTemplate.bank_name == bank.name
        ).to_list()

    # ──────────────────────────────────────────────────────────────────────────
    # Core inference pipeline
    # ──────────────────────────────────────────────────────────────────────────

    async def process_cheque(
        self,
        image_path: str,
        similarity_threshold: float = 0.5,
        bank_id: Optional[str] = None,
    ) -> dict:
        t0 = time.perf_counter()
        logger.info(f"[ChequeService] Inference start: {image_path}")

        # ── 1. Load raw image ─────────────────────────────────────────────────
        raw_image = Image.open(image_path).convert("RGB")

        # ── 2. Preprocess ─────────────────────────────────────────────────────
        processed_image, prep_result = self._preprocess(raw_image)
        img_w, img_h = processed_image.size
        logger.info(
            f"[ChequeService] Preprocessed: "
            f"{raw_image.size} → {processed_image.size} | "
            f"steps={prep_result.steps}"
        )
        
        # ── 3. Generate embedding ────────────────────────────────────────
        query_embedding = self.embedding_service.generate_embedding_from_pil(
            processed_image
        )
        
        # ── 4. Load candidate templates ───────────────────────────────────────
        templates = await self.list_templates(bank_id=bank_id)
        if not templates:
            return {
                "error": (
                    "No templates found. Upload and annotate cheque templates first."
                ),
                "extracted_fields": {},
                "preprocessing_steps": prep_result.steps,
            }

        template_dicts = [
            {
                "id": str(t.id),
                "image_filename": t.image_filename,
                "image_path": t.image_path,
                "bank_name": t.bank_name,
                "bank_id": str(t.bank_id.ref.id) if t.bank_id else "",
                "annotations": t.annotations,
                "embedding_vector": t.embedding_vector,
            }
            for t in templates
            if t.embedding_vector
        ]

        if not template_dicts:
            return {
                "error": "No templates have embeddings. Re-upload templates.",
                "extracted_fields": {},
                "preprocessing_steps": prep_result.steps,
            }

        
        # ── 5. Cosine similarity match ────────────────────────────────────────
        best_match = self.embedding_service.find_best_match(
            query_embedding, template_dicts, threshold=similarity_threshold
        ) #ignore
        if best_match is None:
            return {
                "error": (
                    f"No template matched above threshold {similarity_threshold:.2f}. "
                    "Lower threshold or add more templates."
                ),
                "extracted_fields": {},
                "preprocessing_steps": prep_result.steps,
            }

        score = best_match.get("similarity_score", 0.0)
        logger.info(
            f"[ChequeService] Match: '{best_match['image_filename']}' "
            f"bank='{best_match['bank_name']}' score={score:.4f}"
        )

        # ── 6. Crop + OCR each annotation — parallel ──────────────────────────
        annotations: list[Annotation] = best_match["annotations"]

        def _process_annotation(ann: Annotation) -> tuple[str, str]:
            try:
                cropped_pil     = crop_annotation_region(processed_image, ann)
                preprocessed_pil = preprocess_for_ocr(cropped_pil)
                ocr_array       = np.array(preprocessed_pil)
                text            = self.ocr_engine.extract_text(ocr_array)

                px = ann.to_pixels(img_w, img_h)
                logger.debug(
                    f"  OCR '{ann.field_name}': "
                    f"rel=({ann.x_min:.3f},{ann.y_min:.3f},"
                    f"{ann.x_max:.3f},{ann.y_max:.3f}) "
                    f"→ px={px} → {text!r}"
                )
                return ann.field_name, text
            except Exception as exc:
                logger.error(f"OCR failed for '{ann.field_name}': {exc}", exc_info=True)
                return ann.field_name, ""

        loop = asyncio.get_running_loop()
        tasks = [
            loop.run_in_executor(self._executor, _process_annotation, ann)
            for ann in annotations
        ]
        results: list[tuple[str, str]] = await asyncio.gather(*tasks)
        extracted_fields: dict[str, str] = dict(results)

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return {
            "matched_template_id":       best_match["id"],
            "matched_template_filename": best_match["image_filename"],
            "matched_bank_id":           best_match["bank_id"],
            "matched_bank_name":         best_match["bank_name"],
            "similarity_score":          round(score, 4),
            "extracted_fields":          extracted_fields,
            "preprocessing_steps":       prep_result.steps,
            "preprocessing_skew_deg":    prep_result.skew_angle_deg,
            "preprocessing_orientation": prep_result.orientation_delta,
            "processing_time_ms":        round(elapsed_ms, 2),
        }
    
    @classmethod
    def shutdown(cls) -> None:
        """Call this on application shutdown to drain in-flight OCR tasks."""
        logger.info("[ChequeService] Shutting down OCR thread pool...")
        cls._threadpool.shutdown(wait=True)
        logger.info("[ChequeService] OCR thread pool shut down.")

    # ─── Internal helpers ─────────────────────────────────────────────────────
    @staticmethod
    async def _resolve_bank_name(bank_id: str) -> str:
        bank = await Bank.get(PydanticObjectId(bank_id))
        return bank.name if bank else ""
