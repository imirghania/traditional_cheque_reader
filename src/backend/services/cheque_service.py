"""
ChequeService: Orchestrates template management and the full OCR pipeline.

Changes from v1:
    - Templates now belong to a Bank
    - Annotation coordinates are relative [0,1]; converted to pixels before OCR
    - process_cheque() now returns bank name + bank_id in result
    - save_template() accepts bank_id and bank_name
    - list_templates() supports optional bank filtering
"""

import logging
import time
from typing import Optional

from beanie import PydanticObjectId
from PIL import Image

from src.backend.config import settings
from src.backend.ml.embedding_service import EmbeddingService
from src.backend.models.cheque_template import Annotation, Bank, ChequeTemplate
from src.backend.ocr.image_utils import (crop_annotation_region,
                                        preprocess_for_ocr)
from src.backend.ocr.ocr_engine import BaseOCREngine, get_ocr_engine

logger = logging.getLogger(__name__)


class ChequeService:
    """Service layer for cheque template management and OCR field extraction."""

    def __init__(self) -> None:
        self.embedding_service = EmbeddingService.get_instance()
        self._ocr_engine: Optional[BaseOCREngine] = None

    @property
    def ocr_engine(self) -> BaseOCREngine:
        """Lazy-load OCR engine (heavy initialization on first use)."""
        if self._ocr_engine is None:
            self._ocr_engine = get_ocr_engine(settings.OCR_ENGINE)
        return self._ocr_engine

    # ─── Template Management ──────────────────────────────────────────────────

    async def save_template(
        self,
        image_filename: str,
        image_path: str,
        bank: Bank,
    ) -> ChequeTemplate:
        """
        Persist a new cheque template linked to the given bank.
        Generates and stores a Siamese embedding.

        Args:
            image_filename: Basename of the image file
            image_path: Full path to the image on disk
            bank: Bank document this template belongs to
        """
        logger.info(f"Saving template '{image_filename}' for bank '{bank.name}'")

        embedding = self.embedding_service.generate_embedding(image_path)

        template = ChequeTemplate(
            image_filename=image_filename,
            image_path=image_path,
            bank_id=bank,          # Beanie Link[Bank]
            bank_name=bank.name,   # Denormalized for fast reads
            annotations=[],
            embedding_vector=embedding,
        )
        await template.insert()
        logger.info(f"Template saved: id={template.id}, bank='{bank.name}'")
        return template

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
        self,
        bank_id: Optional[str] = None,
    ) -> list[ChequeTemplate]:
        """
        Return all templates, optionally filtered by bank.

        Args:
            bank_id: If provided, return only templates for this bank.
                    If None, return ALL templates (cross-bank matching).
        """
        if bank_id:
            return await ChequeTemplate.find(
                ChequeTemplate.bank_name == await self._resolve_bank_name(bank_id)
            ).to_list()
        return await ChequeTemplate.find_all().to_list()

    async def get_template(self, template_id: str) -> Optional[ChequeTemplate]:
        """Fetch a single template by ObjectId string."""
        return await ChequeTemplate.get(PydanticObjectId(template_id))

    async def delete_template(self, template_id: str) -> bool:
        """Delete a template record (does NOT delete the image file)."""
        template = await ChequeTemplate.get(PydanticObjectId(template_id))
        if not template:
            return False
        await template.delete()
        logger.info(f"Template deleted: {template_id}")
        return True

    async def list_templates_for_bank(self, bank_id: str) -> list[ChequeTemplate]:
        """Return all templates belonging to a specific bank."""
        bank = await Bank.get(PydanticObjectId(bank_id))
        if not bank:
            return []
        return await ChequeTemplate.find(
            ChequeTemplate.bank_name == bank.name
        ).to_list()

    # ─── Core Processing Pipeline ─────────────────────────────────────────────

    async def process_cheque(
        self,
        image_path: str,
        similarity_threshold: float = 0.5,
        bank_id: Optional[str] = None,
    ) -> dict:
        """
        Full end-to-end cheque processing pipeline.

        Steps:
            1. Generate Siamese embedding for uploaded cheque
            2. Load candidate templates (all banks, or filtered)
            3. Cosine similarity match → best template
            4. Retrieve matched template + bank info
            5. For each annotation:
                a. Convert relative coords → pixel coords
                b. Crop region from input image
                c. Preprocess crop
                d. Run OCR
            6. Return structured result

        Args:
            image_path: Path to the uploaded cheque image
            similarity_threshold: Minimum cosine similarity [0,1]
            bank_id: Optional — restrict matching to a single bank

        Returns:
            {
                "matched_template_id": str,
                "matched_template_filename": str,
                "matched_bank_id": str,
                "matched_bank_name": str,
                "similarity_score": float,
                "extracted_fields": {"payee_name": "...", "amount": "...", ...},
                "processing_time_ms": float
            }
        """
        start = time.time()

        logger.info(f"Processing cheque: {image_path}")

        # ── Step 1: Generate query embedding ─────────────────────────────────
        query_embedding = self.embedding_service.generate_embedding(image_path)

        # ── Step 2: Load candidate templates ─────────────────────────────────
        templates = await self.list_templates(bank_id=bank_id)
        if not templates:
            return {
                "error": (
                    "No annotated templates found in database. "
                    "Please upload and annotate cheque templates first."
                ),
                "extracted_fields": {},
            }

        # Build lightweight dicts for matching (avoid serializing full docs)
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
            if t.embedding_vector  # Skip templates without embeddings
        ]

        if not template_dicts:
            return {
                "error": "No templates have embeddings yet. Re-upload templates.",
                "extracted_fields": {},
            }

        # ── Step 3: Find best match ───────────────────────────────────────────
        best_match = self.embedding_service.find_best_match(
            query_embedding, template_dicts, threshold=similarity_threshold
        )
        if best_match is None:
            return {
                "error": (
                    f"No template matched above similarity threshold "
                    f"{similarity_threshold:.2f}. "
                    "Try lowering the threshold or adding more templates."
                ),
                "extracted_fields": {},
            }

        score = best_match.get("similarity_score", 0.0)
        logger.info(
            f"Matched: '{best_match['image_filename']}' "
            f"(bank='{best_match['bank_name']}', score={score:.4f})"
        )

        # ── Step 4: Load input image ──────────────────────────────────────────
        input_image = Image.open(image_path).convert("RGB")
        img_width, img_height = input_image.size
        logger.debug(f"Input image size: {img_width}×{img_height}")

        # ── Step 5: Crop regions + OCR ────────────────────────────────────────
        annotations: list[Annotation] = best_match["annotations"]
        extracted_fields: dict[str, str] = {}

        for ann in annotations:
            try:
                # crop_annotation_region handles relative→pixel conversion internally
                cropped = crop_annotation_region(input_image, ann)
                preprocessed = preprocess_for_ocr(cropped)
                text = self.ocr_engine.extract_text(preprocessed)
                extracted_fields[ann.field_name] = text

                # Log the pixel conversion for traceability
                x0, y0, x1, y1 = ann.to_pixels(img_width, img_height)
                logger.debug(
                    f"  OCR '{ann.field_name}': "
                    f"rel=({ann.x_min:.3f},{ann.y_min:.3f},"
                    f"{ann.x_max:.3f},{ann.y_max:.3f}) "
                    f"→ px=({x0},{y0},{x1},{y1}) "
                    f"→ '{text}'"
                )
            except Exception as exc:
                logger.error(
                    f"OCR failed for field '{ann.field_name}': {exc}", exc_info=True
                )
                extracted_fields[ann.field_name] = ""

        elapsed_ms = (time.time() - start) * 1000

        return {
            "matched_template_id": best_match["id"],
            "matched_template_filename": best_match["image_filename"],
            "matched_bank_id": best_match["bank_id"],
            "matched_bank_name": best_match["bank_name"],
            "similarity_score": round(score, 4),
            "extracted_fields": extracted_fields,
            "processing_time_ms": round(elapsed_ms, 2),
        }

    # ─── Internal Helpers ─────────────────────────────────────────────────────

    @staticmethod
    async def _resolve_bank_name(bank_id: str) -> str:
        """Fetch bank name from DB given an ID string."""
        bank = await Bank.get(PydanticObjectId(bank_id))
        return bank.name if bank else ""