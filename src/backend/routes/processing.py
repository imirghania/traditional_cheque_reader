"""
Cheque processing API route.

POST /process/   — Upload cheque image and run full OCR pipeline.
                Returns matched template, bank, similarity score, and extracted fields.
"""

import logging
import shutil
from pathlib import Path
from typing import Dict, Optional
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from src.backend.services.cheque_service import ChequeService
from src.backend.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/process", tags=["Processing"])
service = ChequeService()


class ProcessingResponse(BaseModel):
    matched_template_id: Optional[str] = None
    matched_template_filename: Optional[str] = None
    matched_bank_id: Optional[str] = None
    matched_bank_name: Optional[str] = None
    similarity_score: Optional[float] = None
    extracted_fields: Dict[str, str] = {}
    processing_time_ms: Optional[float] = None
    error: Optional[str] = None


@router.post("/", response_model=ProcessingResponse)
async def process_cheque(
    file: UploadFile = File(...),
    similarity_threshold: float = Query(
        default=0.5, ge=0.0, le=1.0,
        description="Minimum cosine similarity to accept a template match",
    ),
    bank_id: Optional[str] = Query(
        default=None,
        description="Restrict matching to a specific bank. Omit to match across all banks.",
    ),
):
    """
    Full cheque OCR pipeline:
        1. Upload cheque image
        2. Generate Siamese embedding
        3. Find best matching template (optionally within a single bank)
        4. Convert relative annotations to pixel coordinates
        5. Crop each region and run OCR
        6. Return structured field extraction and bank metadata

    Example (global match):
        curl -X POST http://localhost:8000/process/ \\
            -F "file=@my_cheque.jpg"

    Example (bank-scoped match):
        curl -X POST "http://localhost:8000/process/?bank_id=BANK_ID&similarity_threshold=0.6" \\
            -F "file=@my_cheque.jpg"
    """
    upload_dir = Path(settings.UPLOADS_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    upload_path = upload_dir / (file.filename if file.filename else "unknown.jpg")

    try:
        with open(upload_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}")

    try:
        result = await service.process_cheque(
            image_path=str(upload_path),
            similarity_threshold=similarity_threshold,
            bank_id=bank_id,
        )
        return ProcessingResponse(**result)
    except Exception as exc:
        logger.error(f"Processing pipeline failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}")
    finally:
        upload_path.unlink(missing_ok=True)