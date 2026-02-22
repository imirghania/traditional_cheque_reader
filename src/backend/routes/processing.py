"""
Cheque Processing API Route  —  v3
====================================

POST /process/

Full pipeline:
    raw bytes → DocumentPreprocessor → EmbeddingService
            → template match → annotation crop → OCREngine
            → structured result (includes preprocessing audit log)
"""

import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional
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
    # Preprocessing audit
    preprocessing_steps: List[str] = []
    preprocessing_skew_deg: float = 0.0
    preprocessing_orientation: int = 0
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
        description="Restrict matching to a specific bank. Omit to match across all.",
    ),
):
    """
    Full cheque OCR pipeline (v3 with preprocessing):

    1. Receive raw cheque image bytes
    2. DocumentPreprocessor:
        a. extract_document() – perspective warp to isolate cheque
        b. deskew()           – correct in-plane rotation
        c. correct_orientation() – fix 90°/180°/270° rotations
    3. Generate Siamese embedding from the preprocessed image
    4. Cosine-similarity match across stored templates
    5. For each matched annotation:
        convert relative coords → pixels on the PROCESSED image
        crop → preprocess for OCR → extract text
    6. Return structured result including preprocessing audit log

    The ``preprocessing_steps`` field in the response documents exactly
    what each preprocessing stage did, making it easy to debug orientation
    or deskew issues.

    Example (global match):
        curl -X POST http://localhost:8000/process/ \\
            -F "file=@my_cheque.jpg"

    Example (bank-scoped, strict threshold):
        curl -X POST "http://localhost:8000/process/?bank_id=BANK_ID&similarity_threshold=0.75" \\
            -F "file=@my_cheque.jpg"

    Example Response:
        {
        "matched_template_id": "66a1b2c3d4e5f678abcdef01",
        "matched_template_filename": "cheque_001.jpg",
        "matched_bank_id": "66a1000000000000abcdef01",
        "matched_bank_name": "HSBC",
        "similarity_score": 0.9231,
        "extracted_fields": {
            "payee_name":     "John Smith",
            "amount":         "£1,250.00",
            "date":           "01/07/2024",
            "account_number": "12345678",
            "sort_code":      "40-00-01"
        },
        "preprocessing_steps": [
            "[1] Document extraction: contour+perspective",
            "[2] Deskew: corrected +1.82°",
            "[3] Orientation: rotated 0°"
        ],
        "preprocessing_skew_deg": 1.82,
        "preprocessing_orientation": 0,
        "processing_time_ms": 487.3
        }
    """
    upload_dir = Path(settings.UPLOADS_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    upload_path = upload_dir / file.filename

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