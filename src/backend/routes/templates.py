"""
Template management API routes.

POST /templates/upload              — Upload cheque image (auto-preprocessed)
POST /templates/{id}/annotate       — Save RELATIVE bounding box annotations
GET  /templates/                    — List all templates (optional bank filter)
GET  /templates/{id}                — Get single template
DELETE /templates/{id}              — Delete template record

Upload pipeline (v3):
    raw bytes → DocumentPreprocessor (extract / deskew / orient)
                → StorageBackend.save() (local disk / S3 / …)
                → EmbeddingService (Siamese embedding)
                → MongoDB (ChequeTemplate document)

Annotation coordinates must be relative floats in [0.0, 1.0].
"""

import logging
from typing import List, Optional
from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field

from src.backend.models.cheque_template import Annotation, ChequeTemplate
from src.backend.services.cheque_service import ChequeService
from src.backend.services.bank_service import BankService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/templates", tags=["Templates"])
cheque_svc = ChequeService()
bank_svc = BankService()


# ─── Schemas ──────────────────────────────────────────────────────────────────

class AnnotationRequest(BaseModel):
    annotations: List[Annotation] = Field(
        ...,
        description=(
            "Bounding box annotations with RELATIVE coordinates in [0.0, 1.0]. "
            "x values are fractions of image width; y values of image height."
        ),
    )

    class Config:
        json_schema_extra = {
            "example": {
                "annotations": [
                    {"field_name": "payee_name",
                    "x_min": 0.12, "y_min": 0.51, "x_max": 0.55, "y_max": 0.66},
                    {"field_name": "amount",
                    "x_min": 0.65, "y_min": 0.68, "x_max": 0.92, "y_max": 0.82},
                ]
            }
        }


class TemplateResponse(BaseModel):
    id: str
    image_filename: str
    image_path: str
    bank_id: Optional[str] = None
    bank_name: str = ""
    annotations: List[Annotation]
    has_embedding: bool
    annotation_count: int
    created_at: str


def _to_response(t: ChequeTemplate) -> TemplateResponse:
    bank_id_str = ""
    if t.bank_id is not None:
        try:
            bank_id_str = str(t.bank_id.ref.id)
        except Exception:
            bank_id_str = ""
    return TemplateResponse(
        id=str(t.id),
        image_filename=t.image_filename,
        image_path=t.image_path,
        bank_id=bank_id_str or None,
        bank_name=t.bank_name,
        annotations=t.annotations,
        has_embedding=bool(t.embedding_vector),
        annotation_count=len(t.annotations),
        created_at=t.created_at.isoformat(),
    )


# ─── Endpoints ────────────────────────────────────────────────────────────────

@router.post("/upload", response_model=TemplateResponse, status_code=201)
async def upload_template(
    file: UploadFile = File(...),
    bank_id: str = Query(..., description="Bank ID this template belongs to"),
):
    """
    Upload a cheque template image.

    The server automatically:
        1. Detects and crops the cheque document (perspective warp)
        2. De-skews the crop
        3. Corrects 90°/180°/270° orientation
        4. Saves the processed image via the configured storage backend
        5. Generates a Siamese embedding from the processed image
        6. Stores the ChequeTemplate in MongoDB

    Annotations must be drawn on the PROCESSED image (returned `image_path`).

    Example:
        curl -X POST "http://localhost:8000/templates/upload?bank_id=BANK_ID" \\
            -F "file=@/path/to/cheque.jpg"
    """
    allowed = {"image/jpeg", "image/png", "image/tiff", "image/bmp"}
    if file.content_type not in allowed:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {allowed}",
        )

    bank = await bank_svc.get_bank(bank_id)
    if not bank:
        raise HTTPException(status_code=404, detail=f"Bank '{bank_id}' not found")

    try:
        file_bytes = await file.read()
        template = await cheque_svc.ingest_template_bytes(
            file_bytes=file_bytes,
            filename=file.filename,
            bank=bank,
        )
        return _to_response(template)
    except Exception as exc:
        logger.error(f"Template ingest failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingest failed: {exc}")


@router.post(
    "/{template_id}/annotate",
    response_model=TemplateResponse,
    summary="Save relative bounding box annotations",
)
async def save_annotations(template_id: str, body: AnnotationRequest):
    """
    Save bounding box annotations (relative coords [0,1]) for a template.

    Coordinates must match the PROCESSED image dimensions stored in
    ``image_path`` (i.e. the output of the preprocessing pipeline).

    curl Example:
        curl -X POST http://localhost:8000/templates/TEMPLATE_ID/annotate \\
            -H "Content-Type: application/json" \\
            -d '{
            "annotations": [
                {"field_name": "payee_name",
                "x_min": 0.12, "y_min": 0.51, "x_max": 0.55, "y_max": 0.66},
                {"field_name": "amount",
                "x_min": 0.65, "y_min": 0.68, "x_max": 0.92, "y_max": 0.82}
            ]
            }'
    """
    template = await cheque_svc.update_annotations(template_id, body.annotations)
    if not template:
        raise HTTPException(
            status_code=404, detail=f"Template '{template_id}' not found"
        )
    return _to_response(template)


@router.get("/", response_model=List[TemplateResponse])
async def list_templates(
    bank_id: Optional[str] = Query(
        default=None,
        description="Filter by bank ID. Omit to return templates from all banks.",
    )
):
    """List templates, optionally filtered by bank."""
    templates = await cheque_svc.list_templates(bank_id=bank_id)
    return [_to_response(t) for t in templates]


@router.get("/{template_id}", response_model=TemplateResponse)
async def get_template(template_id: str):
    """Get a single template by ID."""
    template = await cheque_svc.get_template(template_id)
    if not template:
        raise HTTPException(
            status_code=404, detail=f"Template '{template_id}' not found"
        )
    return _to_response(template)


@router.delete("/{template_id}", status_code=204)
async def delete_template(template_id: str):
    """Delete a template record and its stored image."""
    deleted = await cheque_svc.delete_template(template_id)
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"Template '{template_id}' not found"
        )