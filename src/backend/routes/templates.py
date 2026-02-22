"""
Template management API routes.

POST /templates/upload              — Upload cheque image to a bank's directory
POST /templates/{id}/annotate       — Save RELATIVE bounding box annotations
GET  /templates/                    — List all templates (optional bank filter)
GET  /templates/{id}                — Get single template
DELETE /templates/{id}              — Delete template record

Annotation coordinates must be relative floats in [0.0, 1.0].
The API validates this via Pydantic; absolute pixel values will be rejected.
"""

import logging
import shutil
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
                    {
                        "field_name": "payee_name",
                        "x_min": 0.12, "y_min": 0.51,
                        "x_max": 0.55, "y_max": 0.66
                    },
                    {
                        "field_name": "amount",
                        "x_min": 0.65, "y_min": 0.68,
                        "x_max": 0.92, "y_max": 0.82
                    }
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
    Upload a cheque image into the bank's directory and create a template.
    Automatically generates a Siamese embedding.

    Example:
        curl -X POST "http://localhost:8000/templates/upload?bank_id=BANK_ID" \\
            -F "file=@/path/to/cheque.jpg"
    """
    # Validate file type
    allowed = {"image/jpeg", "image/png", "image/tiff", "image/bmp"}
    if file.content_type not in allowed:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {allowed}",
        )

    # Resolve bank
    bank = await bank_svc.get_bank(bank_id)
    if not bank:
        raise HTTPException(status_code=404, detail=f"Bank '{bank_id}' not found")

    # Save image into the bank's directory
    bank_dir = bank_svc.ensure_bank_directory(bank)
    save_path = bank_dir / file.filename

    try:
        with open(save_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)
        logger.info(f"Saved template image: {save_path}")
    except Exception as exc:
        logger.error(f"File save failed: {exc}")
        raise HTTPException(status_code=500, detail=f"File save failed: {exc}")

    # Create template record with embedding
    try:
        template = await cheque_svc.save_template(
            image_filename=file.filename,
            image_path=str(save_path),
            bank=bank,
        )
        return _to_response(template)
    except Exception as exc:
        save_path.unlink(missing_ok=True)
        logger.error(f"Template DB save failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Database error: {exc}")


@router.post(
    "/{template_id}/annotate",
    response_model=TemplateResponse,
    summary="Save relative bounding box annotations",
)
async def save_annotations(template_id: str, body: AnnotationRequest):
    """
    Save bounding box annotations (relative coordinates, [0,1]) for a template.

    All coordinate values must be between 0.0 and 1.0.
    x values are relative to image width; y values to image height.

    Example (1000×400 image):
        payee_name: x_min=0.12, y_min=0.51, x_max=0.55, y_max=0.66
        → pixels: (120, 204, 550, 264)

    curl Example:
        curl -X POST http://localhost:8000/templates/TEMPLATE_ID/annotate \\
            -H "Content-Type: application/json" \\
            -d '{
            "annotations": [
                {"field_name": "payee_name",
                "x_min": 0.12, "y_min": 0.51, "x_max": 0.55, "y_max": 0.66},
                {"field_name": "amount",
                "x_min": 0.65, "y_min": 0.68, "x_max": 0.92, "y_max": 0.82},
                {"field_name": "date",
                "x_min": 0.70, "y_min": 0.26, "x_max": 0.95, "y_max": 0.40},
                {"field_name": "account_number",
                "x_min": 0.10, "y_min": 0.84, "x_max": 0.35, "y_max": 0.96}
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
    """
    List templates. Optionally filter by bank.

    Examples:
        curl http://localhost:8000/templates/
        curl "http://localhost:8000/templates/?bank_id=BANK_ID"
    """
    templates = await cheque_svc.list_templates(bank_id=bank_id)
    return [_to_response(t) for t in templates]


@router.get("/{template_id}", response_model=TemplateResponse)
async def get_template(template_id: str):
    """
    Get a single template by ID.

    Example:
        curl http://localhost:8000/templates/TEMPLATE_ID
    """
    template = await cheque_svc.get_template(template_id)
    if not template:
        raise HTTPException(
            status_code=404, detail=f"Template '{template_id}' not found"
        )
    return _to_response(template)


@router.delete("/{template_id}", status_code=204)
async def delete_template(template_id: str):
    """
    Delete a template record (image file on disk is NOT removed).

    Example:
        curl -X DELETE http://localhost:8000/templates/TEMPLATE_ID
    """
    deleted = await cheque_svc.delete_template(template_id)
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"Template '{template_id}' not found"
        )