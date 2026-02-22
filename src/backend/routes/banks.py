"""
Bank management API routes.

POST   /banks/              — Create a new bank
GET    /banks/              — List all banks
GET    /banks/{id}          — Get single bank with its templates
DELETE /banks/{id}          — Delete bank (optionally purge files)
GET    /banks/{id}/images   — List image filenames in bank directory
GET    /banks/{id}/templates— List all templates for a bank
"""

import logging
from typing import List
from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from src.backend.models.cheque_template import Bank
from src.backend.services.bank_service import BankService
from src.backend.services.cheque_service import ChequeService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/banks", tags=["Banks"])
bank_svc = BankService()
cheque_svc = ChequeService()


# ─── Schemas ──────────────────────────────────────────────────────────────────

class CreateBankRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100,
                    description="Bank display name, e.g. 'HSBC' or 'Barclays'")


class BankResponse(BaseModel):
    id: str
    name: str
    directory: str
    created_at: str
    template_count: int = 0
    image_count: int = 0


class BankDetailResponse(BankResponse):
    images: List[str] = []


def _bank_to_response(bank: Bank, template_count: int = 0) -> BankResponse:
    svc = BankService()
    images = svc.get_bank_images(bank)
    return BankResponse(
        id=str(bank.id),
        name=bank.name,
        directory=bank.directory,
        created_at=bank.created_at.isoformat(),
        template_count=template_count,
        image_count=len(images),
    )


# ─── Endpoints ────────────────────────────────────────────────────────────────

@router.post("/", response_model=BankResponse, status_code=201)
async def create_bank(body: CreateBankRequest):
    """
    Create a new bank and its image directory.

    Example:
        curl -X POST http://localhost:8000/banks/ \\
            -H "Content-Type: application/json" \\
            -d '{"name": "HSBC"}'
    """
    try:
        bank = await bank_svc.create_bank(name=body.name)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except Exception as e:
        logger.error(f"Bank creation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to create bank: {e}")

    templates = await cheque_svc.list_templates_for_bank(str(bank.id))
    return _bank_to_response(bank, template_count=len(templates))


@router.get("/", response_model=List[BankResponse])
async def list_banks():
    """
    List all banks.

    Example:
        curl http://localhost:8000/banks/
    """
    banks = await bank_svc.list_banks()
    result = []
    for bank in banks:
        templates = await cheque_svc.list_templates_for_bank(str(bank.id))
        result.append(_bank_to_response(bank, template_count=len(templates)))
    return result


@router.get("/{bank_id}", response_model=BankDetailResponse)
async def get_bank(bank_id: str):
    """
    Get a single bank with its image list.

    Example:
        curl http://localhost:8000/banks/BANK_ID
    """
    bank = await bank_svc.get_bank(bank_id)
    if not bank:
        raise HTTPException(status_code=404, detail=f"Bank {bank_id} not found")

    templates = await cheque_svc.list_templates_for_bank(bank_id)
    images = bank_svc.get_bank_images(bank)

    return BankDetailResponse(
        id=str(bank.id),
        name=bank.name,
        directory=bank.directory,
        created_at=bank.created_at.isoformat(),
        template_count=len(templates),
        image_count=len(images),
        images=images,
    )


@router.get("/{bank_id}/images", response_model=List[str])
async def list_bank_images(bank_id: str):
    """
    List all image filenames stored in a bank's directory.

    Example:
        curl http://localhost:8000/banks/BANK_ID/images
    """
    bank = await bank_svc.get_bank(bank_id)
    if not bank:
        raise HTTPException(status_code=404, detail=f"Bank {bank_id} not found")
    return bank_svc.get_bank_images(bank)


@router.get("/{bank_id}/templates")
async def list_bank_templates(bank_id: str):
    """
    List all cheque templates for a bank.

    Example:
        curl http://localhost:8000/banks/BANK_ID/templates
    """
    bank = await bank_svc.get_bank(bank_id)
    if not bank:
        raise HTTPException(status_code=404, detail=f"Bank {bank_id} not found")
    templates = await cheque_svc.list_templates_for_bank(bank_id)
    return [
        {
            "id": str(t.id),
            "image_filename": t.image_filename,
            "bank_name": t.bank_name,
            "annotation_count": len(t.annotations),
            "has_embedding": bool(t.embedding_vector),
            "created_at": t.created_at.isoformat(),
        }
        for t in templates
    ]


@router.delete("/{bank_id}", status_code=204)
async def delete_bank(
    bank_id: str,
    delete_files: bool = Query(
        default=False,
        description="If true, also deletes all image files from disk",
    ),
):
    """
    Delete a bank record (and optionally its images).

    Example:
        curl -X DELETE "http://localhost:8000/banks/BANK_ID?delete_files=true"
    """
    deleted = await bank_svc.delete_bank(bank_id, delete_files=delete_files)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Bank {bank_id} not found")