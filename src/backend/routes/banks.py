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

from fastapi import APIRouter, HTTPException, Query, status

from src.backend.core.dependencies import BankServiceDep, ChequeServiceDep
from src.backend.models.cheque_template import Bank
from src.backend.schemas.banks import (BankDetailResponse, BankResponse,
                                    CreateBankRequest)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/banks", tags=["Banks"])



def _bank_to_response(bank: Bank, 
                    bank_service: BankServiceDep,
                    template_count: int = 0) -> BankResponse:
    images = bank_service.get_bank_images(bank)
    return BankResponse(
        id=str(bank.id),
        name=bank.name,
        directory=bank.directory,
        created_at=bank.created_at.isoformat(),
        template_count=template_count,
        image_count=len(images),
    )


@router.post("/", response_model=BankResponse, status_code=201)
async def create_bank(body: CreateBankRequest, 
                    bank_service: BankServiceDep, 
                    cheque_service: ChequeServiceDep):
    """
    Create a new bank and its image directory.

    Example:
        curl -X POST http://localhost:8000/banks/ \\
            -H "Content-Type: application/json" \\
            -d '{"name": "HSBC"}'
    """
    try:
        bank = await bank_service.create_bank(name=body.name)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except Exception as e:
        logger.error(f"Bank creation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to create bank: {e}")

    templates = await cheque_service.list_templates_for_bank(str(bank.id))
    return _bank_to_response(bank, bank_service=bank_service, template_count=len(templates))


@router.get("/", response_model=list[BankResponse])
async def list_banks(bank_service: BankServiceDep, cheque_service: ChequeServiceDep):
    """
    List all banks.

    Example:
        curl http://localhost:8000/banks/
    """
    banks = await bank_service.list_banks()
    result = []
    for bank in banks:
        templates = await cheque_service.list_templates_for_bank(str(bank.id))
        result.append(_bank_to_response(bank, 
                                        bank_service=bank_service, 
                                        template_count=len(templates)
                                        )
                    )
    return result


@router.get("/{bank_id}", response_model=BankDetailResponse)
async def get_bank(bank_id: str, 
                bank_service: BankServiceDep, 
                cheque_service: ChequeServiceDep):
    """
    Get a single bank with its image list.

    Example:
        curl http://localhost:8000/banks/BANK_ID
    """
    bank = await bank_service.get_bank(bank_id)
    if not bank:
        raise HTTPException(status_code=404, detail=f"Bank {bank_id} not found")

    templates = await cheque_service.list_templates_for_bank(bank_id)
    images = bank_service.get_bank_images(bank)

    return BankDetailResponse(
        id=str(bank.id),
        name=bank.name,
        directory=bank.directory,
        created_at=bank.created_at.isoformat(),
        template_count=len(templates),
        image_count=len(images),
        images=images,
    )


@router.get("/{bank_id}/images", response_model=list[str])
async def list_bank_images(bank_id: str, bank_service: BankServiceDep):
    """
    List all image filenames stored in a bank's directory.

    Example:
        curl http://localhost:8000/banks/BANK_ID/images
    """
    bank = await bank_service.get_bank(bank_id)
    if not bank:
        raise HTTPException(status_code=404, detail=f"Bank {bank_id} not found")
    return bank_service.get_bank_images(bank)


@router.get("/{bank_id}/templates")
async def list_bank_templates(bank_id: str, bank_service: BankServiceDep, cheque_service: ChequeServiceDep):
    """
    List all cheque templates for a bank.

    Example:
        curl http://localhost:8000/banks/BANK_ID/templates
    """
    bank = await bank_service.get_bank(bank_id)
    if not bank:
        raise HTTPException(status_code=404, detail=f"Bank {bank_id} not found")
    templates = await cheque_service.list_templates_for_bank(bank_id)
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
    bank_service: BankServiceDep,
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
    deleted = await bank_service.delete_bank(bank_id, delete_files=delete_files)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Bank {bank_id} not found")