from fastapi import Depends

from src.backend.services.bank_service import BankService
from src.backend.services.cheque_service import ChequeService
from typing import Annotated


def get_bank_service() -> BankService:
    """Dependency provider for BankService."""
    return BankService()

def get_cheque_service() -> ChequeService:
    """Dependency provider for ChequeService."""
    return ChequeService()



BankServiceDep = Annotated[BankService, Depends(get_bank_service)]
ChequeServiceDep = Annotated[ChequeService, Depends(get_cheque_service)]