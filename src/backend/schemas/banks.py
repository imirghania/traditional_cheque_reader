from pydantic import BaseModel, Field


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
    images: list[str] = []