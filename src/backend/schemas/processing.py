from pydantic import BaseModel


class ProcessingResponse(BaseModel):
    matched_template_id: str | None = None
    matched_template_filename: str | None = None
    matched_bank_id: str | None = None
    matched_bank_name: str | None = None
    similarity_score: float | None = None
    extracted_fields: dict[str, str] = {}
    # Preprocessing audit
    preprocessing_steps: list[str] = []
    preprocessing_skew_deg: float = 0.0
    preprocessing_orientation: int = 0
    processing_time_ms: float | None = None
    error: str | None = None