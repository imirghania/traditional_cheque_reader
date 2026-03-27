from pydantic import BaseModel, Field

from src.backend.models.cheque_template import Annotation


class AnnotationRequest(BaseModel):
    annotations: list[Annotation] = Field(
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
    bank_id: str | None = None
    bank_name: str = ""
    annotations: list[Annotation]
    has_embedding: bool
    annotation_count: int
    created_at: str