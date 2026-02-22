"""
MongoDB document models using Beanie ODM.

Changes from v1:
    - Added Bank document for bank-based template organization
    - Annotation coordinates are now RELATIVE floats in [0.0, 1.0]
    (normalized to image width/height), not absolute pixels
    - ChequeTemplate now links to a Bank document
    - Pydantic validators enforce coordinate validity
"""

from datetime import datetime, timezone
from typing import List, Optional
from beanie import Document, Link
from pydantic import BaseModel, Field, model_validator


# ─── Bank Document ────────────────────────────────────────────────────────────

class Bank(Document):
    """
    A financial institution that issues cheques.
    Templates are organized per bank.

    Example MongoDB document:
    {
        "_id": "66a1000000000000abcdef01",
        "name": "HSBC",
        "directory": "data/templates/HSBC",
        "created_at": "2024-07-01T10:00:00Z"
    }
    """
    name: str = Field(..., min_length=1, max_length=100)
    directory: str           # Absolute/relative path to bank's image folder
    created_at: datetime = Field(default_factory=datetime.now)

    class Settings:
        name = "banks"

    class Config:
        json_schema_extra = {
            "example": {
                "name": "HSBC",
                "directory": "data/templates/HSBC",
                "created_at": "2024-07-01T10:00:00.000Z",
            }
        }


# ─── Annotation (relative coordinates) ───────────────────────────────────────

class Annotation(BaseModel):
    """
    Bounding box annotation for a cheque field.

    IMPORTANT: All coordinates are RELATIVE (normalized) floats in [0.0, 1.0]:
        x_min, x_max  →  fraction of image WIDTH
        y_min, y_max  →  fraction of image HEIGHT

    To convert back to pixels:
        x_min_px = int(x_min * image_width)
        x_max_px = int(x_max * image_width)
        y_min_px = int(y_min * image_height)
        y_max_px = int(y_max * image_height)

    Example for a 1000×400 image:
        x_min=0.10 → 100px,  x_max=0.52 → 520px
        y_min=0.50 → 200px,  y_max=0.65 → 260px
    """
    field_name: str
    x_min: float = Field(..., ge=0.0, le=1.0, 
                        description="Left edge, fraction of image width")
    y_min: float = Field(..., ge=0.0, le=1.0, 
                        description="Top edge, fraction of image height")
    x_max: float = Field(..., ge=0.0, le=1.0, 
                        description="Right edge, fraction of image width")
    y_max: float = Field(..., ge=0.0, le=1.0, 
                        description="Bottom edge, fraction of image height")

    @model_validator(mode="after")
    def validate_box_ordering(self) -> "Annotation":
        """Ensure the bounding box is geometrically valid."""
        if self.x_min >= self.x_max:
            raise ValueError(
                f"x_min ({self.x_min}) must be strictly less than x_max ({self.x_max})"
            )
        if self.y_min >= self.y_max:
            raise ValueError(
                f"y_min ({self.y_min}) must be strictly less than y_max ({self.y_max})"
            )
        return self

    def to_pixels(self, image_width: int, image_height: int) -> tuple[int, int, int, int]:
        """
        Convert relative coordinates to absolute pixel coordinates.

        Returns:
            (x_min_px, y_min_px, x_max_px, y_max_px)
        """
        return (
            int(self.x_min * image_width),
            int(self.y_min * image_height),
            int(self.x_max * image_width),
            int(self.y_max * image_height),
        )

    @classmethod
    def from_pixels(
        cls,
        field_name: str,
        x_min_px: float,
        y_min_px: float,
        x_max_px: float,
        y_max_px: float,
        image_width: int,
        image_height: int,
    ) -> "Annotation":
        """
        Create an Annotation from absolute pixel coordinates by normalizing them.
        """
        return cls(
            field_name=field_name,
            x_min=round(x_min_px / image_width, 6),
            y_min=round(y_min_px / image_height, 6),
            x_max=round(x_max_px / image_width, 6),
            y_max=round(y_max_px / image_height, 6),
        )

    class Config:
        json_schema_extra = {
            "example": {
                "field_name": "account_number",
                "x_min": 0.10,
                "y_min": 0.52,
                "x_max": 0.42,
                "y_max": 0.65,
            }
        }


# ─── ChequeTemplate Document ──────────────────────────────────────────────────

class ChequeTemplate(Document):
    """
    MongoDB document representing a cheque template with bank linkage,
    relative-coordinate annotations, and a Siamese embedding vector.

    Example MongoDB document:
    {
        "_id": "66a1b2c3d4e5f678abcdef01",
        "image_filename": "cheque_001.jpg",
        "image_path": "data/templates/HSBC/cheque_001.jpg",
        "bank_id": { "$ref": "banks", "$id": "66a1000000000000abcdef01" },
        "bank_name": "HSBC",
        "annotations": [
            { "field_name": "payee_name",
                "x_min": 0.12, "y_min": 0.51, "x_max": 0.55, "y_max": 0.66 },
            { "field_name": "amount",
                "x_min": 0.65, "y_min": 0.68, "x_max": 0.92, "y_max": 0.82 },
            { "field_name": "date",
                "x_min": 0.70, "y_min": 0.26, "x_max": 0.95, "y_max": 0.40 }
        ],
        "embedding_vector": [0.082, -0.143, 0.291, ...],
        "created_at": "2024-07-01T10:30:00.000Z"
    }
    """
    image_filename: str
    image_path: str
    bank_id: Optional[Link[Bank]] = None
    bank_name: str = ""          # Denormalized for fast reads (avoids fetch)
    annotations: List[Annotation] = Field(default_factory=list)
    embedding_vector: List[float] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)

    class Settings:
        name = "cheque_templates"