"""
Application configuration via environment variables.

All settings are driven by environment variables (or a .env file).
No values should be hardcoded in service or route code.
"""

from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # ── MongoDB ────────────────────────────────────────────────────────────────
    MONGO_URI: str = "mongodb://localhost:27017"
    MONGO_DB_NAME: str = "cheque_ocr"
    
    # ── Directories ───────────────────────────────────────────────────────────
    TEMPLATES_DIR: str = "data/templates"
    UPLOADS_DIR: str = "data/uploads"
    
    # ── ML ────────────────────────────────────────────────────────────────────
    MODEL_PATH: str = "training/checkpoints/siamese_model.pth"
    EMBEDDING_DIM: int = 128
    
    # ── OCR engine (registry key: "tesseract" | "easyocr") ───────────────────
    # OCR_ENGINE: str = "tesseract"
    OCR_ENGINE: str = "easyocr"
    
    # ── Storage backend (registry key: "local" | "s3") ───────────────────────
    STORAGE_BACKEND: str = "local"
    
    # ── S3 / MinIO (only required when STORAGE_BACKEND=s3) ───────────────────
    S3_BUCKET: str = ""
    S3_REGION: str = "us-east-1"
    S3_PREFIX: str = ""
    S3_ENDPOINT_URL: str = ""          # Leave blank for real AWS
    
    # ── Document Preprocessor ─────────────────────────────────────────────────
    PREPROCESS_ENABLED: bool = True    # Set False to skip all preprocessing
    PREPROCESS_MIN_AREA_RATIO: float = 0.15   # Minimum contour/image area ratio
    PREPROCESS_MAX_SKEW_DEG: float = 45.0     # Max skew angle to correct
    PREPROCESS_ENABLE_OSD: bool = True        # Use Tesseract OSD for orientation
    
    # ── API ───────────────────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    class Config:
        env_file = ".env"
        extra = "ignore"
    
    def ensure_dirs(self) -> None:
        """Create required local directories on startup."""
        Path(self.TEMPLATES_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.UPLOADS_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()