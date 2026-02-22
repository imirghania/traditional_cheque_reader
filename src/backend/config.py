"""
Application configuration via environment variables.
"""

from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # MongoDB
    MONGO_URI: str = "mongodb://localhost:27017"
    MONGO_DB_NAME: str = "cheque_ocr"

    # Directories
    TEMPLATES_DIR: str = "data/templates"
    UPLOADS_DIR: str = "data/uploads"

    # ML
    MODEL_PATH: str = "training/checkpoints/siamese_model.pth"
    EMBEDDING_DIM: int = 128

    # OCR
    OCR_ENGINE: str = "tesseract"  # "tesseract" or "easyocr"

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    class Config:
        env_file = ".env"
        extra = "ignore"

    def ensure_dirs(self) -> None:
        Path(self.TEMPLATES_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.UPLOADS_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()