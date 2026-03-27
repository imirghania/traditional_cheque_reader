"""
Application configuration via environment variables.

All settings are driven by environment variables (or a .env file).
No values should be hardcoded in service or route code.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

_base_config = SettingsConfigDict(
    env_file=".env",
    env_ignore_empty=True,
    extra="ignore",
)

class MongoDBSettings(BaseSettings):
    MONGO_HOST: str = "localhost"
    MONGO_PORT: int = 27017 # Constructed property, not env variable
    MONGO_DB_NAME: str = "cheque_ocr"
    
    model_config = SettingsConfigDict(
        **_base_config,
        env_prefix="MONGO_"
        )
    
    @property
    def MONGO_URI(self) -> str:
        return f"mongodb://{self.MONGO_HOST}:{self.MONGO_PORT}"


class UploadSettings(BaseSettings):
    TEMPLATES_DIR: str = "data/templates"
    UPLOADS_DIR: str = "data/uploads"
    
    model_config = SettingsConfigDict(
        **_base_config,
        env_prefix="FILES_"
        )
    
    def ensure_dirs(self) -> None:
        """Create required local directories on startup."""
        Path(self.TEMPLATES_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.UPLOADS_DIR).mkdir(parents=True, exist_ok=True)


class StorageSettings(BaseSettings):
    STORAGE_BACKEND: str = "local"
    settings: dict | None = None  # Additional settings for the storage backend (e.g. S3 credentials)
    
    model_config = SettingsConfigDict(
        **_base_config,
        env_prefix="STORAGE_"
        )


class MLSettings(BaseSettings):
    MODEL_PATH: str = "training/checkpoints/siamese_model.pth"
    EMBEDDING_DIM: int = 128
    
    model_config = SettingsConfigDict(
        **_base_config,
        env_prefix="ML_"
        )
    
    def ensure_dirs(self) -> None:
        """Create required local directories on startup."""
        Path(self.MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)


class OCRSettings(BaseSettings):
    # ── OCR engine (registry key: "tesseract" | "easyocr | etc") ───────────────────
    # OCR_ENGINE: str = "tesseract"
    OCR_ENGINE: str = "easyocr"
    # OCR_ENGINE: str = "glm_ocr"
    
    # ── Document Preprocessor ─────────────────────────────────────────────────
    PREPROCESS_ENABLED: bool = True    # Set False to skip all preprocessing
    PREPROCESS_MIN_AREA_RATIO: float = 0.15   # Minimum contour/image area ratio
    PREPROCESS_MAX_SKEW_DEG: float = 45.0     # Max skew angle to correct
    PREPROCESS_ENABLE_OSD: bool = True        # Use Tesseract OSD for orientation
    THREAD_WORKERS: int = 4                     # Number of threads for OCR engine (if supported)
    
    model_config = SettingsConfigDict(
        **_base_config,
        env_prefix="OCR_"
        )


class AppSettings(BaseSettings):
    # ── API ───────────────────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    model_config = _base_config


app_settings = AppSettings()
mongodb_settings = MongoDBSettings()
upload_settings = UploadSettings()
ml_settings = MLSettings()
storage_settings = StorageSettings()
ocr_settings = OCRSettings()

upload_settings.ensure_dirs()
ml_settings.ensure_dirs()