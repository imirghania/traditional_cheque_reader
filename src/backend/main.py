"""
Bank Cheque OCR System — FastAPI Backend

Entry point for the API server.
Initializes MongoDB connection, mounts all routers.

Run:
    uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.backend.core.config import (ml_settings, mongodb_settings, 
                                    ocr_settings, storage_settings
                                    )
from src.backend.database import init_db
from src.backend.routes.banks import router as banks_router
from src.backend.routes.processing import router as processing_router
from src.backend.routes.templates import router as templates_router
from src.backend.services import cheque_service
from src.backend.core.logging.logger import setup_logging
from src.backend.ocr.registry import get_ocr_engine
# ─── Logging Setup ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ─── Lifespan (startup / shutdown) ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Async lifespan handler for startup and shutdown events."""
    logger.info("Starting up Cheque OCR API...")
    await init_db()
    setup_logging()
    logger.info("MongoDB initialized.")
    ocr_engine = get_ocr_engine(ocr_settings.OCR_ENGINE)
    ocr_engine()  # Instantiate to trigger model load
    logger.info(f"OCR engine '{ocr_settings.OCR_ENGINE}' initialized.")
    yield
    cheque_service.ChequeService.shutdown()
    logger.info("Shutting down Cheque OCR API.")


# ─── App Factory ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Bank Cheque OCR System",
    description=(
        "A production-grade system for cheque template annotation, "
        "Siamese network matching, and OCR field extraction."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ─── CORS ────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Restrict in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Static Files (serve template images) ────────────────────────────────────
app.mount("/data", StaticFiles(directory="data"), name="data")

# ─── Routers ─────────────────────────────────────────────────────────────────
app.include_router(banks_router)
app.include_router(templates_router)
app.include_router(processing_router)


@app.get("/", tags=["Health"])
async def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "service": "Bank Cheque OCR System",
        "version": "3.0.0",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health():
    """Detailed health check including all configured subsystems."""
    import torch

    from src.backend.ocr.registry import list_engines
    from src.backend.storage.registry import list_backends

    return {
        "status": "healthy",
        "mongo_db": mongodb_settings.MONGO_DB_NAME,
        "ocr_engine": ocr_settings.OCR_ENGINE,
        "ocr_engines_available": list_engines(),
        "storage_backend": storage_settings.STORAGE_BACKEND,
        "storage_backends_available": list_backends(),
        "preprocessing_enabled": ocr_settings.PREPROCESS_ENABLED,
        "cuda_available": torch.cuda.is_available(),
        "embedding_dim": ml_settings.EMBEDDING_DIM,
    }