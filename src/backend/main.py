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

from src.backend.database import init_db
from src.backend.routes import register_routes
from src.backend.config import settings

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
    logger.info("MongoDB initialized.")
    yield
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
register_routes(app)


@app.get("/", tags=["Health"])
async def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "service": "Bank Cheque OCR System",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health():
    """Detailed health check."""
    import torch
    return {
        "status": "healthy",
        "mongo_db": settings.MONGO_DB_NAME,
        "ocr_engine": settings.OCR_ENGINE,
        "cuda_available": torch.cuda.is_available(),
        "embedding_dim": settings.EMBEDDING_DIM,
    }