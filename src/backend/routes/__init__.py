from fastapi import FastAPI
from src.backend.routes.templates import router as templates_router
from src.backend.routes.processing import router as processing_router
from src.backend.routes.banks import router as banks_router

def register_routes(app: FastAPI):
    app.include_router(templates_router, tags=["Templates"])
    app.include_router(processing_router, tags=["Processing"])
    app.include_router(banks_router, tags=["Banks"])