"""
Database connection module.
Initializes async MongoDB connection using Motor and Beanie ODM.
"""

import logging
from motor.motor_asyncio import AsyncIOMotorClient
from beanie import init_beanie
from src.backend.models.cheque_template import ChequeTemplate, Bank
from src.backend.config import settings

logger = logging.getLogger(__name__)


async def init_db() -> None:
    """Initialize MongoDB connection and Beanie ODM."""
    try:
        client = AsyncIOMotorClient(settings.MONGO_URI)
        await init_beanie(
            database=client[settings.MONGO_DB_NAME],
            document_models=[Bank, ChequeTemplate],
        )
        logger.info(f"Connected to MongoDB: {settings.MONGO_DB_NAME}")
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {e}")
        raise