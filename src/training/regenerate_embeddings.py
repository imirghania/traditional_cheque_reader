"""
Regenerate Embeddings Script
============================

After retraining the Siamese network, existing template embeddings
in MongoDB will be stale (from the old model).

Run this script to regenerate all embeddings using the new model.

Usage:
    python -m training.regenerate_embeddings

This script:
1. Loads the new Siamese model
2. Fetches all templates from MongoDB
3. Re-generates embeddings for each template image
4. Updates MongoDB documents with new embeddings
"""

import asyncio
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from motor.motor_asyncio import AsyncIOMotorClient
from beanie import init_beanie

from src.backend.models.cheque_template import ChequeTemplate
from src.backend.ml.embedding_service import EmbeddingService
from src.backend.core.config import mongodb_settings, ml_settings

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


async def regenerate_all_embeddings():
    """Regenerate embeddings for all templates in MongoDB."""
    # Init DB
    client = AsyncIOMotorClient(mongodb_settings.MONGO_URI)
    await init_beanie(
        database=client[mongodb_settings.MONGO_DB_NAME],
        document_models=[ChequeTemplate],
    )
    logger.info("Connected to MongoDB")

    # Init embedding service (loads latest model)
    emb_service = EmbeddingService()
    logger.info(f"Loaded model from {ml_settings.MODEL_PATH}")

    templates = await ChequeTemplate.find_all().to_list()
    logger.info(f"Found {len(templates)} templates to update")

    success, failed = 0, 0
    for template in templates:
        try:
            if not Path(template.image_path).exists():
                logger.warning(
                    f"Image not found: {template.image_path} "
                    f"(template: {template.id})"
                )
                failed += 1
                continue

            new_embedding = emb_service.generate_embedding(template.image_path)
            template.embedding_vector = new_embedding
            await template.save()
            logger.info(
                f"✓ Updated embedding for: {template.image_filename}"
            )
            success += 1
        except Exception as e:
            logger.error(f"✗ Failed for {template.image_filename}: {e}")
            failed += 1

    logger.info(
        f"\nDone! Updated: {success}/{len(templates)} | Failed: {failed}"
    )


if __name__ == "__main__":
    asyncio.run(regenerate_all_embeddings())