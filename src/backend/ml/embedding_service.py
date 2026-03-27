"""
Embedding Service: Generate image embeddings and find best template matches.

Cosine Similarity vs Euclidean Distance:
-----------------------------------------
We use cosine similarity because:
1. L2-normalized embeddings → cosine similarity = dot product (fast)
2. Invariant to brightness/contrast differences across scanners
3. Range [−1,1] → easy to set meaningful thresholds
4. Better for high-dimensional spaces (embedding dim 128/256)
"""

import logging
import os
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms  # type: ignore

from src.backend.core.config import ml_settings
from src.backend.ml.siamese_network import SiameseNetwork

logger = logging.getLogger(__name__)

# ImageNet normalization (matches ResNet18 pretraining)
INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
])


class EmbeddingService:
    """Singleton service for generating and comparing image embeddings."""

    _instance: Optional["EmbeddingService"] = None
    _model: Optional[SiameseNetwork] = None

    @classmethod
    def get_instance(cls) -> "EmbeddingService":
        if cls._instance is None:
            cls._instance = EmbeddingService()
        return cls._instance

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load Siamese model from disk if checkpoint exists, else use untrained."""
        model = SiameseNetwork(
            embedding_dim=ml_settings.EMBEDDING_DIM,
            pretrained=True,
        )
        model_path = ml_settings.MODEL_PATH
        if os.path.exists(model_path):
            try:
                state_dict = torch.load(model_path, map_location=self.device)
                model.load_state_dict(state_dict)
                logger.info(f"Loaded Siamese model from {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load model weights: {e}. Using pretrained ResNet18.")
        else:
            logger.warning(
                f"Model checkpoint not found at {model_path}. "
                "Using pretrained ResNet18 features (train for best accuracy)."
            )

        model.to(self.device)
        model.eval()
        self._model = model

    def reload_model(self) -> None:
        """Reload model from disk (call after retraining)."""
        self._load_model()

    @torch.no_grad()
    def generate_embedding(self, image_path: str) -> list[float]:
        """
        Generate a normalized embedding vector for a cheque image.

        Args:
            image_path: Path to cheque image file
        Returns:
            List of floats (length = embedding_dim)
        """
        try:
            image = Image.open(image_path).convert("RGB")
            tensor = INFERENCE_TRANSFORM(image).unsqueeze(0).to(self.device)
            if self._model is None:
                raise RuntimeError("Siamese model is not loaded.")
            embedding = self._model.encode(tensor)
            return embedding.squeeze(0).cpu().numpy().tolist()
        except Exception as e:
            logger.error(f"Failed to generate embedding for {image_path}: {e}")
            raise

    @torch.no_grad()
    def generate_embedding_from_pil(self, image: Image.Image) -> list[float]:
        """Generate embedding directly from a PIL image."""
        try:
            image = image.convert("RGB")
            tensor = INFERENCE_TRANSFORM(image).unsqueeze(0).to(self.device)
            if self._model is None:
                raise RuntimeError("Siamese model is not loaded.")
            embedding = self._model.encode(tensor)
            return embedding.squeeze(0).cpu().numpy().tolist()
        except Exception as e:
            logger.error(f"Failed to generate embedding from PIL image: {e}")
            raise

    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """
        Compute cosine similarity between two embedding vectors.

        Since embeddings are L2-normalized, dot product == cosine similarity.
        Result in [−1, 1]; higher is more similar.
        """
        a = np.array(vec_a, dtype=np.float32)
        b = np.array(vec_b, dtype=np.float32)
        # Guard against zero vectors
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    @staticmethod
    def find_best_match(
        query_embedding: list[float],
        templates: list[dict],  # [{"id": ..., "embedding_vector": [...], ...}]
        threshold: float = 0.5,
    ) -> Optional[dict]:
        """
        Find the template with highest cosine similarity to the query.

        Args:
            query_embedding: Embedding of the uploaded cheque
            templates: List of template dicts with "embedding_vector"
            threshold: Minimum similarity to accept a match
        Returns:
            Best matching template dict, or None if below threshold
        """
        best_score = -1.0
        best_template = None

        for template in templates:
            stored_emb = template.get("embedding_vector", [])
            if not stored_emb:
                continue
            score = EmbeddingService.cosine_similarity(query_embedding, stored_emb)
            if score > best_score:
                best_score = score
                best_template = template

        if best_template is not None and best_score >= threshold:
            best_template["similarity_score"] = best_score
            return best_template

        logger.warning(
            f"No template matched above threshold {threshold}. "
            f"Best score: {best_score:.4f}"
        )
        return None