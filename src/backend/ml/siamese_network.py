"""
Siamese Network implementation using PyTorch with ResNet18 backbone.

HOW IT WORKS:
-------------
A Siamese network uses two identical CNN branches (shared weights) to encode
two images into embedding vectors. During training, pairs of images are fed:
  - "Positive" pairs: same cheque type  → embeddings should be CLOSE
  - "Negative" pairs: different types   → embeddings should be FAR apart

Contrastive Loss penalizes the network when:
  - Similar pairs have large distance
  - Dissimilar pairs have small distance (below a margin)

For inference: a new cheque image is encoded once, then cosine similarity
is computed against all stored template embeddings to find the best match.

WHY COSINE SIMILARITY:
  - Measures angular similarity (direction) not magnitude
  - Range: [-1, 1] — easy to threshold
  - More robust to L2 magnitude differences from lighting/scanner variation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import logging

logger = logging.getLogger(__name__)


class SiameseNetwork(nn.Module):
    """
    Siamese Network with ResNet18 backbone.

    Architecture:
        ResNet18 (pretrained, frozen early layers)
        → Global Average Pool
        → FC(512, 256)
        → ReLU
        → FC(256, embedding_dim)
        → L2 Normalize
    """

    def __init__(self, embedding_dim: int = 128, pretrained: bool = True):
        super(SiameseNetwork, self).__init__()
        self.embedding_dim = embedding_dim

        # Load ResNet18 backbone
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)

        # Remove the final classification layer
        # Output: (batch, 512, H, W) → after avgpool: (batch, 512)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])

        # Freeze early layers to preserve pretrained features
        for i, child in enumerate(self.backbone.children()):
            if i < 6:  # Freeze up to layer2
                for param in child.parameters():
                    param.requires_grad = False

        # Embedding projection head
        self.embedding_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, embedding_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode a single image batch into L2-normalized embeddings.

        Args:
            x: Image tensor of shape (B, 3, H, W)
        Returns:
            embeddings: (B, embedding_dim), L2 normalized
        """
        features = self.backbone(x)           # (B, 512, 1, 1)
        features = features.view(features.size(0), -1)  # (B, 512)
        embeddings = self.embedding_head(features)       # (B, embed_dim)
        embeddings = F.normalize(embeddings, p=2, dim=1) # L2 normalize
        return embeddings

    def forward(
        self, img1: torch.Tensor, img2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for a pair of images.

        Returns:
            (embed1, embed2): Tuple of normalized embedding tensors
        """
        embed1 = self.encode(img1)
        embed2 = self.encode(img2)
        return embed1, embed2


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss (Hadsell et al., 2006).

    Formula:
        L = (1-Y) * (1/2) * D^2
          + Y * (1/2) * max(0, margin - D)^2

    Where:
        Y = 0 for similar pairs (same class)
        Y = 1 for dissimilar pairs (different class)
        D = Euclidean distance between embeddings
        margin = minimum required distance for dissimilar pairs

    This loss:
        - Pulls similar pairs CLOSER together (minimize D when Y=0)
        - Pushes dissimilar pairs APART (penalize if D < margin when Y=1)
    """

    def __init__(self, margin: float = 1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(
        self,
        embed1: torch.Tensor,
        embed2: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            embed1, embed2: Embedding tensors (B, D)
            label: 0 = similar pair, 1 = dissimilar pair  (B,)
        Returns:
            Scalar loss
        """
        distance = F.pairwise_distance(embed1, embed2, p=2)
        similar_loss = (1 - label) * 0.5 * distance.pow(2)
        dissimilar_loss = label * 0.5 * F.relu(self.margin - distance).pow(2)
        loss = (similar_loss + dissimilar_loss).mean()
        return loss