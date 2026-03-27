"""
Siamese Network Training Script
================================

Trains the network to learn embeddings that:
    - Pull same-bank cheque images CLOSER in embedding space
    - Push different-bank cheque images APART

Data Structure Expected:
    training/
    └── data/
        ├── bank_a/
        │   ├── cheque_001.jpg
        │   ├── cheque_002.jpg
        │   └── ...
        ├── bank_b/
        │   └── ...
        └── bank_c/
            └── ...

Each subdirectory = one cheque "class" (e.g. bank or cheque format).

When to Retrain:
    - When 3+ new templates of a new bank are added
    - When accuracy drops below acceptable threshold
    - Run: python -m training.train_siamese

HOW RETRAINING WORKS:
    1. New templates are added via the Streamlit UI → saved to disk + MongoDB
    2. Collect all annotated template images organized by bank/type
    3. Run this training script
    4. New model checkpoint overwrites the old one
    5. Backend auto-reloads model on next request (or restart server)
"""

import os
import sys
import logging
import random
from pathlib import Path
from itertools import combinations

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms # type: ignore
from PIL import Image

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backend.ml.siamese_network import SiameseNetwork, ContrastiveLoss
from src.backend.core.config import ml_settings

# ─── Config ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)

TRAIN_DATA_DIR = "training/data"
CHECKPOINT_DIR = "training/checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "siamese_model.pth")

EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
MARGIN = 1.0
EMBEDDING_DIM = ml_settings.EMBEDDING_DIM
NUM_WORKERS = 2
PAIRS_PER_CLASS = 20  # Positive pairs per class to generate


# ─── Data Augmentation ────────────────────────────────────────────────────────
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.3),
    transforms.RandomRotation(degrees=5),
    transforms.ColorJitter(
        brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05
    ),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ─── Dataset ─────────────────────────────────────────────────────────────────
class SiamesePairDataset(Dataset):
    """
    Generates pairs of (img1, img2, label) where:
        label=0 → same class (positive pair, similar)
        label=1 → different classes (negative pair, dissimilar)

    Generates balanced pairs (50% positive, 50% negative).
    """

    def __init__(
        self,
        data_dir: str,
        transform=None,
        pairs_per_class: int = PAIRS_PER_CLASS,
    ):
        self.transform = transform
        self.pairs: list[tuple[str, str, int]] = []

        # Load image paths grouped by class
        data_path = Path(data_dir)
        if not data_path.exists():
            raise FileNotFoundError(
                f"Training data not found: {data_dir}\n"
                "Create subdirectories per bank/cheque type and add images."
            )

        class_images: dict[str, list[str]] = {}
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

        for class_dir in sorted(data_path.iterdir()):
            if not class_dir.is_dir():
                continue
            images = [
                str(p) for p in class_dir.iterdir()
                if p.suffix.lower() in image_extensions
            ]
            if len(images) >= 2:
                class_images[class_dir.name] = images

        if len(class_images) < 2:
            raise ValueError(
                "Need at least 2 classes with 2+ images each for training."
            )

        classes = list(class_images.keys())
        logger.info(f"Found {len(classes)} classes: {classes}")

        # Generate positive pairs (same class)
        for cls, images in class_images.items():
            pos_pairs = list(combinations(images, 2))
            random.shuffle(pos_pairs)
            for img1, img2 in pos_pairs[:pairs_per_class]:
                self.pairs.append((img1, img2, 0))  # label=0: similar

        # Generate negative pairs (different classes)
        n_neg = len(self.pairs)  # Balance with positives
        neg_count = 0
        while neg_count < n_neg:
            cls_a, cls_b = random.sample(classes, 2)
            img1 = random.choice(class_images[cls_a])
            img2 = random.choice(class_images[cls_b])
            self.pairs.append((img1, img2, 1))  # label=1: dissimilar
            neg_count += 1

        random.shuffle(self.pairs)
        logger.info(
            f"Dataset: {len(self.pairs)} pairs "
            f"({n_neg} positive, {n_neg} negative)"
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_image(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img

    def __getitem__(self, idx: int):
        path1, path2, label = self.pairs[idx]
        img1 = self._load_image(path1)
        img2 = self._load_image(path2)
        return img1, img2, torch.tensor(label, dtype=torch.float32)


# ─── Training Loop ────────────────────────────────────────────────────────────
def train_epoch(
    model: SiameseNetwork,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: ContrastiveLoss,
    device: torch.device,
) -> float:
    """Run one training epoch. Returns average loss."""
    model.train()
    total_loss = 0.0

    for batch_idx, (img1, img2, label) in enumerate(loader):
        img1 = img1.to(device)
        img2 = img2.to(device)
        label = label.to(device)

        optimizer.zero_grad()
        embed1, embed2 = model(img1, img2)
        loss = criterion(embed1, embed2, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % 10 == 0:
            logger.info(
                f"  Batch {batch_idx+1}/{len(loader)} | Loss: {loss.item():.4f}"
            )

    return total_loss / len(loader)


@torch.no_grad()
def validate_epoch(
    model: SiameseNetwork,
    loader: DataLoader,
    criterion: ContrastiveLoss,
    device: torch.device,
) -> float:
    """Run validation. Returns average loss."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for img1, img2, label in loader:
        img1, img2, label = img1.to(device), img2.to(device), label.to(device)
        embed1, embed2 = model(img1, img2)
        loss = criterion(embed1, embed2, label)
        total_loss += loss.item()

        # Accuracy: distance < 0.5*margin → predict similar
        dist = torch.nn.functional.pairwise_distance(embed1, embed2)
        predicted = (dist > MARGIN * 0.5).float()
        correct += (predicted == label).sum().item()
        total += label.size(0)

    accuracy = 100.0 * correct / total if total > 0 else 0.0
    avg_loss = total_loss / len(loader)
    logger.info(f"  Val Loss: {avg_loss:.4f} | Val Accuracy: {accuracy:.1f}%")
    return avg_loss


def train():
    """Main training function."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")

    # ── Dataset & Loaders ──────────────────────────────────────────────────
    full_dataset = SiamesePairDataset(
        data_dir=TRAIN_DATA_DIR,
        transform=TRAIN_TRANSFORM,
        pairs_per_class=PAIRS_PER_CLASS,
    )

    # 80/20 train/val split
    val_size = max(1, int(0.2 * len(full_dataset)))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    # ── Model ──────────────────────────────────────────────────────────────
    model = SiameseNetwork(embedding_dim=EMBEDDING_DIM, pretrained=True)
    model.to(device)

    # ── Optimizer & Scheduler ──────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )
    criterion = ContrastiveLoss(margin=MARGIN)

    # ── Training ───────────────────────────────────────────────────────────
    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        logger.info(f"\nEpoch {epoch}/{EPOCHS}")
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate_epoch(model, val_loader, criterion, device)
        scheduler.step()

        logger.info(
            f"Epoch {epoch}: Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f}"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            logger.info(f"  ✓ Best model saved → {CHECKPOINT_PATH}")

    logger.info(f"\nTraining complete! Best val loss: {best_val_loss:.4f}")
    logger.info(f"Model saved at: {CHECKPOINT_PATH}")
    logger.info(
        "NEXT STEP: Restart the FastAPI server to reload the new model. "
        "Then re-generate embeddings for all templates via the API."
    )


if __name__ == "__main__":
    train()