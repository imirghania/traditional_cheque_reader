"""
BankService: Manages bank entities and their file-system directories.

Bank-based organization:
    data/templates/
        HSBC/
            cheque_001.jpg
            cheque_002.jpg
        Barclays/
            cheque_001.jpg
        NatWest/
            cheque_001.jpg

Each bank gets its own directory under TEMPLATES_DIR.
Directory name is sanitized from the bank name.
"""

import logging
import re
import shutil
from pathlib import Path
from typing import Optional

from beanie import PydanticObjectId

from src.backend.core.config import upload_settings
from src.backend.models.cheque_template import Bank

logger = logging.getLogger(__name__)


def _sanitize_dirname(name: str) -> str:
    """
    Convert a bank name into a safe directory name.
    Removes/replaces characters that are invalid in file paths.

    Examples:
        "HSBC Bank" → "HSBC_Bank"
        "Barclays UK/IE" → "Barclays_UK_IE"
    """
    sanitized = re.sub(r"[^\w\s\-]", "", name)       # Remove special chars
    sanitized = re.sub(r"[\s]+", "_", sanitized.strip())  # Spaces → underscores
    return sanitized or "UnknownBank"


class BankService:
    """Service for bank document management and directory lifecycle."""

    # ─── Bank CRUD ────────────────────────────────────────────────────────────

    async def create_bank(self, name: str) -> Bank:
        """
        Create a new bank record and its image directory.

        Args:
            name: Human-readable bank name (e.g. "HSBC", "Barclays")
        Returns:
            Created Bank document
        Raises:
            ValueError: If a bank with this name already exists
        """
        # Check for duplicates (case-insensitive)
        existing = await Bank.find_one(
            Bank.name == name
        )
        if existing:
            raise ValueError(f"Bank '{name}' already exists (id={existing.id})")

        # Create directory
        directory = self._bank_directory(name)
        directory.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created bank directory: {directory}")

        bank = Bank(name=name, directory=str(directory))
        await bank.insert()
        logger.info(f"Bank created: '{name}' (id={bank.id})")
        return bank

    async def get_bank(self, bank_id: str) -> Optional[Bank]:
        """Fetch a bank by ID."""
        return await Bank.get(PydanticObjectId(bank_id))

    async def get_bank_by_name(self, name: str) -> Optional[Bank]:
        """Fetch a bank by exact name."""
        return await Bank.find_one(Bank.name == name)

    async def list_banks(self) -> list[Bank]:
        """Return all banks, sorted by name."""
        return await Bank.find_all().sort(+Bank.name).to_list()

    async def delete_bank(
        self, bank_id: str, delete_files: bool = False
    ) -> bool:
        """
        Delete a bank record. Optionally removes the directory.

        Args:
            bank_id: MongoDB ObjectId string
            delete_files: If True, deletes the bank's image directory from disk
        Returns:
            True if deleted, False if not found
        """
        bank = await Bank.get(PydanticObjectId(bank_id))
        if not bank:
            return False

        if delete_files:
            directory = Path(bank.directory)
            if directory.exists():
                shutil.rmtree(directory)
                logger.info(f"Deleted bank directory: {directory}")

        await bank.delete()
        logger.info(f"Bank deleted: '{bank.name}' (id={bank_id})")
        return True

    # ─── Directory Utilities ──────────────────────────────────────────────────

    def _bank_directory(self, bank_name: str) -> Path:
        """Return the Path for a bank's image directory."""
        safe_name = _sanitize_dirname(bank_name)
        return Path(upload_settings.TEMPLATES_DIR) / safe_name

    def get_bank_images(self, bank: Bank) -> list[str]:
        """
        List all image filenames inside a bank's directory.

        Returns:
            List of filenames (not full paths), sorted alphabetically
        """
        directory = Path(bank.directory)
        if not directory.exists():
            logger.warning(f"Bank directory missing: {directory}")
            return []

        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
        images = sorted(
            p.name for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )
        return images

    def get_image_path(self, bank: Bank, filename: str) -> Path:
        """Return the full Path to a specific image in a bank's directory."""
        return Path(bank.directory) / filename

    def ensure_bank_directory(self, bank: Bank) -> Path:
        """Ensure the bank's directory exists (recreate if deleted)."""
        directory = Path(bank.directory)
        directory.mkdir(parents=True, exist_ok=True)
        return directory