
"""
Document Preprocessor Package

Exposes the DocumentPreprocessor class and the PreprocessResult dataclass.
Import from here to avoid coupling to internal module layout.
"""

from src.backend.services.document_preprocessor.preprocessor import (
    DocumentPreprocessor,
    PreprocessResult,
)

__all__ = ["DocumentPreprocessor", "PreprocessResult"]