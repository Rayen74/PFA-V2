"""Sous-module OCR indépendant basé sur RapidOCR."""

from .rapidocr_engine import OCRElement, OCRResult, RapidOCREngine

__all__ = [
    "OCRElement",
    "OCRResult",
    "RapidOCREngine",
]
