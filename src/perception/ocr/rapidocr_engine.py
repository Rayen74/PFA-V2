"""Moteur OCR autonome basé sur RapidOCR (ONNX Runtime CPU)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


class OCRError(Exception):
    """Erreur survenue lors de l'initialisation ou de l'inférence OCR."""


@dataclass(frozen=True)
class OCRElement:
    """Élément textuel détecté par le moteur OCR."""

    id: str
    text: str
    bbox: list[int]
    confidence: float
    polygon: list[list[int]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "text": self.text,
            "bbox": self.bbox,
            "confidence": round(self.confidence, 4),
        }
        if self.polygon:
            data["polygon"] = self.polygon
        return data


@dataclass(frozen=True)
class OCRResult:
    """Résultat normalisé d'une passe OCR."""

    engine: str
    image_size: dict[str, int]
    elements: list[OCRElement]
    processing_time: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "image_size": self.image_size,
            "elements": [elem.to_dict() for elem in self.elements],
            "processing_time": (
                round(self.processing_time, 4)
                if self.processing_time is not None
                else None
            ),
        }

    def save_json(self, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path


def _load_rgb_image(image_or_path: Image.Image | str | Path) -> Image.Image:
    """Charge et valide une image PIL RGB."""
    if isinstance(image_or_path, Image.Image):
        if image_or_path.width <= 0 or image_or_path.height <= 0:
            raise OCRError("L'image fournie a des dimensions invalides.")
        return image_or_path.convert("RGB")

    if isinstance(image_or_path, (str, Path)):
        path = Path(image_or_path)
        if not path.exists():
            raise OCRError(f"Fichier image introuvable : {path}")
        try:
            with Image.open(path) as img:
                return img.convert("RGB")
        except Exception as exc:
            raise OCRError(f"Impossible d'ouvrir l'image {path} : {exc}") from exc

    raise OCRError(
        f"Entrée invalide pour RapidOCREngine : attendu PIL.Image ou chemin, reçu {type(image_or_path).__name__}"
    )


def _polygon_to_bbox(points: list[list[float]]) -> tuple[list[int], list[list[int]]]:
    """Convertit un polygone 4 points en bbox rectangulaire [x1, y1, x2, y2]."""
    poly_int = [[int(round(p[0])), int(round(p[1]))] for p in points]
    xs = [p[0] for p in poly_int]
    ys = [p[1] for p in poly_int]
    bbox = [min(xs), min(ys), max(xs), max(ys)]
    return bbox, poly_int


class RapidOCREngine:
    """Interface normalisée autour de RapidOCR (version 3.x compatible)."""

    def __init__(self, engine: Any | None = None) -> None:
        self.init_time: float | None = None
        if engine is not None:
            self._engine = engine
            self.init_time = 0.0
        else:
            start = time.perf_counter()
            try:
                from rapidocr import RapidOCR  # type: ignore

                self._engine = RapidOCR()
            except Exception as exc:
                raise OCRError(f"Impossible d'initialiser RapidOCR : {exc}") from exc
            self.init_time = time.perf_counter() - start

    def _parse_output(self, raw_output: Any) -> list[OCRElement]:
        """Extrait les éléments normalisés depuis le retour de RapidOCR."""
        elements: list[OCRElement] = []

        # API RapidOCR 3.x : objet avec attributs boxes, txts, scores
        if hasattr(raw_output, "boxes") and hasattr(raw_output, "txts"):
            boxes = raw_output.boxes
            txts = raw_output.txts
            scores = getattr(raw_output, "scores", None)
            if boxes is None or txts is None or len(txts) == 0:
                return elements
            for idx, (box, text) in enumerate(zip(boxes, txts), start=1):
                pts = box.tolist() if hasattr(box, "tolist") else list(box)
                bbox, poly = _polygon_to_bbox(pts)
                score = float(scores[idx - 1]) if scores is not None else 0.0
                elements.append(
                    OCRElement(
                        id=f"text_{idx:03d}",
                        text=str(text),
                        bbox=bbox,
                        confidence=score,
                        polygon=poly,
                    )
                )
            return elements

        # Compatibilité API historique : tuple (liste_resultats, temps)
        if isinstance(raw_output, tuple):
            items = raw_output[0]
            if not items:
                return elements
            for idx, item in enumerate(items, start=1):
                pts, text, score = item[0], item[1], float(item[2])
                bbox, poly = _polygon_to_bbox(pts)
                elements.append(
                    OCRElement(
                        id=f"text_{idx:03d}",
                        text=str(text),
                        bbox=bbox,
                        confidence=score,
                        polygon=poly,
                    )
                )
            return elements

        return elements

    def recognize(self, image_or_path: Image.Image | str | Path) -> OCRResult:
        """Exécute l'OCR sur une image PIL RGB ou un chemin de fichier."""
        image = _load_rgb_image(image_or_path)
        img_array = np.array(image)

        start = time.perf_counter()
        try:
            raw_output = self._engine(img_array)
        except Exception as exc:
            raise OCRError(f"Échec de l'inférence RapidOCR : {exc}") from exc
        elapsed = time.perf_counter() - start

        elements = self._parse_output(raw_output)
        return OCRResult(
            engine="RapidOCR",
            image_size={"width": image.width, "height": image.height},
            elements=elements,
            processing_time=elapsed,
        )

    @staticmethod
    def annotate(
        image_or_path: Image.Image | str | Path,
        result: OCRResult,
        output_path: str | Path,
    ) -> Path:
        """Dessine les boîtes englobantes, textes et scores sur l'image."""
        image = _load_rgb_image(image_or_path).copy()
        draw = ImageDraw.Draw(image)

        for elem in result.elements:
            x1, y1, x2, y2 = elem.bbox
            draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 0), width=2)
            label = f"{elem.text} ({elem.confidence:.2f})"
            text_y = max(0, y1 - 14)
            draw.text((x1, text_y), label, fill=(255, 0, 0))

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, format="PNG")
        return path
