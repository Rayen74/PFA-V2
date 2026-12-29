"""Tests unitaires pour le moteur RapidOCREngine (parsing, JSON, annotation, erreurs)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from perception.ocr.rapidocr_engine import OCRError, RapidOCREngine


def test_parse_rapidocr_v3_output_and_json_export(tmp_path: Path) -> None:
    fake_output = SimpleNamespace(
        boxes=[
            [[10, 20], [110, 20], [110, 50], [10, 50]],
            [[120, 80], [250, 80], [250, 115], [120, 115]],
        ],
        txts=("Search", "Annuler"),
        scores=(0.9612, 0.9123),
    )
    engine = RapidOCREngine(engine=lambda img: fake_output)
    img = Image.new("RGB", (300, 200), color=(255, 255, 255))

    result = engine.recognize(img)
    assert result.engine == "RapidOCR"
    assert result.image_size == {"width": 300, "height": 200}
    assert len(result.elements) == 2
    assert result.elements[0].id == "text_001"
    assert result.elements[0].text == "Search"
    assert result.elements[0].bbox == [10, 20, 110, 50]
    assert result.elements[0].polygon == [[10, 20], [110, 20], [110, 50], [10, 50]]
    assert result.elements[1].text == "Annuler"

    json_path = result.save_json(tmp_path / "results.json")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["engine"] == "RapidOCR"
    assert loaded["image_size"] == {"width": 300, "height": 200}
    assert len(loaded["elements"]) == 2
    assert loaded["processing_time"] is not None

    annotated_path = engine.annotate(img, result, tmp_path / "annotated.png")
    assert annotated_path.exists()
    with Image.open(annotated_path) as reopened:
        assert reopened.format == "PNG"
        assert reopened.size == (300, 200)


def test_parse_empty_ocr_output() -> None:
    empty_output = SimpleNamespace(boxes=None, txts=None, scores=None)
    engine = RapidOCREngine(engine=lambda img: empty_output)
    img = Image.new("RGB", (100, 100), color=(240, 240, 240))
    result = engine.recognize(img)
    assert result.elements == []


def test_invalid_image_input_raises_ocr_error(tmp_path: Path) -> None:
    engine = RapidOCREngine(engine=lambda img: None)
    with pytest.raises(OCRError, match="introuvable"):
        engine.recognize(tmp_path / "does_not_exist.png")
    with pytest.raises(OCRError, match="Entrée invalide"):
        engine.recognize(12345)  # type: ignore[arg-type]


def test_inference_error_is_wrapped_in_ocr_error() -> None:
    def _boom(img):
        raise RuntimeError("ONNX failure")

    engine = RapidOCREngine(engine=_boom)
    img = Image.new("RGB", (50, 50), color=(255, 255, 255))
    with pytest.raises(OCRError, match="Échec de l'inférence RapidOCR"):
        engine.recognize(img)


def test_real_rapidocr_english_french_and_blank(tmp_path: Path) -> None:
    """Tests réels RapidOCR sur texte anglais, français et image vide."""
    pytest.importorskip("rapidocr")
    engine = RapidOCREngine()

    img = Image.new("RGB", (600, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "Search Settings", fill=(0, 0, 0))
    draw.text((20, 100), "Fichier Enregistrer", fill=(0, 0, 0))
    img_path = tmp_path / "text_sample.png"
    img.save(img_path, format="PNG")

    result = engine.recognize(img_path)
    joined = " ".join(e.text for e in result.elements)
    assert len(result.elements) >= 1
    assert any(tok in joined for tok in ("Search", "Settings", "Fichier", "Enregistrer"))

    blank = Image.new("RGB", (300, 150), color=(255, 255, 255))
    blank_res = engine.recognize(blank)
    assert len(blank_res.elements) == 0
