"""Tests unitaires pour l'utilitaire OmniParser run_detector (sans téléchargement de poids)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DETECTOR_SCRIPT = PROJECT_ROOT / "experiments" / "omniparser" / "run_detector.py"


def _load_detector_module():
    spec = importlib.util.spec_from_file_location("run_detector", DETECTOR_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_annotate_detections_creates_png(tmp_path: Path) -> None:
    mod = _load_detector_module()
    img = Image.new("RGB", (320, 240), color=(255, 255, 255))
    elements = [
        {
            "id": "region_001",
            "type": "interactive_region_candidate",
            "bbox": [10, 20, 120, 60],
            "confidence": 0.91,
        }
    ]
    out = mod.annotate_detections(img, elements, tmp_path / "annotated.png")
    assert out.exists()
    with Image.open(out) as reopened:
        assert reopened.format == "PNG"
        assert reopened.size == (320, 240)
