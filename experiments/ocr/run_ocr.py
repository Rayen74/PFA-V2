"""Script d'expérimentation RapidOCR sur une capture MSS (Jour 3)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from perception.ocr import RapidOCREngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exécute RapidOCR sur une image.")
    parser.add_argument(
        "--image",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "monitor_1.png",
        help="Chemin de l'image d'entrée (défaut : outputs/monitor_1.png).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "ocr",
        help="Répertoire de sortie (défaut : outputs/ocr).",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=2,
        help="Nombre d'inférences pour mesurer la latence (première vs suivantes).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    engine = RapidOCREngine()
    print(f"Temps d'initialisation RapidOCR : {engine.init_time:.4f} s")

    result = None
    latencies: list[float] = []
    for i in range(max(1, args.repeat)):
        result = engine.recognize(args.image)
        if result.processing_time is not None:
            latencies.append(result.processing_time)
            print(f"Inférence #{i + 1} : {result.processing_time:.4f} s ({len(result.elements)} éléments)")

    assert result is not None
    json_path = result.save_json(args.output_dir / "results.json")
    annotated_path = engine.annotate(args.image, result, args.output_dir / "annotated.png")

    print(f"JSON enregistré      : {json_path}")
    print(f"Image annotée        : {annotated_path}")
    print(f"Éléments détectés    : {len(result.elements)}")
    if len(latencies) > 1:
        warm_avg = sum(latencies[1:]) / len(latencies[1:])
        print(f"Latence moyenne (warm): {warm_avg:.4f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
