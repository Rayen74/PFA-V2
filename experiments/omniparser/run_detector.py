"""Script d'expérimentation OmniParser V2 icon_detect_v3 (YOLOv9-E).

Utilise directement la classe officielle `YOLOv9Detector` de `util/yolov9.py`
dans un environnement isolé (`.venv-omniparser`), sans importer `util/utils.py`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def _load_yolov9_detector_class(omniparser_repo: Path) -> Any:
    """Importe dynamiquement `YOLOv9Detector` depuis `<repo>/util/yolov9.py`."""
    yolov9_path = omniparser_repo / "util" / "yolov9.py"
    if not yolov9_path.exists():
        raise FileNotFoundError(
            f"Fichier officiel introuvable : {yolov9_path}. "
            "Spécifiez --omniparser-repo ou la variable OMNIPARSER_REPO."
        )

    repo_str = str(omniparser_repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    spec = importlib.util.spec_from_file_location("omniparser_yolov9", yolov9_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Impossible de charger le module depuis {yolov9_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.YOLOv9Detector


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    sorted_vals = sorted(values)
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def extract_elements(
    results: Any,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    """Extrait et valide les détections depuis le retour de YOLOv9Detector.predict()."""
    elements: list[dict[str, Any]] = []
    if not results:
        return elements

    detections = results[0].boxes
    boxes = detections.xyxy.detach().cpu().tolist()
    scores = detections.conf.detach().cpu().tolist()

    for idx, (box, score) in enumerate(zip(boxes, scores), start=1):
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        x1 = max(0, min(x1, image_width))
        y1 = max(0, min(y1, image_height))
        x2 = max(0, min(x2, image_width))
        y2 = max(0, min(y2, image_height))
        if x2 <= x1 or y2 <= y1:
            continue
        conf = max(0.0, min(1.0, float(score)))
        elements.append(
            {
                "id": f"region_{idx:03d}",
                "type": "interactive_region_candidate",
                "bbox": [x1, y1, x2, y2],
                "confidence": round(conf, 4),
            }
        )
    return elements


def annotate_detections(
    image: Image.Image,
    elements: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Dessine les boîtes et scores des régions interactives détectées."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)

    for elem in elements:
        x1, y1, x2, y2 = elem["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline=(0, 120, 255), width=2)
        label = f"{elem['id']} ({elem['confidence']:.2f})"
        text_y = max(0, y1 - 14)
        draw.text((x1, text_y), label, fill=(255, 165, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(output_path, format="PNG")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exécute OmniParser V2 icon_detect_v3 sur une image."
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Chemin vers la capture MSS (PNG).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Chemin vers le poids local icon_detect_v3/model.pt.",
    )
    parser.add_argument(
        "--omniparser-repo",
        type=Path,
        default=Path(os.environ.get("OMNIPARSER_REPO", "..\\OmniParser")),
        help="Chemin vers le dépôt officiel microsoft/OmniParser.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "omniparser",
        help="Répertoire de sortie (défaut : outputs/omniparser).",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.25,
        help="Seuil de confiance minimal (défaut : 0.25).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=640,
        help="Résolution d'inférence (ex: 640 ou 1024).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Périphérique d'exécution (défaut : auto).",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=5,
        help="Nombre total d'inférences pour mesurer froid + chaud (défaut : 5).",
    )
    return parser.parse_args()


def _sync_cuda(torch_mod: Any, device: str) -> None:
    if device == "cuda" and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()


def main() -> int:
    args = parse_args()
    if not args.image.exists():
        raise FileNotFoundError(f"Image introuvable : {args.image}")
    if not args.model_path.exists():
        raise FileNotFoundError(f"Poids introuvable : {args.model_path}")

    import torch  # type: ignore

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA demandé (--device cuda) mais indisponible.")

    if not hasattr(torch.jit, "load"):
        from torch.jit._serialization import load as _jit_load  # type: ignore

        torch.jit.load = _jit_load  # type: ignore[attr-defined]

    if not hasattr(torch.jit, "load"):
        from torch.jit._serialization import load as _jit_load  # type: ignore

        torch.jit.load = _jit_load  # type: ignore[attr-defined]

    YOLOv9Detector = _load_yolov9_detector_class(args.omniparser_repo)

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_init_start = time.perf_counter()
    detector = YOLOv9Detector(model_path=str(args.model_path), device=device)
    _sync_cuda(torch, device)
    init_time = time.perf_counter() - t_init_start

    with Image.open(args.image) as img_raw:
        image = img_raw.convert("RGB")

    latencies: list[float] = []
    results = None
    runs = max(1, args.repeat)
    for _ in range(runs):
        _sync_cuda(torch, device)
        t_inf_start = time.perf_counter()
        results = detector.predict(
            source=image,
            conf=args.confidence_threshold,
            imgsz=args.image_size,
        )
        _sync_cuda(torch, device)
        latencies.append(time.perf_counter() - t_inf_start)

    elements = extract_elements(results, image.width, image.height)

    cold_time = latencies[0]
    warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
    median_warm = _percentile(warm_latencies, 50)
    p95_warm = _percentile(warm_latencies, 95)

    gpu_allocated_mb: float | None = None
    gpu_reserved_mb: float | None = None
    if device == "cuda":
        gpu_allocated_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        gpu_reserved_mb = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2)

    metrics = {
        "device": device,
        "initialization_time_seconds": round(init_time, 4),
        "first_inference_seconds": round(cold_time, 4),
        "inference_time_seconds": round(cold_time, 4),
        "warm_runs": len(warm_latencies),
        "warm_median_seconds": round(median_warm, 4) if median_warm is not None else None,
        "warm_p95_seconds": round(p95_warm, 4) if p95_warm is not None else None,
        "all_latencies_seconds": [round(t, 4) for t in latencies],
        "total_detections": len(elements),
        "gpu_max_allocated_mb": gpu_allocated_mb,
        "gpu_max_reserved_mb": gpu_reserved_mb,
    }

    payload = {
        "image": {
            "filename": args.image.name,
            "width": image.width,
            "height": image.height,
        },
        "detector": {
            "name": "OmniParser icon_detect_v3",
            "model": str(args.model_path.name),
            "input_size": args.image_size,
            "confidence_threshold": args.confidence_threshold,
        },
        "metrics": metrics,
        "elements": elements,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "results.json"
    metrics_path = args.output_dir / "metrics.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    annotated_path = annotate_detections(image, elements, args.output_dir / "annotated.png")

    print(f"Device               : {device}")
    print(f"Image size (input)   : {args.image_size}")
    print(f"Init time            : {init_time:.4f} s")
    print(f"First inference      : {cold_time:.4f} s")
    print(f"Warm median / P95    : {metrics['warm_median_seconds']} s / {metrics['warm_p95_seconds']} s")
    print(f"GPU alloc / reserved : {gpu_allocated_mb} MiB / {gpu_reserved_mb} MiB")
    print(f"Regions detected     : {len(elements)}")
    print(f"JSON enregistré      : {json_path}")
    print(f"Metrics enregistré   : {metrics_path}")
    print(f"Image annotée        : {annotated_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
