"""Script de démonstration et de test manuel du module de capture d'écran (Jour 2)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Permet l'exécution directe via `python main.py` sans installation en mode editable.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from perception.capture import CaptureError, MSSCaptureProvider, Screenshot


def _print_screenshot_info(label: str, shot: Screenshot, saved_path: Path) -> None:
    """Affiche les métadonnées d'une capture enregistrée."""
    meta = shot.to_metadata()
    print(f"[{label}]")
    print(f"  Fichier       : {saved_path}")
    print(f"  Dimensions    : {meta['width']}x{meta['height']}")
    print(f"  Origine       : left={meta['left']}, top={meta['top']}")
    print(f"  Moniteur      : {meta['monitor_index']}")
    print(f"  Format couleur: {meta['color_format']}")


def parse_args() -> argparse.Namespace:
    """Analyse les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Module autonome de capture d'écran Windows (MSS)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Répertoire de sortie pour les captures PNG (défaut : outputs/).",
    )
    parser.add_argument(
        "--monitor",
        type=int,
        default=None,
        help="Capturer un écran spécifique selon son index MSS (0 = bureau virtuel).",
    )
    parser.add_argument(
        "--virtual-desktop",
        action="store_true",
        help="Capturer le bureau virtuel complet (index MSS 0).",
    )
    parser.add_argument(
        "--region",
        type=int,
        nargs=4,
        metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"),
        default=None,
        help="Capturer une région rectangulaire dans le bureau virtuel.",
    )
    parser.add_argument(
        "--list-monitors",
        action="store_true",
        help="Afficher uniquement la liste des écrans détectés.",
    )
    return parser.parse_args()


def main() -> int:
    """Point d'entrée principal."""
    args = parse_args()
    provider = MSSCaptureProvider()

    try:
        monitors = provider.list_monitors()
        print("Écrans détectés (convention MSS) :")
        for mon in monitors:
            role = "bureau virtuel" if mon.index == 0 else f"écran physique {mon.index}"
            print(
                f"  Index {mon.index} ({role}) : "
                f"{mon.width}x{mon.height} à (left={mon.left}, top={mon.top})"
            )

        if args.list_monitors:
            return 0

        print("Capture dans 2 secondes...")
        time.sleep(2)

        output_dir: Path = args.output_dir
        any_explicit_action = (
            args.monitor is not None or args.virtual_desktop or args.region is not None
        )

        if not any_explicit_action:
            primary = provider.capture_monitor(1)
            primary_path = primary.save(output_dir / "monitor_1.png")
            _print_screenshot_info("Écran principal (index 1)", primary, primary_path)

            virtual = provider.capture_virtual_desktop()
            virtual_path = virtual.save(output_dir / "virtual_desktop.png")
            _print_screenshot_info("Bureau virtuel (index 0)", virtual, virtual_path)

            region_w = min(640, primary.width)
            region_h = min(360, primary.height)
            region_left = primary.left + (primary.width - region_w) // 2
            region_top = primary.top + (primary.height - region_h) // 2
            region = provider.capture_region(
                left=region_left,
                top=region_top,
                width=region_w,
                height=region_h,
            )
            region_path = region.save(output_dir / "region_sample.png")
            _print_screenshot_info("Région de démonstration", region, region_path)
            return 0

        if args.monitor is not None:
            shot = provider.capture_monitor(args.monitor)
            saved = shot.save(output_dir / f"monitor_{args.monitor}.png")
            _print_screenshot_info(f"Moniteur {args.monitor}", shot, saved)

        if args.virtual_desktop:
            shot = provider.capture_virtual_desktop()
            saved = shot.save(output_dir / "virtual_desktop.png")
            _print_screenshot_info("Bureau virtuel (index 0)", shot, saved)

        if args.region is not None:
            left, top, width, height = args.region
            shot = provider.capture_region(left=left, top=top, width=width, height=height)
            saved = shot.save(output_dir / f"region_{left}_{top}_{width}x{height}.png")
            _print_screenshot_info("Région", shot, saved)

        return 0
    except CaptureError as exc:
        print(f"Erreur de capture : {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
