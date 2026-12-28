"""Implémentation du fournisseur de capture d'écran basée sur MSS (Windows)."""

from __future__ import annotations

from typing import Callable

import mss
from mss.exception import ScreenShotError
from PIL import Image

from .base import (
    CaptureError,
    InvalidMonitorError,
    InvalidRegionError,
    MonitorInfo,
    Screenshot,
    ScreenshotProvider,
)


def bgra_to_rgb_image(size: tuple[int, int], bgra_bytes: bytes) -> Image.Image:
    """Convertit un tampon brut BGRA (ordre Windows/MSS) en image PIL RGB.

    Utilise le décodeur brut ``BGRX`` de Pillow afin d'échanger correctement
    les canaux bleu et rouge tout en ignorant le canal alpha.
    """
    return Image.frombytes("RGB", size, bgra_bytes, "raw", "BGRX")


def _is_strict_int(value: object) -> bool:
    """Vérifie qu'une valeur est un entier et non un booléen."""
    return isinstance(value, int) and not isinstance(value, bool)


class MSSCaptureProvider(ScreenshotProvider):
    """Fournisseur de capture d'écran utilisant la bibliothèque open source MSS.

    Convention MSS :
    - Index 0 : bureau virtuel complet (tous les écrans combinés).
    - Index 1 : premier écran physique (généralement l'écran principal).
    - Index 2+ : autres écrans physiques.
    """

    def __init__(self, mss_factory: Callable[[], mss.base.MSSBase] = mss.MSS) -> None:
        """Initialise le fournisseur avec une fabrique MSS injectable pour les tests."""
        self._mss_factory = mss_factory

    def list_monitors(self) -> list[MonitorInfo]:
        """Liste tous les écrans détectés par MSS (index 0 inclus)."""
        try:
            with self._mss_factory() as sct:
                return [
                    MonitorInfo(
                        index=idx,
                        left=int(mon["left"]),
                        top=int(mon["top"]),
                        width=int(mon["width"]),
                        height=int(mon["height"]),
                    )
                    for idx, mon in enumerate(sct.monitors)
                ]
        except Exception as exc:
            raise CaptureError(f"Impossible de lister les écrans : {exc}") from exc

    def capture_monitor(self, monitor_index: int = 1) -> Screenshot:
        """Capture un écran selon son index MSS."""
        if not _is_strict_int(monitor_index):
            raise InvalidMonitorError(
                f"L'index de moniteur doit être un entier, reçu : {monitor_index!r}"
            )

        try:
            with self._mss_factory() as sct:
                monitors = sct.monitors
                if monitor_index < 0 or monitor_index >= len(monitors):
                    max_index = len(monitors) - 1
                    raise InvalidMonitorError(
                        f"Index de moniteur invalide : {monitor_index}. "
                        f"Plage valide : 0 à {max_index} "
                        f"(0 = bureau virtuel, 1..{max_index} = écrans physiques)."
                    )

                monitor = monitors[monitor_index]
                raw = sct.grab(monitor)
        except InvalidMonitorError:
            raise
        except ScreenShotError as exc:
            raise CaptureError(
                f"Échec de la capture MSS pour le moniteur {monitor_index} : {exc}"
            ) from exc
        except Exception as exc:
            raise CaptureError(
                f"Erreur inattendue lors de la capture du moniteur {monitor_index} : {exc}"
            ) from exc

        image = bgra_to_rgb_image(raw.size, raw.bgra)
        return Screenshot(
            image=image,
            width=image.width,
            height=image.height,
            left=int(monitor["left"]),
            top=int(monitor["top"]),
            monitor_index=monitor_index,
            color_format=image.mode,
        )

    def capture_virtual_desktop(self) -> Screenshot:
        """Capture le bureau virtuel complet (index MSS 0)."""
        return self.capture_monitor(monitor_index=0)

    def capture_region(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
    ) -> Screenshot:
        """Capture une région rectangulaire dans le référentiel du bureau virtuel.

        Remarque sur les coordonnées hors limites :
        MSS ne rejette pas systématiquement une région partiellement ou entièrement
        en dehors des bornes du bureau virtuel ; sous Windows (GDI BitBlt), les zones
        hors écran sont généralement remplies de noir ou peuvent provoquer une
        ``ScreenShotError`` selon la configuration du pilote. Les métadonnées ``left``
        et ``top`` conservent toujours les coordonnées demandées.
        """
        for name, value in (
            ("left", left),
            ("top", top),
            ("width", width),
            ("height", height),
        ):
            if not _is_strict_int(value):
                raise InvalidRegionError(
                    f"Le paramètre '{name}' doit être un entier, reçu : {value!r}"
                )

        if width <= 0 or height <= 0:
            raise InvalidRegionError(
                f"Les dimensions de la région doivent être strictement positives, "
                f"reçu : width={width}, height={height}."
            )

        region = {"left": left, "top": top, "width": width, "height": height}
        try:
            with self._mss_factory() as sct:
                raw = sct.grab(region)
        except ScreenShotError as exc:
            raise CaptureError(
                f"Échec de la capture MSS pour la région {region} : {exc}"
            ) from exc
        except Exception as exc:
            raise CaptureError(
                f"Erreur inattendue lors de la capture de la région {region} : {exc}"
            ) from exc

        image = bgra_to_rgb_image(raw.size, raw.bgra)
        return Screenshot(
            image=image,
            width=image.width,
            height=image.height,
            left=left,
            top=top,
            monitor_index=None,
            color_format=image.mode,
        )
