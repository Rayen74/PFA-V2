"""Interfaces abstraites, structures de données et exceptions pour la capture d'écran."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image


class CaptureError(Exception):
    """Erreur générale survenue lors d'une opération de capture d'écran."""


class InvalidMonitorError(CaptureError):
    """Index de moniteur invalide ou inexistant."""


class InvalidRegionError(CaptureError):
    """Paramètres de région rectangulaire invalides."""


@dataclass(frozen=True)
class MonitorInfo:
    """Description géométrique d'un écran dans le référentiel du bureau virtuel."""

    index: int
    left: int
    top: int
    width: int
    height: int

    def to_dict(self) -> dict[str, int]:
        """Retourne les informations du moniteur sous forme de dictionnaire."""
        return {
            "index": self.index,
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True)
class Screenshot:
    """Structure standardisée représentant une capture d'écran et ses métadonnées."""

    image: Image.Image
    width: int
    height: int
    left: int
    top: int
    monitor_index: int | None = None
    color_format: str = "RGB"

    def save(self, output_path: str | Path) -> Path:
        """Enregistre l'image au format PNG et retourne le chemin du fichier écrit.

        Crée les répertoires parents si nécessaire.
        """
        path = Path(output_path)
        if path.suffix.lower() != ".png":
            path = path.with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(path, format="PNG")
        return path

    def to_metadata(self) -> dict[str, Any]:
        """Retourne les métadonnées de la capture sans l'objet image binaire."""
        return {
            "width": self.width,
            "height": self.height,
            "left": self.left,
            "top": self.top,
            "monitor_index": self.monitor_index,
            "color_format": self.color_format,
        }


class ScreenshotProvider(ABC):
    """Interface abstraite commune à tous les fournisseurs de capture (MSS, DXcam, etc.)."""

    @abstractmethod
    def list_monitors(self) -> list[MonitorInfo]:
        """Retourne la liste des écrans disponibles (index 0 = bureau virtuel complet)."""

    @abstractmethod
    def capture_monitor(self, monitor_index: int = 1) -> Screenshot:
        """Capture un écran physique spécifique ou le bureau virtuel (index 0)."""

    @abstractmethod
    def capture_virtual_desktop(self) -> Screenshot:
        """Capture l'ensemble du bureau virtuel."""

    @abstractmethod
    def capture_region(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
    ) -> Screenshot:
        """Capture une région rectangulaire définie dans le bureau virtuel."""
