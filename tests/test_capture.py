"""Tests unitaires et d'intégration pour le module de capture MSS."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from perception.capture import (
    MSSCaptureProvider,
    Screenshot,
    ScreenshotProvider,
    bgra_to_rgb_image,
)


class _FakeMSS:
    """Double de test simulant un contexte MSS multi-écrans."""

    def __init__(self, monitors: list[dict[str, int]]) -> None:
        self.monitors = monitors
        self.last_grab_region: dict[str, int] | None = None

    def __enter__(self) -> _FakeMSS:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    def grab(self, monitor: dict[str, int]) -> SimpleNamespace:
        self.last_grab_region = dict(monitor)
        width = monitor["width"]
        height = monitor["height"]
        # Pixel BGRA constant : B=10, G=20, R=30, A=255 -> RGB (30, 20, 10)
        bgra = bytes([10, 20, 30, 255]) * (width * height)
        return SimpleNamespace(size=(width, height), bgra=bgra)


def test_provider_implements_abstract_interface() -> None:
    provider = MSSCaptureProvider()
    assert isinstance(provider, ScreenshotProvider)


def test_bgra_to_rgb_channel_order_is_exact() -> None:
    """Vérifie rigoureusement que les canaux R, G et B ne sont pas inversés (C11)."""
    # Format MSS = B, G, R, A
    pixels_bgra = bytes(
        [
            0, 0, 255, 255,    # Rouge pur  -> RGB (255, 0, 0)
            0, 255, 0, 255,    # Vert pur   -> RGB (0, 255, 0)
            255, 0, 0, 255,    # Bleu pur   -> RGB (0, 0, 255)
            255, 255, 255, 0,  # Blanc      -> RGB (255, 255, 255)
        ]
    )
    img = bgra_to_rgb_image((4, 1), pixels_bgra)
    assert img.mode == "RGB"
    assert img.size == (4, 1)
    assert img.getpixel((0, 0)) == (255, 0, 0)
    assert img.getpixel((1, 0)) == (0, 255, 0)
    assert img.getpixel((2, 0)) == (0, 0, 255)
    assert img.getpixel((3, 0)) == (255, 255, 255)


def test_mock_multi_monitor_and_virtual_desktop() -> None:
    """Simule un environnement multi-écrans pour vérifier les métadonnées."""
    fake_monitors = [
        {"left": -1920, "top": 0, "width": 3840, "height": 1080},
        {"left": 0, "top": 0, "width": 1920, "height": 1080},
        {"left": -1920, "top": 0, "width": 1920, "height": 1080},
    ]
    provider = MSSCaptureProvider(mss_factory=lambda: _FakeMSS(fake_monitors))

    listed = provider.list_monitors()
    assert len(listed) == 3
    assert listed[0].left == -1920
    assert listed[0].width == 3840

    virtual = provider.capture_virtual_desktop()
    assert virtual.monitor_index == 0
    assert virtual.width == 3840
    assert virtual.height == 1080
    assert virtual.left == -1920
    assert virtual.top == 0
    assert virtual.color_format == "RGB"
    assert virtual.image.getpixel((0, 0)) == (30, 20, 10)

    second = provider.capture_monitor(2)
    assert second.monitor_index == 2
    assert second.left == -1920
    assert second.top == 0
    assert second.width == 1920
    assert second.height == 1080


def test_mock_region_capture_preserves_coordinates_and_dimensions() -> None:
    fake_monitors = [{"left": 0, "top": 0, "width": 1920, "height": 1080}]
    provider = MSSCaptureProvider(mss_factory=lambda: _FakeMSS(fake_monitors))

    shot = provider.capture_region(left=120, top=80, width=300, height=200)
    assert isinstance(shot, Screenshot)
    assert shot.width == 300
    assert shot.height == 200
    assert shot.left == 120
    assert shot.top == 80
    assert shot.monitor_index is None
    assert shot.color_format == "RGB"
    assert shot.image.size == (300, 200)


def test_save_and_reopen_png(tmp_path: Path) -> None:
    """Vérifie l'enregistrement PNG et l'intégrité après réouverture (C02, C14)."""
    pixels_bgra = bytes([10, 100, 200, 255]) * (8 * 6)
    img = bgra_to_rgb_image((8, 6), pixels_bgra)
    shot = Screenshot(
        image=img,
        width=8,
        height=6,
        left=50,
        top=60,
        monitor_index=1,
        color_format="RGB",
    )

    out_path = shot.save(tmp_path / "nested" / "capture_test")
    assert out_path.exists()
    assert out_path.suffix == ".png"

    with Image.open(out_path) as reopened:
        assert reopened.format == "PNG"
        assert reopened.mode == "RGB"
        assert reopened.size == (8, 6)
        assert reopened.getpixel((0, 0)) == (200, 100, 10)


def test_real_windows_monitor_virtual_and_region_capture(tmp_path: Path) -> None:
    """Tests réels sur l'environnement Windows courant (C01-C06, C08-C10, C14)."""
    provider = MSSCaptureProvider()
    monitors = provider.list_monitors()
    assert len(monitors) >= 2  # Index 0 (bureau virtuel) + au moins 1 écran physique

    primary = provider.capture_monitor(1)
    assert primary.image.mode == "RGB"
    assert primary.color_format == "RGB"
    assert (primary.width, primary.height) == primary.image.size
    assert primary.width == monitors[1].width
    assert primary.height == monitors[1].height
    assert primary.left == monitors[1].left
    assert primary.top == monitors[1].top
    assert primary.monitor_index == 1

    virtual = provider.capture_virtual_desktop()
    assert virtual.monitor_index == 0
    assert virtual.image.mode == "RGB"
    assert (virtual.width, virtual.height) == virtual.image.size
    assert virtual.width == monitors[0].width
    assert virtual.height == monitors[0].height

    region_w = min(200, primary.width)
    region_h = min(150, primary.height)
    region_left = primary.left + 10
    region_top = primary.top + 20
    region = provider.capture_region(
        left=region_left,
        top=region_top,
        width=region_w,
        height=region_h,
    )
    assert region.image.mode == "RGB"
    assert (region.width, region.height) == (region_w, region_h)
    assert region.image.size == (region_w, region_h)
    assert region.left == region_left
    assert region.top == region_top
    assert region.monitor_index is None

    saved = region.save(tmp_path / "real_region.png")
    with Image.open(saved) as reopened:
        assert reopened.format == "PNG"
        assert reopened.mode == "RGB"
        assert reopened.size == (region_w, region_h)
