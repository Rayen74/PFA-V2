"""Tests unitaires de validation des paramètres et de gestion des erreurs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from mss.exception import ScreenShotError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from perception.capture import (
    CaptureError,
    InvalidMonitorError,
    InvalidRegionError,
    MSSCaptureProvider,
)


class _ErrorMSS:
    """Double de test déclenchant une ScreenShotError lors de la capture."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.monitors = [
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
        ]

    def __enter__(self) -> _ErrorMSS:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    def grab(self, monitor: dict[str, int]):
        raise self._exc


@pytest.mark.parametrize("bad_index", [-1, 2, 99])
def test_invalid_monitor_index_raises_explicit_error(bad_index: int) -> None:
    """Vérifie C07 : un index de moniteur hors plage est rejeté."""
    provider = MSSCaptureProvider(mss_factory=lambda: _ErrorMSS(RuntimeError("unused")))
    with pytest.raises(InvalidMonitorError, match="Index de moniteur invalide"):
        provider.capture_monitor(bad_index)


@pytest.mark.parametrize("bad_index", [True, False, "1", 1.5, None])
def test_non_integer_monitor_index_raises_explicit_error(bad_index) -> None:
    provider = MSSCaptureProvider(mss_factory=lambda: _ErrorMSS(RuntimeError("unused")))
    with pytest.raises(InvalidMonitorError, match="doit être un entier"):
        provider.capture_monitor(bad_index)


@pytest.mark.parametrize(
    ("width", "height"),
    [(0, 100), (100, 0), (-10, 100), (100, -10), (0, 0), (-5, -5)],
)
def test_invalid_region_dimensions_are_rejected(width: int, height: int) -> None:
    """Vérifie C12 : une région de dimensions nulles ou négatives est rejetée."""
    provider = MSSCaptureProvider(mss_factory=lambda: _ErrorMSS(RuntimeError("unused")))
    with pytest.raises(InvalidRegionError, match="strictement positives"):
        provider.capture_region(left=0, top=0, width=width, height=height)


@pytest.mark.parametrize(
    ("left", "top", "width", "height"),
    [
        (True, 0, 100, 100),
        (0, 1.5, 100, 100),
        ("0", 0, 100, 100),
        (0, 0, 100.0, 100),
        (0, 0, 100, False),
    ],
)
def test_non_integer_region_params_are_rejected(left, top, width, height) -> None:
    provider = MSSCaptureProvider(mss_factory=lambda: _ErrorMSS(RuntimeError("unused")))
    with pytest.raises(InvalidRegionError, match="doit être un entier"):
        provider.capture_region(left=left, top=top, width=width, height=height)


def test_screenshot_error_is_wrapped_in_capture_error() -> None:
    """Vérifie C13 : une ScreenShotError MSS est transformée en CaptureError explicite."""
    provider = MSSCaptureProvider(
        mss_factory=lambda: _ErrorMSS(ScreenShotError("GDI BitBlt failed"))
    )
    with pytest.raises(CaptureError, match="Échec de la capture MSS"):
        provider.capture_monitor(1)


def test_region_screenshot_error_is_wrapped_in_capture_error() -> None:
    provider = MSSCaptureProvider(
        mss_factory=lambda: _ErrorMSS(ScreenShotError("Region grab failed"))
    )
    with pytest.raises(CaptureError, match="Échec de la capture MSS"):
        provider.capture_region(0, 0, 100, 100)


def test_real_invalid_monitor_index_raises() -> None:
    provider = MSSCaptureProvider()
    monitors = provider.list_monitors()
    with pytest.raises(InvalidMonitorError):
        provider.capture_monitor(len(monitors) + 5)
