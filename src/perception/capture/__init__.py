"""Sous-module de capture d'écran autonome et extensible."""

from .base import (
    CaptureError,
    InvalidMonitorError,
    InvalidRegionError,
    MonitorInfo,
    Screenshot,
    ScreenshotProvider,
)
from .mss_capture import MSSCaptureProvider, bgra_to_rgb_image

__all__ = [
    "CaptureError",
    "InvalidMonitorError",
    "InvalidRegionError",
    "MonitorInfo",
    "MSSCaptureProvider",
    "Screenshot",
    "ScreenshotProvider",
    "bgra_to_rgb_image",
]
