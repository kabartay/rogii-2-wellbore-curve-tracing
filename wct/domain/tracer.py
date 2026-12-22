"""The tracer interface: a curve-probability map and its scan in, curves out.

Implementations live in ``wct.tracing``; the application layer depends only on this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from wct.domain.curves import Curve
from wct.domain.scan import ScanKind
from wct.domain.types import ByteArray


class Tracer(ABC):
    """Turns a pixel map into separate curves."""

    @abstractmethod
    def trace(self, prob: ByteArray, image: ByteArray, kind: ScanKind = ScanKind.RGB) -> list[Curve]:
        """Traces the curves of one well.

        Args:
            prob: ``(H, W)`` curve probability scaled to 0..255.
            image: ``(H, W, 3)`` RGB scan of the same well.
            kind: How the scan was stored (palette and bilevel scans have unreliable or no colour).

        Returns:
            The curves, at most as many as the tracer's own cap.
        """
