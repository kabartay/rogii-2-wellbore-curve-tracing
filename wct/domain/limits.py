"""Submission limits of the competition and how a well's prediction is brought within them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from wct.domain.curves import Curve
from wct.domain.errors import SubmissionError


@dataclass(frozen=True)
class SubmissionLimits:
    """Per-well limits from the Evaluation page (a submission breaking one is rejected).

    Attributes:
        max_curves: Curves per well.
        max_points: Points per well, over all curves.
        max_coord: Largest absolute coordinate.
        max_piece_length: Largest length of one piece, in pixels (the metric checks every part of a curve).
    """

    max_curves: int = 300
    max_points: int = 5_000_000
    max_coord: float = 1_000_000.0
    max_piece_length: float = 2_000_000.0

    def fit(self, curves: Sequence[Curve], well_id: str) -> list[Curve]:
        """Keeps the longest ``max_curves`` curves (in their original order) and checks the other limits.

        Dropping the shortest curves is the remedy the hosts recommend for too many curves; the other limits
        cannot be met by a well-formed tracer, so breaking them is an error.

        Args:
            curves: The traced curves of one well.
            well_id: Names the well in error messages.

        Returns:
            The curves to submit.

        Raises:
            SubmissionError: If the kept curves break the point, coordinate or length limit.
        """
        kept = list(curves)
        if len(kept) > self.max_curves:
            order = sorted(range(len(kept)), key=lambda i: -kept[i].length)
            keep = set(order[: self.max_curves])
            kept = [c for i, c in enumerate(kept) if i in keep]
        points = sum(c.n_points for c in kept)
        if points > self.max_points:
            raise SubmissionError(f"well {well_id}: {points} points, the limit is {self.max_points}")
        for k, c in enumerate(kept):
            if c.max_abs_coordinate > self.max_coord:
                raise SubmissionError(f"well {well_id} curve {k}: coordinate beyond {self.max_coord:g}")
            if c.longest_piece > self.max_piece_length:
                raise SubmissionError(f"well {well_id} curve {k}: a piece is longer than {self.max_piece_length:g} px")
        return kept
