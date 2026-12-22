"""Annotated wells from ``train_curves_bNN.csv`` and the named well sets built from them."""

from __future__ import annotations

import re
from collections.abc import Sequence

import pandas as pd

from wct.adapters.layout import DataLayout
from wct.application.ports import Annotations
from wct.domain.errors import ConfigurationError, DataNotFoundError
from wct.domain.well import SolutionRow

VALIDATION_BATCH = "b12"
VAL60_SIZE = 60
VAL60_SEED = 0
_BATCH = re.compile(r"^b(0[1-9]|1[0-2])$")


class CsvAnnotations(Annotations):
    """Well sets and annotation rows read from the batch csv files.

    Sets:
        ``bNN``: every well of a batch, in file order.
        ``val60``: the 60 wells of batch 12 the host baseline scores (``DataFrame.sample(60, random_state=0)``),
        so that its published local score (about 0.44) is directly comparable.
    """

    def __init__(self, layout: DataLayout) -> None:
        self.layout = layout
        self._frames: dict[str, pd.DataFrame] = {}

    def _frame(self, batch: str) -> pd.DataFrame:
        if batch not in self._frames:
            self._frames[batch] = pd.read_csv(self.layout.curves_csv(batch), dtype={"id": str})
        return self._frames[batch]

    def well_set(self, name: str) -> list[str]:
        """Ids of a named set.

        Raises:
            ConfigurationError: If the set name is unknown.
        """
        if _BATCH.match(name):
            return self._frame(name)["id"].tolist()
        if name == "val60":
            frame = self._frame(VALIDATION_BATCH)
            return frame.sample(min(VAL60_SIZE, len(frame)), random_state=VAL60_SEED)["id"].tolist()
        raise ConfigurationError(f"unknown well set {name!r}; known: b01 ... b12, val60")

    def solution(self, well_ids: Sequence[str]) -> list[SolutionRow]:
        """Annotation rows of training wells.

        Raises:
            DataNotFoundError: If a well has no annotation row.
        """
        rows: list[SolutionRow] = []
        for well_id in well_ids:
            frame = self._frame(self.layout.batch_of(well_id)).set_index("id", drop=False)
            if well_id not in frame.index:
                raise DataNotFoundError(f"well {well_id} has no row in its batch csv")
            row = frame.loc[well_id]
            rows.append(SolutionRow(well_id, str(row["curves"]), str(row["zone"])))
        return rows
