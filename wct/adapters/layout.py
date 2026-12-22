"""Where the competition files are: the local download (``data/raw``) or a Kaggle input mount."""

from __future__ import annotations

import csv
import functools
from pathlib import Path

from wct.domain.errors import DataNotFoundError

TEST_FOLDERS = ("test_images_01", "test_images_02")


class DataLayout:
    """Paths of scans, masks and annotation files under one root.

    The root holds the files as Kaggle lists them: ``train_images_bNN/<id>.tif``, ``train_masks_bNN/<id>.png``,
    ``train_curves_bNN.csv``, ``train_manifest.csv``, ``test_images_0N/<id>.tif``, ``sample_submission.csv``,
    ``metric.py``.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def file(self, name: str) -> Path:
        """A top-level file or folder.

        Raises:
            DataNotFoundError: If it is not there.
        """
        path = self.root / name
        if not path.exists():
            raise DataNotFoundError(f"{path} not found (download it with scripts/data/download.sh {name})")
        return path

    @functools.cached_property
    def manifest(self) -> dict[str, str]:
        """Batch (``b01`` ... ``b12``) of every training well."""
        with self.file("train_manifest.csv").open(newline="") as f:
            return {row["id"]: row["part"] for row in csv.DictReader(f)}

    def test_ids(self) -> list[str]:
        """Ids of the test wells, in ``sample_submission.csv`` order."""
        with self.file("sample_submission.csv").open(newline="") as f:
            return [row["id"] for row in csv.DictReader(f)]

    def batch_of(self, well_id: str) -> str:
        """Batch of a training well.

        Raises:
            DataNotFoundError: If the well is not in the manifest.
        """
        try:
            return self.manifest[well_id]
        except KeyError:
            raise DataNotFoundError(f"well {well_id} is not in train_manifest.csv") from None

    def image_path(self, well_id: str) -> Path:
        """Scan of a training or test well.

        Raises:
            DataNotFoundError: If the scan is not on disk.
        """
        if well_id in self.manifest:
            return self.file(f"train_images_{self.manifest[well_id]}/{well_id}.tif")
        for folder in TEST_FOLDERS:
            path = self.root / folder / f"{well_id}.tif"
            if path.exists():
                return path
        raise DataNotFoundError(f"no scan for well {well_id} under {self.root}")

    def mask_path(self, well_id: str) -> Path:
        """Annotation mask of a training well."""
        return self.file(f"train_masks_{self.batch_of(well_id)}/{well_id}.png")

    def curves_csv(self, batch: str) -> Path:
        """Annotation file of a batch (``b01`` ... ``b12``)."""
        return self.file(f"train_curves_{batch}.csv")
