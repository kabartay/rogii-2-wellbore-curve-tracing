"""``submission.csv.zip``: one ``submission.csv`` (``id,curves``) inside a zip, as the competition takes it."""

from __future__ import annotations

import csv
import io
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

from wct.adapters.layout import DataLayout
from wct.application.ports import SubmissionFile
from wct.domain.errors import SubmissionError

CSV_NAME = "submission.csv"
# A well's curves cell can exceed the csv module's default 128 KiB field limit.
csv.field_size_limit(sys.maxsize)
HEADER = ("id", "curves")


def _read_rows(text: str, where: str) -> list[tuple[str, str]]:
    reader = csv.reader(io.StringIO(text, newline=""))
    header = tuple(next(reader, ()))
    if header != HEADER:
        raise SubmissionError(f"{where}: header {header}, expected {HEADER}")
    rows = []
    for k, row in enumerate(reader, start=2):
        if len(row) != len(HEADER):
            raise SubmissionError(f"{where} line {k}: {len(row)} fields")
        rows.append((row[0], row[1]))
    return rows


class CsvZipSubmission(SubmissionFile):
    """A submission zip at ``path``; test ids come from the layout's ``sample_submission.csv``."""

    def __init__(self, layout: DataLayout, path: Path) -> None:
        self.layout = layout
        self.path = path

    def sample_ids(self) -> list[str]:
        """Ids of ``sample_submission.csv`` in file order."""
        path = self.layout.file("sample_submission.csv")
        return [w for w, _ in _read_rows(path.read_text(), str(path))]

    def write(self, rows: Sequence[tuple[str, str]]) -> None:
        """Writes the rows (written to a temporary name first, so a stopped write leaves no partial zip)."""
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.writestr(CSV_NAME, buffer.getvalue())
        tmp.replace(self.path)

    def read(self) -> list[tuple[str, str]]:
        """Reads the rows back from the zip.

        Raises:
            SubmissionError: If the zip does not hold exactly ``submission.csv`` or the CSV is malformed.
        """
        with zipfile.ZipFile(self.path) as z:
            names = z.namelist()
            if names != [CSV_NAME]:
                raise SubmissionError(f"{self.path}: holds {names}, expected [{CSV_NAME!r}]")
            text = z.read(CSV_NAME).decode("utf-8")
        return _read_rows(text, f"{self.path}:{CSV_NAME}")
