"""Run storage: ``runs/<run>/meta.json``, ``traced.jsonl`` (one line per well, appended) and ``scores.json``."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from wct.application.ports import RunStore
from wct.domain.errors import ResultStoreError, RunConflictError
from wct.domain.well import TracedWell


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise ResultStoreError(f"{path} not found") from None
    except ValueError as exc:
        raise ResultStoreError(f"{path} is corrupt: {exc}") from exc


class JsonRunStore(RunStore):
    """Runs as plain files under one root."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _dir(self, run: str) -> Path:
        return self.root / run

    def open(self, run: str, settings: Mapping[str, Any]) -> None:
        """Creates the run, or checks an existing one was made with the same settings.

        Raises:
            RunConflictError: If the run exists with other settings.
        """
        folder = self._dir(run)
        meta = folder / "meta.json"
        if meta.exists():
            stored = _read_json(meta)
            if stored != dict(settings):
                raise RunConflictError(f"run {run} was made with {stored}, not {dict(settings)}")
            return
        folder.mkdir(parents=True, exist_ok=True)
        _write_atomic(meta, json.dumps(dict(settings), indent=2, sort_keys=True))

    def settings(self, run: str) -> dict[str, Any]:
        """The settings the run was opened with.

        Raises:
            ResultStoreError: If the run does not exist.
        """
        meta = self._dir(run) / "meta.json"
        if not meta.exists():
            raise ResultStoreError(f"run {run} not found ({meta})")
        stored: dict[str, Any] = _read_json(meta)
        return stored

    def traced(self, run: str) -> dict[str, TracedWell]:
        """Wells traced so far; a torn last line (interrupted write) is ignored.

        Raises:
            ResultStoreError: If any other line is corrupt.
        """
        path = self._dir(run) / "traced.jsonl"
        if not path.exists():
            return {}
        out: dict[str, TracedWell] = {}
        lines = path.read_text().splitlines()
        for k, line in enumerate(lines):
            try:
                row = json.loads(line)
            except ValueError as exc:
                if k == len(lines) - 1:
                    break
                raise ResultStoreError(f"{path} line {k + 1} is corrupt") from exc
            out[row["well_id"]] = TracedWell(row["well_id"], row["curves"], row["n_curves"], row["seconds"])
        return out

    def add_traced(self, run: str, well: TracedWell) -> None:
        """Appends one traced well and flushes it to disk."""
        path = self._dir(run) / "traced.jsonl"
        row = {"well_id": well.well_id, "curves": well.curves, "n_curves": well.n_curves, "seconds": well.seconds}
        with path.open("a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def save_scores(self, run: str, scores: Mapping[str, float | None]) -> None:
        """Writes ``scores.json``."""
        _write_atomic(self._dir(run) / "scores.json", json.dumps(dict(scores), indent=1, sort_keys=True))

    def scores(self, run: str) -> dict[str, float | None]:
        """Reads ``scores.json``.

        Raises:
            ResultStoreError: If the run has not been scored.
        """
        data = _read_json(self._dir(run) / "scores.json")
        return {str(k): (None if v is None else float(v)) for k, v in data.items()}
