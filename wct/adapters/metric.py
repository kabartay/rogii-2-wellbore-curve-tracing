"""The official metric (``metric.py`` from the competition files), with its compiled kernel on any platform.

``metric.py`` embeds a kernel built for Linux x86_64 only and falls back to pure Python elsewhere (same numbers,
minutes instead of seconds). On other platforms we load the kernel compiled locally from the published
``metric_native.rs`` (``python -m wct build-native-metric``) and accept it only if the metric's own self-test,
which compares it with the numpy implementation, passes.
"""

from __future__ import annotations

import ctypes
import importlib.util
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from wct.application.ports import Scorer
from wct.domain.errors import MetricError
from wct.domain.well import SolutionRow


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Declares the kernel's C signatures exactly as ``metric._load_native`` does."""
    vp, i64, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double
    lib.wm_windows.restype = vp
    lib.wm_windows.argtypes = [vp, i64, vp, vp, i64, vp, i64, vp, vp, i64, vp, i64, f64, ctypes.POINTER(i64)]
    lib.wm_well.restype = vp
    lib.wm_well.argtypes = [ctypes.c_char_p, i64, ctypes.c_char_p, i64, vp, i64, f64, ctypes.POINTER(i64)]
    lib.wm_free.restype = None
    lib.wm_free.argtypes = [vp, i64]
    return lib


class OfficialMetric(Scorer):
    """Curve-PQ as Kaggle computes it.

    Attributes:
        native: Whether the compiled kernel is in use.
    """

    def __init__(self, metric_path: Path, native_library: Path | None = None, n_jobs: int = 4) -> None:
        """Loads ``metric.py``.

        Args:
            metric_path: Path of the competition's ``metric.py``.
            native_library: A locally compiled kernel to use when the embedded one does not load.
            n_jobs: Worker processes of the metric (0 = all cores).

        Raises:
            MetricError: If ``metric.py`` cannot be imported, or ``native_library`` fails the self-test.
        """
        self.n_jobs = n_jobs
        self._module = self._import(metric_path)
        if self._module._NATIVE is None and native_library is not None and native_library.exists():
            self._module._NATIVE = _bind(ctypes.CDLL(str(native_library)))
            if not self._module._native_selftest():
                self._module._NATIVE = None
                raise MetricError(f"{native_library} disagrees with the numpy metric; rebuild it")
        self.native = self._module._NATIVE is not None

    @staticmethod
    def _import(path: Path) -> Any:
        spec = importlib.util.spec_from_file_location("wct_official_metric", path)
        if spec is None or spec.loader is None:
            raise MetricError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        # The metric's worker pool pickles its functions by module name, so the module must be importable by name.
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def score_per_well(
        self, solution: Sequence[SolutionRow], predictions: Mapping[str, str]
    ) -> dict[str, float | None]:
        """Per-well Curve-PQ with the default 1,600-row windows.

        Raises:
            MetricError: If the metric rejects a prediction (the message is the metric's own).
        """
        sol = pd.DataFrame(
            {
                "id": [r.well_id for r in solution],
                "curves": [r.curves for r in solution],
                "zone": [r.zone for r in solution],
            }
        )
        sol["Usage"] = "Public"
        sub = pd.DataFrame({"id": [r.well_id for r in solution]})
        sub["curves"] = [predictions.get(w, "[]") for w in sub["id"]]
        try:
            raw = self._module.score_per_well(sol, sub, "id", n_jobs=self.n_jobs)
        except self._module.ParticipantVisibleError as exc:
            raise MetricError(f"the metric rejected the predictions: {exc}") from exc
        return {str(k): (None if v is None else float(v)) for k, v in raw.items()}
