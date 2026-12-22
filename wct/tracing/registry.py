"""Named tracers. A tracer variant is a new key, never an edit of a key that already has runs."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable

from wct.domain.errors import ConfigurationError
from wct.domain.tracer import Tracer
from wct.tracing.baseline import BaselineTracer
from wct.tracing.filters import CurveFilterConfig, FilteredTracer
from wct.tracing.junction import JunctionConfig, JunctionTracer
from wct.tracing.layers import LayerConfig, LayerTracer

TracerFactory = Callable[[], Tracer]


class TracerRegistry:
    """Maps tracer keys to factories; refuses duplicate keys."""

    def __init__(self) -> None:
        self._factories: dict[str, TracerFactory] = {}

    def register(self, key: str, factory: TracerFactory) -> None:
        """Adds a tracer.

        Args:
            key: The tracer's name in run settings and on the command line.
            factory: Builds a fresh tracer.

        Raises:
            ConfigurationError: If ``key`` is already registered.
        """
        if key in self._factories:
            raise ConfigurationError(f"tracer {key!r} is already registered")
        self._factories[key] = factory

    def create(self, key: str) -> Tracer:
        """Builds the tracer registered under ``key``.

        Raises:
            ConfigurationError: If ``key`` is unknown.
        """
        try:
            factory = self._factories[key]
        except KeyError:
            raise ConfigurationError(f"unknown tracer {key!r}; known: {', '.join(self.keys())}") from None
        return factory()

    def keys(self) -> list[str]:
        """Registered keys, sorted."""
        return sorted(self._factories)


REGISTRY = TracerRegistry()
REGISTRY.register("baseline", BaselineTracer)
REGISTRY.register("junction", JunctionTracer)
REGISTRY.register("junction_x", lambda: JunctionTracer(JunctionConfig(crossings_only=True)))
REGISTRY.register("junction_xp", lambda: JunctionTracer(JunctionConfig(crossings_only=True, join_pieces=True)))
REGISTRY.register(
    "component_paths",
    lambda: JunctionTracer(JunctionConfig(crossings_only=True, crossing_margin_deg=math.inf, join_pieces=True)),
)
for _limit in (40, 80):
    REGISTRY.register(
        f"colour_paths_{_limit}",
        functools.partial(
            JunctionTracer,
            JunctionConfig(crossings_only=True, crossing_margin_deg=math.inf, join_pieces=True, colour_join_max=_limit),
        ),
    )
REGISTRY.register(
    "component_paths_ink",
    functools.partial(
        JunctionTracer,
        JunctionConfig(crossings_only=True, crossing_margin_deg=math.inf, join_pieces=True, ink_colour=True),
    ),
)
REGISTRY.register(
    "colour_ink_paths_80",
    functools.partial(
        JunctionTracer,
        JunctionConfig(
            crossings_only=True, crossing_margin_deg=math.inf, join_pieces=True, colour_join_max=80, ink_colour=True
        ),
    ),
)
for _limit in (60, 100):
    REGISTRY.register(
        f"colour_agglo_{_limit}",
        functools.partial(
            JunctionTracer,
            JunctionConfig(
                crossings_only=True,
                crossing_margin_deg=math.inf,
                join_pieces=True,
                colour_join_max=_limit,
                ink_colour=True,
                colour_agglomerative=True,
            ),
        ),
    )
for _min_px in (1000, 3000):
    REGISTRY.register(
        f"colour_agglo_100_m{_min_px}",
        functools.partial(
            JunctionTracer,
            JunctionConfig(
                crossings_only=True,
                crossing_margin_deg=math.inf,
                join_pieces=True,
                colour_join_max=100,
                colour_min_px=_min_px,
                ink_colour=True,
                colour_agglomerative=True,
            ),
        ),
    )
# Spurious-curve filter on network maps (change spurious-filter): thresholds tuned on b12 outside val60.
REGISTRY.register(
    "colour_agglo_100_m1000_f3000_p200",
    lambda: FilteredTracer(
        REGISTRY.create("colour_agglo_100_m1000"), CurveFilterConfig(min_length=3000, min_mean_prob=200)
    ),
)
# Binarisation threshold on network maps (the default 0.15 was the host's choice for its own maps).
for _t in (8, 10, 30, 50, 70):
    REGISTRY.register(
        f"colour_agglo_100_m1000_t{_t:02d}_f3000_p200",
        functools.partial(
            lambda t: FilteredTracer(
                JunctionTracer(
                    JunctionConfig(
                        threshold=t / 100,
                        crossings_only=True,
                        crossing_margin_deg=math.inf,
                        join_pieces=True,
                        colour_join_max=100,
                        colour_min_px=1000,
                        ink_colour=True,
                        colour_agglomerative=True,
                    )
                ),
                CurveFilterConfig(min_length=3000, min_mean_prob=200),
            ),
            _t,
        ),
    )

# Line style as a fourth grouping coordinate (ink coverage x weight), for same-colour merges.
for _w in (150, 300, 600, 1200):
    REGISTRY.register(
        f"colour_agglo_100_m1000_s{_w}",
        functools.partial(
            JunctionTracer,
            JunctionConfig(
                crossings_only=True,
                crossing_margin_deg=math.inf,
                join_pieces=True,
                colour_join_max=100,
                colour_min_px=1000,
                ink_colour=True,
                colour_agglomerative=True,
                style_weight=_w,
            ),
        ),
    )
    REGISTRY.register(
        f"colour_agglo_100_m1000_s{_w}_f3000_p200",
        functools.partial(
            lambda w: FilteredTracer(REGISTRY.create(f"colour_agglo_100_m1000_s{w}"), CurveFilterConfig(3000, 200)),
            _w,
        ),
    )

# Shared strokes (D14): a chain bridging two clusters of another curve belongs to both curves.
REGISTRY.register(
    "colour_agglo_100_m1000_sb",
    functools.partial(
        JunctionTracer,
        JunctionConfig(
            crossings_only=True,
            crossing_margin_deg=math.inf,
            join_pieces=True,
            colour_join_max=100,
            colour_min_px=1000,
            ink_colour=True,
            colour_agglomerative=True,
            share_bridges=True,
        ),
    ),
)
REGISTRY.register(
    "colour_agglo_100_m1000_sb_f3000_p200",
    lambda: FilteredTracer(REGISTRY.create("colour_agglo_100_m1000_sb"), CurveFilterConfig(3000, 200)),
)

# Shared strokes split a group into curves where the topology separates (D15).
for _min in (500, 2000):
    REGISTRY.register(
        f"colour_agglo_100_m1000_ss{_min}",
        functools.partial(
            JunctionTracer,
            JunctionConfig(
                crossings_only=True,
                crossing_margin_deg=math.inf,
                join_pieces=True,
                colour_join_max=100,
                colour_min_px=1000,
                ink_colour=True,
                colour_agglomerative=True,
                split_shared_strokes=True,
                min_split_px=_min,
            ),
        ),
    )

# Colour layers (D16): an extra curve for every other ink running inside a traced curve's stroke.
REGISTRY.register(
    "colour_agglo_100_m1000_cl", lambda: LayerTracer(REGISTRY.create("colour_agglo_100_m1000"), LayerConfig())
)
REGISTRY.register(
    "colour_agglo_100_m1000_f3000_p200_cl",
    lambda: LayerTracer(REGISTRY.create("colour_agglo_100_m1000_f3000_p200"), LayerConfig()),
)
# Colour-layer settings screened on the val60 oracle (D16).
for _name, _layer_cfg in (
    ("sh15", LayerConfig(min_share=0.15)),
    ("hw4", LayerConfig(half_width=4)),
    ("hw9", LayerConfig(half_width=9)),
    ("nb", LayerConfig(include_black=False)),
    ("hw12", LayerConfig(half_width=12)),
    ("hw9_nb", LayerConfig(half_width=9, include_black=False)),
    ("hw12_nb", LayerConfig(half_width=12, include_black=False)),
):
    REGISTRY.register(
        f"colour_agglo_100_m1000_cl_{_name}",
        functools.partial(lambda c: LayerTracer(REGISTRY.create("colour_agglo_100_m1000"), c), _layer_cfg),
    )
# The two best val60-oracle layer settings on the adopted filtered base, for the b12 check (D16).
for _name, _layer_cfg in (
    ("hw9_nb", LayerConfig(half_width=9, include_black=False)),
    ("hw12_nb", LayerConfig(half_width=12, include_black=False)),
):
    REGISTRY.register(
        f"colour_agglo_100_m1000_f3000_p200_cl_{_name}",
        functools.partial(lambda c: LayerTracer(REGISTRY.create("colour_agglo_100_m1000_f3000_p200"), c), _layer_cfg),
    )
# D18: no colour layers on palette scans (their colour fringes become false layers).
REGISTRY.register(
    "colour_agglo_100_m1000_f3000_p200_cl_hw9_nb_np",
    lambda: LayerTracer(
        REGISTRY.create("colour_agglo_100_m1000_f3000_p200"),
        LayerConfig(half_width=9, include_black=False, skip_palette=True),
    ),
)
# D20 base: every traced curve plus colour layers (none on palette scans), for the curve-selection model.
REGISTRY.register(
    "colour_agglo_100_m1000_cl_hw9_nb_np",
    lambda: LayerTracer(
        REGISTRY.create("colour_agglo_100_m1000"),
        LayerConfig(half_width=9, include_black=False, skip_palette=True),
    ),
)
