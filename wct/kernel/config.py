"""Settings of a kernel run, embedded in the kernel script as JSON."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar

from wct.domain.errors import ConfigurationError
from wct.models.crops import CropConfig
from wct.models.row_stream import RowStreamConfig
from wct.models.row_targets import RowCropConfig
from wct.models.row_train import RowTrainConfig
from wct.models.rownet import RowModelConfig
from wct.models.train import TrainConfig


@dataclass(frozen=True)
class KernelConfig:
    """One kernel run.

    Attributes:
        train_batches: Batches whose wells are trained on (never ``b12``).
        train_wells: Most training wells, drawn at random (seeded) from those batches; 0 = all.
        channels: U-Net feature channels per level.
        crops: Crop sampling.
        train: Optimisation.
        val_wells: How many b12 wells get probability maps (0 = all 415).
        test_wells: How many test wells get probability maps (0 = all 1,000).
        workers: CPU processes for reading scans and cutting crops.
        seed: Seed of the well selection and crop sampling.
    """

    ENTRY: ClassVar[str] = "run"

    train_batches: tuple[str, ...] = tuple(f"b{b:02d}" for b in range(1, 12))
    train_wells: int = 0
    channels: tuple[int, ...] = (16, 32, 64, 128, 192)
    crops: CropConfig = field(default_factory=CropConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    val_wells: int = 0
    test_wells: int = 0
    workers: int = 4
    seed: int = 0

    def __post_init__(self) -> None:
        if "b12" in self.train_batches:
            raise ConfigurationError("b12 is the validation batch and must not be trained on")

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready form."""
        return asdict(self)

    def needs_internet(self) -> bool:
        """Whether the run downloads anything (never)."""
        return False

    def kernel_sources(self) -> tuple[str, ...]:
        """Slugs of this account's kernels whose output the run reads (none: it trains its own network)."""
        return ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KernelConfig:
        """Inverse of ``to_dict``.

        Raises:
            ConfigurationError: On unknown keys.
        """
        try:
            return cls(
                train_batches=tuple(data["train_batches"]),
                train_wells=int(data["train_wells"]),
                channels=tuple(data["channels"]),
                crops=CropConfig(**data["crops"]),
                train=TrainConfig(**data["train"]),
                val_wells=int(data["val_wells"]),
                test_wells=int(data["test_wells"]),
                workers=int(data["workers"]),
                seed=int(data["seed"]),
            )
        except (KeyError, TypeError) as exc:
            raise ConfigurationError(f"invalid kernel config: {exc}") from exc


@dataclass(frozen=True)
class RowKernelConfig:
    """One RowNet kernel run (IDEAS N4): crops from b01-b11, training, slot tracks of b12 and test wells.

    Attributes:
        train_batches: Batches whose wells are trained on (never ``b12``).
        train_wells: Most training wells, drawn at random (seeded) from those batches; 0 = all.
        crops: Crop sampling.
        train: Optimisation.
        val_wells: How many b12 wells get tracks (0 = all 415).
        test_wells: How many test wells get tracks (0 = all 1,000).
        workers: CPU processes for reading scans and cutting crops.
        seed: Seed of the well selection and crop sampling.
        model: RowNet's size.
        weights_from: Slug of an earlier RowNet kernel of this account whose ``rownet.pt`` is loaded instead of
            training (attached as a kernel source); empty: train.
        init_from: Slug of an earlier RowNet kernel of this account whose ``rownet.pt`` is the starting point of
            training (attached as a kernel source; a saved training state still takes precedence); empty: train from
            random weights. Excludes ``weights_from``.
        tta_flip: Also infer on left-right flipped crops and average matched slots.
        sets: Scan sets that get tracks after training (``b12``, ``test``); empty for a training-only run whose
            tracks are written on the Mac from its ``rownet.pt`` (``python -m wct predict-rows``).
        stream: Train on rounds of freshly cut crops (``wct.models.row_stream``) instead of ``train``'s epochs over
            one set of crops; None: ``train``.
    """

    ENTRY: ClassVar[str] = "run_rows"
    SETS: ClassVar[tuple[str, ...]] = ("b12", "test")

    train_batches: tuple[str, ...] = tuple(f"b{b:02d}" for b in range(1, 12))
    train_wells: int = 0
    crops: RowCropConfig = field(default_factory=RowCropConfig)
    train: RowTrainConfig = field(default_factory=RowTrainConfig)
    val_wells: int = 0
    test_wells: int = 0
    workers: int = 4
    seed: int = 0
    model: RowModelConfig = field(default_factory=RowModelConfig)
    weights_from: str = ""
    init_from: str = ""
    tta_flip: bool = False
    sets: tuple[str, ...] = ("b12", "test")
    stream: RowStreamConfig | None = None

    def __post_init__(self) -> None:
        unknown = [s for s in self.sets if s not in self.SETS]
        if unknown:
            raise ConfigurationError(f"unknown RowNet track sets {unknown}; known: {', '.join(self.SETS)}")
        if self.weights_from and self.init_from:
            raise ConfigurationError(
                f"weights_from ({self.weights_from}) skips training, so init_from ({self.init_from}) cannot be set too"
            )
        if "b12" in self.train_batches:
            raise ConfigurationError("b12 is the validation batch and must not be trained on")
        if self.model.slots != self.crops.max_curves:
            raise ConfigurationError(f"{self.model.slots} slots but {self.crops.max_curves} curves per crop")

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready form."""
        return asdict(self)

    def kernel_sources(self) -> tuple[str, ...]:
        """Slugs of this account's kernels whose output the run reads (``weights_from`` or ``init_from``)."""
        return tuple(slug for slug in (self.weights_from, self.init_from) if slug)

    def needs_internet(self) -> bool:
        """Whether the run downloads a pretrained encoder."""
        return bool(self.model.encoder) and not self.kernel_sources()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RowKernelConfig:
        """Inverse of ``to_dict``.

        Raises:
            ConfigurationError: On unknown keys.
        """
        try:
            return cls(
                train_batches=tuple(data["train_batches"]),
                train_wells=int(data["train_wells"]),
                crops=RowCropConfig(**data["crops"]),
                train=RowTrainConfig(**data["train"]),
                val_wells=int(data["val_wells"]),
                test_wells=int(data["test_wells"]),
                workers=int(data["workers"]),
                seed=int(data["seed"]),
                model=_row_model(data.get("model")),
                weights_from=str(data.get("weights_from", "")),
                init_from=str(data.get("init_from", "")),
                tta_flip=bool(data.get("tta_flip", False)),
                sets=tuple(data.get("sets", cls.SETS)),
                stream=RowStreamConfig(**data["stream"]) if data.get("stream") else None,
            )
        except (KeyError, TypeError) as exc:
            raise ConfigurationError(f"invalid RowNet kernel config: {exc}") from exc


def _row_model(data: dict[str, Any] | None) -> RowModelConfig:
    """``RowModelConfig`` from its dict form; configs written before it existed (``rows_v1``) get the defaults."""
    if data is None:
        return RowModelConfig()
    return RowModelConfig(**{**data, "channels": tuple(data["channels"])})


PRETRAINED = RowModelConfig(channels=(48, 64, 128, 192), dim=192, pixel_dim=96, layers=4, encoder="resnet34d.ra2_in1k")

PRESETS: dict[str, KernelConfig | RowKernelConfig] = {
    # A few minutes: every stage runs on a handful of wells.
    "smoke": KernelConfig(train_wells=20, train=TrainConfig(epochs=2), val_wells=5, test_wells=5),
    # The host's network on 2,000 wells of b01-b11 (64,000 crops), every b12 and test well.
    "full": KernelConfig(train_wells=2000, train=TrainConfig(epochs=14)),
    # N1 (docs/IDEAS.md): twice the wells at half the crops per well, so the crop arrays stay at 64,000 (about 17 GB
    # in RAM, as in `full`); 20 epochs instead of 14. About 6.3 h on 2x T4 (DERIVED from wct-full v1's timings).
    "wells4000": KernelConfig(
        train_wells=4000, crops=CropConfig(per_well=16, positive=12), train=TrainConfig(epochs=20)
    ),
    # wells4000 with a one-cycle schedule that ends inside the memory budget: v2 of wells4000 was killed after epoch
    # 15 of 20, so its checkpoint never annealed (D21). About 4.7 h on 2x T4 (DERIVED: wct-w4000 v2's 688 s epochs
    # and 4,000 s of crops, wct-full v1's 4,657 s of maps).
    "wells4000e12": KernelConfig(
        train_wells=4000, crops=CropConfig(per_well=16, positive=12), train=TrainConfig(epochs=12)
    ),
    # `full` with seed 1 (another 2,000 wells, crops, batch order and initialisation): a second fully trained network
    # for averaging maps with wct-full (D21 averaged an unannealed one). About 4.5 h on 2x T4 (wct-full v1: 4.47 h).
    "full_s1": KernelConfig(train_wells=2000, train=TrainConfig(epochs=14, seed=1), seed=1),
    # RowNet: every stage on a handful of wells.
    "rows_smoke": RowKernelConfig(train_wells=20, train=RowTrainConfig(epochs=1), val_wells=5, test_wells=5),
    # RowNet v1: 2,500 wells x 3 crops (7,500 crops of 512 x 1,024 px, about 12.5 GB in RAM, leaving room for the
    # 0.9 GB per epoch growth seen in U-Net kernels), 14 epochs. About 2.5 h on 2x T4 (DERIVED: MPS smoke 0.5 s per
    # 4 crops; wct-full crop and inference timings).
    "rows_v1": RowKernelConfig(
        train_wells=2500, crops=RowCropConfig(per_well=3), train=RowTrainConfig(epochs=14, batch=16)
    ),
    # OpenSpec row-models. Prepared, not pushed; GPU hours to be DERIVED from wct-rows-v1's timings before a push.
    # rows_v1's trained network (kernel wct-rows-v1 attached), no training: b12 and test tracks with left-right flip
    # test-time augmentation. Inference only, two passes per crop.
    "rows_v1_tta": RowKernelConfig(weights_from="wct-rows-v1", tta_flip=True),
    # rows_v1's data and schedule with a wider trunk and transformer (one change: the network's size). Training only
    # (as rows_v1_ft, 2026-12-10): tracks on the Mac. Above v1's 3.1 GPU h of crops and training (not measured).
    "rows_v2_wide": RowKernelConfig(
        train_wells=2500,
        crops=RowCropConfig(per_well=3),
        train=RowTrainConfig(epochs=14, batch=16),
        model=RowModelConfig(channels=(24, 48, 96, 192, 256), dim=192, pixel_dim=96),
        sets=(),
    ),
    # rows_v1's network and schedule on 3,750 wells x 2 crops: the same 7,500 crops in RAM from 1.5x the wells.
    "rows_v2_wells": RowKernelConfig(
        train_wells=3750, crops=RowCropConfig(per_well=2), train=RowTrainConfig(epochs=14, batch=16)
    ),
    # GCP (one T4, owner's credits; `python -m wct gcp`): training only, tracks are written on the Mac (MPS).
    # The smoke checks the VM's packages, memory at batch 16 and resuming across two epochs.
    "rows_gcp_smoke": RowKernelConfig(
        train_wells=40, crops=RowCropConfig(per_well=2), train=RowTrainConfig(epochs=2, batch=16), sets=()
    ),
    "rows_v2_wells_gcp": RowKernelConfig(
        train_wells=3750, crops=RowCropConfig(per_well=2), train=RowTrainConfig(epochs=14, batch=16), sets=()
    ),
    # IDEAS R9 (`row-finetune`): wct-rows-v1's network trained 10 more epochs on freshly drawn crops (seed 1: another
    # 2,500 wells of b01-b11 and other crops), one-cycle at a third of v1's peak rate. Training only; tracks on the
    # Mac. About 2.4 GPU h (DERIVED from wct-rows-v1: crops 2,048 s, 667 s per epoch).
    "rows_v1_ft": RowKernelConfig(
        train_wells=2500,
        crops=RowCropConfig(per_well=3),
        train=RowTrainConfig(epochs=10, batch=16, lr=3e-4, seed=1),
        seed=1,
        init_from="wct-rows-v1",
        sets=(),
    ),
    # IDEAS R11 (D48): a second fine-tune, wct-rows-v1-ft's network trained 10 more epochs on crops drawn with seed 2
    # (another 2,500 wells of b01-b11), schedule as rows_v1_ft. Training only; tracks on the Mac. About 2.5 GPU h
    # (wct-rows-v1-ft: 2.48 GPU h).
    "rows_v1_ft2": RowKernelConfig(
        train_wells=2500,
        crops=RowCropConfig(per_well=3),
        train=RowTrainConfig(epochs=10, batch=16, lr=3e-4, seed=2),
        seed=2,
        init_from="wct-rows-v1-ft",
        sets=(),
    ),
    # OpenSpec row-pretrained: an ImageNet ResNet-34d trunk, every training well, crops never repeated. The smoke
    # measures crops per second, memory and the download on Kaggle.
    "rows_v3_smoke": RowKernelConfig(
        crops=RowCropConfig(per_well=8),
        model=PRETRAINED,
        sets=(),
        stream=RowStreamConfig(rounds=3, wells_per_round=120, max_hours=0.3, eval_every=2),
    ),
    # The long run: 36,000 visits to the 5,498 wells of b01-b11, 8 new crops each, 288,000 crops and 18,000 steps. The
    # smoke trained at 7.8 crops/s once warm, so about 10.5 h; the rate also falls with time, to 10.9 h. Rounds are the
    # smoke's size: 344 wells a round ran out of the machine's memory in its first version (2026-12-17).
    "rows_v3": RowKernelConfig(
        crops=RowCropConfig(per_well=8),
        model=PRETRAINED,
        sets=(),
        stream=RowStreamConfig(rounds=300, wells_per_round=120, max_hours=10.9, eval_every=25, flat_visits=2),
    ),
    # OpenSpec flat-scans: rows_v3's network trained on with other crops (seed 3) at half its peak rates; about a third
    # of the colour scans' crops redrawn as palette or bilevel scans. Prepared, not pushed.
    "rows_v3_flat": RowKernelConfig(
        crops=RowCropConfig(per_well=8),
        model=PRETRAINED,
        seed=3,
        init_from="wct-rows-v3",
        sets=(),
        stream=RowStreamConfig(
            rounds=300,
            wells_per_round=120,
            max_hours=10.9,
            lr=4e-4,
            encoder_lr=2e-4,
            eval_every=25,
            flat_visits=2,
            bilevel_share=0.15,
            palette_share=0.15,
        ),
    ),
    # OpenSpec flat-scans, on a rented L40 (NVIDIA Brev credit; owner 2026-12-17, cap USD 60): rows_v3's network from
    # ImageNet weights with the redrawn crops, two passes of fresh crops (576,000) instead of one, another seed.
    "rows_v3_long": RowKernelConfig(
        crops=RowCropConfig(per_well=8),
        model=PRETRAINED,
        seed=1,
        workers=12,
        sets=(),
        stream=RowStreamConfig(
            rounds=600,
            wells_per_round=120,
            max_hours=16.0,
            eval_every=25,
            flat_visits=2,
            bilevel_share=0.15,
            palette_share=0.15,
        ),
    ),
    # D52's network trained on, on a rented L40 (NVIDIA Brev credit; owner 2026-12-18, cap USD 20): 1,200 more rounds
    # of fresh crops (seed 5) at half the peak rates, about 7.2 h at rows_v3_long's 65 crops/s. Brev has no Kaggle
    # kernel output, so rows_v3_long's rownet.pt is copied to <input>/wct-rows-v3-long/ by hand.
    "rows_v3_more": RowKernelConfig(
        crops=RowCropConfig(per_well=8),
        model=PRETRAINED,
        seed=5,
        workers=12,
        init_from="wct-rows-v3-long",
        sets=(),
        stream=RowStreamConfig(
            rounds=1200,
            wells_per_round=120,
            max_hours=9.0,
            lr=4e-4,
            encoder_lr=2e-4,
            eval_every=50,
            flat_visits=2,
            bilevel_share=0.15,
            palette_share=0.15,
        ),
    ),
    # D53's network trained on once more, on a rented L40 (NVIDIA Brev credit; owner 2026-12-19, cap USD 25): 1,000
    # rounds of fresh crops (seed 6) at half of rows_v3_more's peak rates, cosine to 1% as before, about 5 h at its
    # 55 crops/s. rows_v3_more's rownet.pt is copied to <input>/wct-rows-v3-more/ by hand.
    "rows_v3_final": RowKernelConfig(
        crops=RowCropConfig(per_well=8),
        model=PRETRAINED,
        seed=6,
        workers=12,
        init_from="wct-rows-v3-more",
        sets=(),
        stream=RowStreamConfig(
            rounds=1000,
            wells_per_round=120,
            max_hours=6.0,
            lr=2e-4,
            encoder_lr=1e-4,
            eval_every=50,
            flat_visits=2,
            bilevel_share=0.15,
            palette_share=0.15,
        ),
    ),
}
