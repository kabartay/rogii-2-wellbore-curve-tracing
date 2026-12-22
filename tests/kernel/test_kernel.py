import base64
import io
import json
import multiprocessing as mp
import tarfile
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from wct.adapters.images import PngProbabilities
from wct.adapters.kernel_builder import build_kernel, sources_tar
from wct.domain.errors import ConfigurationError
from wct.interfaces import cli
from wct.kernel.config import PRESETS, KernelConfig, RowKernelConfig
from wct.kernel.data import StoredScans
from wct.kernel.row_rounds import visit_order
from wct.kernel.run import main
from wct.kernel.run_rows import main as main_rows
from wct.kernel.run_rows import scan_paths
from wct.models.crops import CropConfig
from wct.models.row_stream import RowStreamConfig
from wct.models.row_targets import RowCropConfig
from wct.models.row_train import RowTrainConfig
from wct.models.rownet import RowModelConfig
from wct.models.train import TrainConfig

REPO = __import__("pathlib").Path(__file__).resolve().parents[2]


def _well(folder_images, folder_masks, well_id, x):
    image = np.full((300, 200, 4), 255, np.uint8)
    image[:, x - 1 : x + 2, :3] = 0
    Image.fromarray(image, "RGBA").save(folder_images / f"{well_id}.tif")
    if folder_masks is not None:
        mask = np.zeros((300, 200), np.uint8)
        mask[:, x - 1 : x + 2] = 1
        Image.fromarray(mask).save(folder_masks / f"{well_id}.png")


@pytest.fixture
def fake_input(tmp_path):
    root = tmp_path / "input" / "rogii"
    for batch, ids in (("b01", ["a1", "a2"]), ("b12", ["v1"])):
        (root / f"train_images_{batch}").mkdir(parents=True)
        (root / f"train_masks_{batch}").mkdir(parents=True)
        for k, w in enumerate(ids):
            _well(root / f"train_images_{batch}", root / f"train_masks_{batch}", w, 50 + 40 * k)
        zone = json.dumps([[0, 0, 199, 299]])
        pd.DataFrame({"id": ids, "curves": ["[]"] * len(ids), "zone": [zone] * len(ids)}).to_csv(
            root / f"train_curves_{batch}.csv", index=False
        )
    for folder, w in (("test_images_01", "t1"), ("test_images_02", "t2")):
        (root / folder).mkdir(parents=True)
        _well(root / folder, None, w, 100)
    return tmp_path / "input"


def test_kernel_main_end_to_end_on_cpu(fake_input, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    cfg = KernelConfig(
        train_batches=("b01",),
        channels=(4, 8),
        crops=CropConfig(size=64, per_well=4, positive=3, margin=8),
        train=TrainConfig(epochs=1, batch=4),
        workers=2,
    )
    main(cfg.to_dict(), "sha", "git", input_root=str(fake_input), out_dir=str(out))
    report = json.loads((out / "run.json").read_text())
    assert len(report["loss"]) == 1
    assert sorted(p.name for p in (out / "prob_b12").iterdir()) == ["v1.png"]
    assert sorted(p.name for p in (out / "prob_test").iterdir()) == ["t1.png", "t2.png"]
    prob = PngProbabilities(out / "prob_test").probability("t1")
    assert prob.shape == (300, 200)
    assert prob.dtype == np.uint8


def test_config_round_trip_and_b12_guard():
    for preset in PRESETS.values():
        assert type(preset).from_dict(json.loads(json.dumps(preset.to_dict()))) == preset
    with pytest.raises(ConfigurationError, match="b12"):
        KernelConfig(train_batches=("b11", "b12"))


def test_sources_tar_is_deterministic_and_ships_only_inner_layers():
    tar = sources_tar(REPO)
    assert tar == sources_tar(REPO)
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        names = archive.getnames()
    assert "wct/kernel/run.py" in names
    assert "wct/models/unet.py" in names
    assert not any(n.startswith(("wct/adapters", "wct/tracing", "wct/interfaces")) for n in names)


def test_build_writes_script_and_metadata(tmp_path):
    built = build_kernel(REPO, tmp_path, "wct-test", PRESETS["smoke"], allow_dirty=True)
    meta = json.loads((built.folder / "kernel-metadata.json").read_text())
    assert meta["id"] == "muhakabartay/wct-test"
    assert meta["is_private"]
    assert not meta["enable_internet"]
    script = (built.folder / "script.py").read_text()
    assert built.sources_sha256 in script
    encoded = script.split('SOURCES = "')[1].split('"')[0]
    assert base64.b64decode(encoded) == sources_tar(REPO)


def test_rownet_kernel_from_attached_weights_writes_flipped_tracks(fake_input, tmp_path):
    tiny = RowModelConfig(channels=(4, 8), slots=2, dim=8, pixel_dim=8, layers=1)
    (fake_input / "wct-rows-x").mkdir()
    torch.save(tiny.build().state_dict(), fake_input / "wct-rows-x" / "rownet.pt")
    out = tmp_path / "out"
    out.mkdir()
    cfg = RowKernelConfig(
        crops=RowCropConfig(max_curves=2), model=tiny, weights_from="wct-rows-x", tta_flip=True, workers=1
    )
    main_rows(cfg.to_dict(), "sha", "git", input_root=str(fake_input), out_dir=str(out))
    report = json.loads((out / "run.json").read_text())
    assert report["weights"].endswith("wct-rows-x/rownet.pt")
    assert "loss" not in report
    assert sorted(p.name for p in (out / "tracks_b12").iterdir()) == ["v1.npz"]
    assert sorted(p.name for p in (out / "tracks_test").iterdir()) == ["t1.npz", "t2.npz"]


def test_scan_paths_follow_the_kernel_sets(fake_input):
    assert [p.stem for p in scan_paths("b12", str(fake_input))] == ["v1"]
    assert [p.stem for p in scan_paths("test", str(fake_input))] == ["t1", "t2"]
    assert [p.stem for p in scan_paths("test", str(fake_input), limit=1)] == ["t1"]
    with pytest.raises(ConfigurationError, match="val60"):
        scan_paths("val60", str(fake_input))


def test_local_predict_rows_writes_the_kernels_tracks(fake_input, tmp_path, monkeypatch):
    tiny = RowModelConfig(channels=(4, 8), slots=2, dim=8, pixel_dim=8, layers=1)
    kernel = fake_input / "wct-rows-x"
    kernel.mkdir()
    torch.save(tiny.build().state_dict(), kernel / "rownet.pt")
    cfg = RowKernelConfig(crops=RowCropConfig(max_curves=2), model=tiny, weights_from="wct-rows-x", tta_flip=True)
    (kernel / "run.json").write_text(json.dumps({"config": cfg.to_dict()}))
    out = tmp_path / "out"
    out.mkdir()
    main_rows(cfg.to_dict(), "sha", "git", input_root=str(fake_input), out_dir=str(out))
    monkeypatch.setattr(cli, "DATA", fake_input / "rogii")
    monkeypatch.setattr(cli, "RUNS", tmp_path / "runs")
    args = ["predict-rows", "--weights", str(kernel / "rownet.pt"), "--set", "b12", "--flip", "--device", "cpu"]
    assert cli.main(args) == 0
    local = tmp_path / "runs" / "kernels" / "wct-rows-x-cpu-flip"
    with np.load(out / "tracks_b12" / "v1.npz") as a, np.load(local / "tracks_b12" / "v1.npz") as b:
        assert sorted(a.files) == sorted(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    record = json.loads((local / "predict_b12.json").read_text())
    assert (record["scans"], record["flip"], record["device"], record["model"]["slots"]) == (1, True, "cpu", 2)
    assert cli.main(["predict-rows", "--weights", str(tmp_path / "none.pt"), "--set", "b12"]) == 2


def test_row_configs_check_slots_and_name_their_kernel_sources(tmp_path):
    with pytest.raises(ConfigurationError, match="slots"):
        RowKernelConfig(model=RowModelConfig(slots=16))
    assert PRESETS["rows_v1"].kernel_sources() == ()
    built = build_kernel(REPO, tmp_path, "wct-tta-test", PRESETS["rows_v1_tta"], allow_dirty=True)
    meta = json.loads((built.folder / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["muhakabartay/wct-rows-v1"]
    old = PRESETS["rows_v1"].to_dict()
    for key in ("model", "weights_from", "tta_flip", "sets"):
        del old[key]
    assert RowKernelConfig.from_dict(old) == PRESETS["rows_v1"]


def test_rownet_kernel_trains_a_tiny_network_on_cpu(fake_input, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    cfg = RowKernelConfig(
        train_batches=("b01",),
        crops=RowCropConfig(per_well=1, max_curves=2),
        train=RowTrainConfig(epochs=1, batch=2),
        model=RowModelConfig(channels=(4, 8), slots=2, dim=8, pixel_dim=8, layers=1),
        workers=1,
    )
    # A fresh process: the kernel forks its crop workers, which is only safe before torch has run in the process.
    proc = mp.get_context("spawn").Process(
        target=main_rows,
        args=(cfg.to_dict(), "sha", "git"),
        kwargs={"input_root": str(fake_input), "out_dir": str(out)},
    )
    proc.start()
    proc.join(timeout=300)
    assert proc.exitcode == 0
    report = json.loads((out / "run.json").read_text())
    assert len(report["loss"]) == 1
    assert (out / "rownet.pt").exists()
    assert sorted(p.name for p in (out / "tracks_test").iterdir()) == ["t1.npz", "t2.npz"]


def _spawn_rows(cfg, fake_input, out):
    proc = mp.get_context("spawn").Process(
        target=main_rows,
        args=(cfg.to_dict(), "sha", "git"),
        kwargs={"input_root": str(fake_input), "out_dir": str(out)},
    )
    proc.start()
    proc.join(timeout=300)
    assert proc.exitcode == 0
    return json.loads((out / "run.json").read_text())


def test_training_only_run_resumes_from_its_saved_state(fake_input, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    cfg = RowKernelConfig(
        train_batches=("b01",),
        crops=RowCropConfig(per_well=1, max_curves=2),
        train=RowTrainConfig(epochs=2, batch=1),  # 4 one-cycle steps (2 steps divide by zero inside torch)
        model=RowModelConfig(channels=(4, 8), slots=2, dim=8, pixel_dim=8, layers=1),
        workers=1,
        sets=(),
    )
    first = _spawn_rows(cfg, fake_input, out)
    assert len(first["loss"]) == 2
    assert "resumed_after_epoch" not in first
    assert not (out / "tracks_b12").exists()
    assert not (out / "tracks_test").exists()
    assert (out / "train_state.pt").exists()
    again = _spawn_rows(cfg, fake_input, out)
    assert again["resumed_after_epoch"] == 2
    assert again["loss"] == first["loss"]


def test_track_sets_are_checked_and_old_configs_get_both():
    with pytest.raises(ConfigurationError, match="val60"):
        RowKernelConfig(sets=("val60",))
    old = PRESETS["rows_v1"].to_dict()
    del old["sets"]
    assert RowKernelConfig.from_dict(old).sets == ("b12", "test")
    assert PRESETS["rows_v2_wells_gcp"].sets == ()
    assert PRESETS["rows_v2_wells_gcp"].train == PRESETS["rows_v2_wells"].train


def test_training_can_start_from_an_earlier_kernels_weights(fake_input, tmp_path):
    tiny = RowModelConfig(channels=(4, 8), slots=2, dim=8, pixel_dim=8, layers=1)
    (fake_input / "wct-rows-x").mkdir()
    torch.save(tiny.build().state_dict(), fake_input / "wct-rows-x" / "rownet.pt")
    cfg = RowKernelConfig(
        train_batches=("b01",),
        crops=RowCropConfig(per_well=1, max_curves=2),
        train=RowTrainConfig(epochs=2, batch=1, lr=0.0),  # lr 0: the trained weights stay the loaded ones
        model=tiny,
        init_from="wct-rows-x",
        workers=1,
        sets=(),
    )
    out = tmp_path / "out"
    out.mkdir()
    report = _spawn_rows(cfg, fake_input, out)
    assert report["init_weights"].endswith("wct-rows-x/rownet.pt")
    assert len(report["loss"]) == 2
    start = torch.load(fake_input / "wct-rows-x" / "rownet.pt", weights_only=True)
    trained = torch.load(out / "rownet.pt", weights_only=True)
    weights = [k for k in start if start[k].is_floating_point() and "running" not in k]
    assert weights
    assert all(torch.equal(start[k], trained[k]) for k in weights)


def test_init_from_is_a_kernel_source_and_excludes_weights_from(tmp_path):
    with pytest.raises(ConfigurationError, match="init_from"):
        RowKernelConfig(weights_from="wct-rows-v1", init_from="wct-rows-v1")
    ft = PRESETS["rows_v1_ft"]
    assert ft.kernel_sources() == ("wct-rows-v1",)
    assert (ft.sets, ft.seed, ft.train.seed) == ((), 1, 1)
    built = build_kernel(REPO, tmp_path, "wct-ft-test", ft, allow_dirty=True)
    meta = json.loads((built.folder / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["muhakabartay/wct-rows-v1"]
    old = ft.to_dict()
    del old["init_from"]
    assert RowKernelConfig.from_dict(old).init_from == ""


def test_second_fine_tune_starts_from_the_first():
    ft2 = PRESETS["rows_v1_ft2"]
    assert ft2.kernel_sources() == ("wct-rows-v1-ft",)
    assert (ft2.sets, ft2.seed, ft2.train.seed, ft2.train.epochs) == ((), 2, 2, 10)
    assert ft2.model == PRESETS["rows_v1_ft"].model


def test_visits_are_whole_passes_in_new_orders():
    visits = visit_order(["a", "b", "c"], 7, seed=0)
    assert len(visits) == 7
    assert sorted(w for w, n in visits if n == 0) == sorted(w for w, n in visits if n == 1) == ["a", "b", "c"]
    assert visit_order(["a", "b", "c"], 7, seed=0) == visits
    assert visit_order([], 7, seed=0) == []


def test_a_repeated_well_is_visited_more_often_and_never_with_the_same_crops():
    visits = visit_order(["a", "b", "c"], 8, seed=0, repeats={"b": 2})
    assert sorted(w for w, _ in visits) == ["a", "a", "b", "b", "b", "b", "c", "c"]
    assert len(set(visits)) == 8


def test_stored_scans_are_grouped_by_kind_with_the_colours_of_small_palettes(tmp_path):
    scans = {}
    for mode in ("RGB", "RGBA", "1", "L"):
        scans[mode] = tmp_path / f"{mode}.tif"
        Image.new(mode, (8, 8)).save(scans[mode])
    for name, colours in (("few", 3), ("many", 256)):
        scans[name] = tmp_path / f"{name}.tif"
        image = Image.new("P", (8, 8))
        image.putpalette([v for c in range(256) for v in [c % colours] * 3])
        image.save(scans[name])
    stored = StoredScans.read(scans)
    assert stored.flat == {"1", "few", "many"}
    assert stored.colour == {"RGB", "RGBA"}
    assert [len(p) for p in stored.palettes] == [3]


def test_stream_kernel_trains_on_fresh_rounds_and_records_the_held_out_loss(fake_input, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    cfg = RowKernelConfig(
        train_batches=("b01",),
        crops=RowCropConfig(per_well=2, max_curves=2),
        model=RowModelConfig(channels=(4, 4, 8, 8), slots=2, dim=8, pixel_dim=8, layers=1, encoder="resnet10t"),
        workers=2,
        sets=(),
        stream=RowStreamConfig(rounds=2, wells_per_round=2, batch=2, flat_visits=2, bilevel_share=0.5),
    )
    assert cfg.needs_internet()
    weights = fake_input / "wct-rows-x"
    weights.mkdir()
    torch.save(cfg.model.build().state_dict(), weights / "rownet.pt")
    cfg = replace(cfg, init_from="wct-rows-x")
    assert not cfg.needs_internet()
    report = _spawn_rows(cfg, fake_input, out)
    assert report["steps"] == 4
    assert np.isfinite(report["loss"]).all()
    assert len(report["loss"]) == 2
    assert report["held_out"][-1][0] == 4
    assert (out / "rownet.pt").exists()
    assert (out / "rownet_raw.pt").exists()
    assert RowKernelConfig.from_dict(report["config"]) == cfg
