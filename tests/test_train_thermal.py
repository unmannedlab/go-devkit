"""Exercise the offline CPU example on a miniature version of the official layout."""

import json
import statistics
from pathlib import Path

import pytest
from PIL import Image

from go_devkit import Ontology


@pytest.fixture
def thermal(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import train_thermal as example

    monkeypatch.setattr(example, "INPUT_HW", (8, 12))
    monkeypatch.setattr(example, "ORIGINAL_HW", (16, 24))
    spec = example.load_sequence_disjoint_split()
    counts = spec["counts"]["lwir_segmentation_refined"]
    for split, count in (("train", 3), ("val", 2)):
        counts[split] = count
        row = next(r for r in spec["session_intervals_ns"] if r["split"] == split)
        base = tmp_path / "annotations" / "go_lwir_segmentation"
        refined = base.with_name("go_lwir_segmentation_refined")
        for root, kind, value in [(base, "images", 128), (base, "masks", 1), (refined, "masks", 3)]:
            folder = root / kind / split
            folder.mkdir(parents=True)
            for i in range(count):
                Image.new("L", (24, 16), value).save(folder / f"{row['t_min_ns'] + i}.png")
    monkeypatch.setattr(example, "load_sequence_disjoint_split", lambda: spec)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield example
    finally:
        torch.set_num_threads(old_threads)


def test_smoke_and_full_training(thermal, tmp_path):
    out = tmp_path / "run"
    thermal.run(tmp_path, out, smoke=True)
    assert not out.exists()
    thermal.run(tmp_path, out, smoke=False)
    report = json.loads((out / "results.json").read_text())
    assert (report["train_frames"], report["validation_frames"]) == (3, 2)
    assert [r["seed"] for r in report["runs"]] == [0, 1, 2]
    scores = [r["metrics"]["mIoU"] for r in report["runs"]]
    assert report["mean_mIoU"] == statistics.mean(scores)
    assert report["sample_sd_mIoU"] == statistics.stdev(scores)
    for run in report["runs"]:
        assert len(run["train_loss"]) == 5
        # Refined raw ID 3 maps to grass, even though projected masks contain dirt.
        assert run["metrics"]["support"]["grass"] == 2 * 16 * 24
        assert run["metrics"]["total_evaluated_pixels"] == 2 * 16 * 24
        model = thermal.ThermalNet(23)
        model.load_state_dict(thermal.torch.load(out / f"seed-{run['seed']}.pt", weights_only=True))
        val = thermal.refined_split(tmp_path, "val")
        assert thermal.validate(model, val, Ontology.load()) == run["metrics"]
    with pytest.raises(FileExistsError):
        thermal.run(tmp_path, out, smoke=False)


def test_reject_misfiled_samples(thermal, tmp_path):
    spec = thermal.load_sequence_disjoint_split()
    for row in spec["session_intervals_ns"]:
        if row["split"] == "train":
            row["split"] = "test"
    with pytest.raises(ValueError, match="Unexpected refined train"):
        thermal.refined_split(tmp_path, "train")


def test_score_logits_at_native_resolution(thermal, monkeypatch):
    torch = thermal.torch
    monkeypatch.setattr(thermal, "INPUT_HW", (1, 2))
    monkeypatch.setattr(thermal, "ORIGINAL_HW", (1, 4))

    class FixedScores(torch.nn.Module):
        def forward(self, x):
            logits = torch.zeros(len(x), 23, 1, 2)
            logits[:, 1, :, 0] = 1
            logits[:, 2, :, 1] = 4
            return logits

    # Interpolating scores yields [1, 2, 2, 2]. Resizing winning IDs yields [1, 1, 2, 2].
    items = [
        {"image": torch.zeros(1, 1, 4), "mask": torch.tensor([[1, 2, 2, 0]])},
        {"image": torch.zeros(1, 1, 4), "mask": torch.tensor([[1, 1, 1, 1]])},
    ]
    monkeypatch.setattr(thermal, "BATCH_SIZE", 1)
    metrics = thermal.validate(FixedScores(), items, Ontology.load())
    assert metrics["total_evaluated_pixels"] == 7
    assert metrics["support"]["void"] == 1
    assert sum(metrics["support"].values()) == 8
    assert metrics["evaluated_classes"] == 2
    assert metrics["per_class_iou"]["dirt"] == metrics["per_class_iou"]["grass"] == 0.4
    assert metrics["mIoU"] == 0.4
