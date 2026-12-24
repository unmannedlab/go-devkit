"""Train a small CPU encoder-decoder on GO v2 refined thermal masks, entirely offline."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import PIL
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

import go_devkit
from go_devkit import Ontology
from go_devkit.datasets import GOSegmentationDataset
from go_devkit.eval.segmentation import ConfusionMatrix
from go_devkit.registry import load_sequence_disjoint_split

INPUT_HW = (128, 160)
ORIGINAL_HW = (512, 640)
BATCH_SIZE = 8
SEEDS = (0, 1, 2)
EPOCHS = 5
LR = 0.001


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


class ThermalNet(nn.Module):
    """Two downsampling stages with skip connections and a per-pixel classifier."""

    def __init__(self, classes):
        super().__init__()
        self.enc1 = block(1, 8)
        self.enc2 = block(8, 16)
        self.center = block(16, 32)
        self.up2 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec2 = block(32, 16)
        self.up1 = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.dec1 = block(16, 8)
        self.head = nn.Conv2d(8, classes, 1)

    def forward(self, image):
        first = self.enc1(image)
        second = self.enc2(F.max_pool2d(first, 2))
        center = self.center(F.max_pool2d(second, 2))
        low = self.dec2(torch.cat([self.up2(center), second], dim=1))
        return self.head(self.dec1(torch.cat([self.up1(low), first], dim=1)))


def refined_split(root, split):
    dataset = GOSegmentationDataset(
        root, modality="lwir", refined_only=True, split=split, as_torch=True
    )
    spec = load_sequence_disjoint_split()
    expected = spec["counts"]["lwir_segmentation_refined"][split]
    ids = {sample.sample_id for sample in dataset.samples}
    if len(dataset) != expected or len(ids) != expected:
        raise ValueError(f"Expected {expected} unique refined v2 {split} frames, got {len(ids)}.")
    for sample in dataset.samples:
        timestamp = int(sample.sample_id)
        sessions = [
            row["split"]
            for row in spec["session_intervals_ns"]
            if row["t_min_ns"] <= timestamp <= row["t_max_ns"]
        ]
        if sessions != [split] or sample.split != split or not sample.is_refined_mask:
            raise ValueError(f"Unexpected refined {split} sample {sample.sample_id}")
    return dataset


def prepare(batch, *, training):
    x, y = batch["image"], batch["mask"]
    if x.shape[1:] != (1, *ORIGINAL_HW) or y.shape[1:] != ORIGINAL_HW:
        raise ValueError("Expected single-channel GO thermal images and 512 x 640 masks.")
    x = F.interpolate(x, INPUT_HW, mode="bilinear", align_corners=False, antialias=True)
    if training:
        y = F.interpolate(y[:, None].float(), INPUT_HW, mode="nearest-exact")[:, 0].long()
    return x, y


def train_epoch(model, batches, optimizer, ignore):
    model.train()
    total, pixels = 0.0, 0
    for x, y in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y, ignore_index=ignore)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss. Check the images and labels.")
        loss.backward()
        optimizer.step()
        valid = int((y != ignore).sum())
        total += loss.item() * valid
        pixels += valid
    return total / pixels


@torch.inference_mode()
def validate(model, dataset, ontology):
    model.eval()
    cm = ConfusionMatrix(ontology.num_classes, ignore_index=ontology.ignore_index)
    void_pixels = 0
    for batch in DataLoader(dataset, batch_size=BATCH_SIZE):
        x, y = prepare(batch, training=False)
        void_pixels += int((y == ontology.ignore_index).sum())
        # Upsample scores before argmax. Process one frame at a time to limit peak RAM.
        for logits, target in zip(model(x), y, strict=True):
            scores = F.interpolate(logits[None], ORIGINAL_HW, mode="bilinear", align_corners=False)
            prediction = scores[0].argmax(0)
            cm.update(prediction.numpy(), target.numpy(), strict_labels=True)
    metrics = cm.compute(ontology.class_names)
    metrics["support"] = dict(zip(ontology.class_names, cm.mat.sum(1).tolist(), strict=True))
    # The confusion matrix intentionally omits ignored targets.
    metrics["support"][ontology.class_names[ontology.ignore_index]] = void_pixels
    return metrics


def peak_mib():
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024**2 if sys.platform == "darwin" else 1024), 1)


def environment():
    cpu = platform.processor() or platform.machine()
    if sys.platform == "linux" and Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    return {
        "cpu": cpu,
        "threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "devkit": go_devkit.__version__,
    }


def run(root, out, smoke):
    start = perf_counter()
    ontology = Ontology.load()
    train = refined_split(root, "train")
    raw = DataLoader(train, batch_size=BATCH_SIZE)
    if smoke:
        torch.manual_seed(SEEDS[0])
        x, y = prepare(next(iter(raw)), training=True)
        ready = perf_counter() - start
        model = ThermalNet(ontology.num_classes)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        loss = train_epoch(model, [(x, y)], optimizer, ontology.ignore_index)
        print(f"First batch {tuple(x.shape)} ready in {ready:.2f}s. One update, loss {loss:.4f}.")
        return

    val = refined_split(root, "val")
    out.mkdir(parents=True, exist_ok=False)
    # Cache only the small training tensors. Each epoch shuffles individual examples.
    cached = []
    for batch in raw:
        x, y = prepare(batch, training=True)
        cached.extend(zip(x, y, strict=True))
    setup = perf_counter() - start
    print(f"Prepared {len(cached)} training and {len(val)} validation frames in {setup:.2f}s.")
    runs = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = ThermalNet(ontology.num_classes)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        batches = DataLoader(
            cached,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        losses = []
        t0 = perf_counter()
        for epoch in range(EPOCHS):
            loss = train_epoch(model, batches, optimizer, ontology.ignore_index)
            losses.append(loss)
            print(f"Seed {seed} epoch {epoch + 1}/{EPOCHS} loss {loss:.4f}", flush=True)
        t1 = perf_counter()
        metrics = validate(model, val, ontology)
        t2 = perf_counter()
        print(
            f"Seed {seed} validation mIoU {metrics['mIoU']:.2%} after {t2 - start:.2f}s", flush=True
        )
        torch.save(model.state_dict(), out / f"seed-{seed}.pt")
        runs.append(
            {
                "seed": seed,
                "train_loss": losses,
                "train_s": t1 - t0,
                "validation_s": t2 - t1,
                "elapsed_s": t2 - start,
                "metrics": metrics,
            }
        )

    scores = [row["metrics"]["mIoU"] for row in runs]
    report = {
        "environment": environment(),
        "input_hw": INPUT_HW,
        "output_hw": ORIGINAL_HW,
        "train_frames": len(cached),
        "validation_frames": len(val),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "optimizer": "Adam",
        "parameters": sum(p.numel() for p in model.parameters()),
        "runs": runs,
        "mean_mIoU": statistics.mean(scores),
        "sample_sd_mIoU": statistics.stdev(scores),
        "setup_s": setup,
        "wall_s": perf_counter() - start,
        "peak_rss_mib": peak_mib(),
    }
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        f"Validation mIoU {report['mean_mIoU']:.2%} ± {report['sample_sd_mIoU']:.2%} "
        f"(sample SD). Results in {out}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Local GO root (defaults to GO_DATA_ROOT).")
    parser.add_argument("--out", type=Path, default=Path("go-thermal"), help="New output folder.")
    parser.add_argument("--smoke", action="store_true", help="One training batch, no output files.")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (default 4).")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    run(args.root, args.out, args.smoke)


if __name__ == "__main__":
    main()
