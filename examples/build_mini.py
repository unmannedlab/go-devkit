"""Rebuild the curated GO-Mini archive from the four official v2 ZIPs."""

import argparse
import csv
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from go_devkit import DataPaths, list_annotations

NOTICE = """GO-Mini v2 | Training examples from The Great Outdoors Multimodal Dataset
Peng Jiang et al., Texas A&M University and DEVCOM Army Research Laboratory
IEEE IV 2026, 1496–1502. https://doi.org/10.1109/IV66570.2026.11623979
https://unmannedlab.org/the-great-outdoors-dataset/
CC BY-NC-SA 3.0 | https://creativecommons.org/licenses/by-nc-sa/3.0/
Selected unmodified images, masks and captions with new pairing metadata.
Both cameras view the same scene from different positions. Compare thermal masks
on the thermal image only. These training samples are for exploration.
Rebuild with examples/build_mini.py and examples/mini_pairs.csv from
https://github.com/unmannedlab/go-devkit using the four Release v2 archives.
"""


def build(root: Path, output: Path) -> None:
    base = DataPaths.resolve(root).annotations_dir
    files = {}
    records = []
    sources = {}
    with ExitStack() as stack:
        archives = {}
        for pkg in list_annotations():
            path = base / pkg.filename
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != pkg.sha256:
                raise ValueError(f"Expected the official Release v2 archive at {path}")
            sources[pkg.key] = {"filename": pkg.filename, "sha256": pkg.sha256}
            archives[pkg.key] = stack.enter_context(ZipFile(path))

        report = archives["rgb_segmentation"].read("rgb_segmentation/bag_split_report.json")
        sessions = {s["name"]: s for s in json.loads(report)["sessions"] if s["split"] == "train"}
        with Path(__file__).with_name("mini_pairs.csv").open(encoding="utf-8") as stream:
            pairs = list(csv.DictReader(stream))

        for pair in pairs:
            a, b = pair["rgb_id"], pair["lwir_id"]
            session = sessions.get(pair["session"])
            if session is None:
                raise ValueError(f"Unknown or non-training session for pair {pair}")
            delta = int(b) - int(a)
            if abs(delta) > 10_000_000 or not all(
                session["t_min_ns"] <= int(t) <= session["t_max_ns"] for t in (a, b)
            ):
                raise ValueError(f"Invalid training pair {pair}")
            members = {
                "rgb_segmentation": [f"images/train/{a}.jpg", f"masks/train/{a}.png"],
                "lwir_segmentation": [f"images/train/{b}.png", f"masks/train/{b}.png"],
                "rgb_caption": [f"short_captions/train/{a}.txt", f"long_captions/train/{a}.txt"],
                "lwir_segmentation_refined": [f"train/{b}.png"],
            }
            for key, paths in members.items():
                prefix = "lwir_masks_refined" if key == "lwir_segmentation_refined" else key
                for name in paths:
                    target = f"annotations/{key}/{name}"
                    if target in files:
                        raise ValueError(f"Repeated frame {name}")
                    files[target] = archives[key].read(f"{prefix}/{name}")
            records.append({**pair, "campaign": session["campaign"], "lwir_minus_rgb_ns": delta})

    manifest = {
        "release": "v2",
        "split": "train",
        "samples": records,
        "sources": sources,
        "files": {
            k: {"bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in files.items()
        },
    }
    files["manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True).encode()
    files["NOTICE.txt"] = NOTICE.encode()
    # Fixed timestamps, permissions and ordering keep the archive reproducible.
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w") as z:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data)
    print(output, output.stat().st_size, hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Dataset root with the v2 ZIPs")
    parser.add_argument("--out", type=Path, default=Path("samples/go-mini-v2.zip"))
    args = parser.parse_args()
    build(args.root, args.out)
