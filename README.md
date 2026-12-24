# Great Outdoors Devkit (`great-outdoors-devkit`)

Pure-Python SDK, official benchmark evaluation suite, format exporters, Rerun visualizer, and AI agent tools (Skills + Antigravity Plugin + MCP Server) for **The Great Outdoors (GO) Multimodal Off-Road Dataset**.

- **Website**: https://unmannedlab.github.io/the-great-outdoors-dataset/
- **Repository**: https://github.com/maskjp/go-devkit
- **Paper**: *GO: The Great Outdoors Multimodal Dataset*, 2026 IEEE Intelligent Vehicles Symposium (IV), pp. 1496–1502 ([DOI: 10.1109/IV66570.2026.11623979](https://doi.org/10.1109/IV66570.2026.11623979), [arXiv:2501.19274](https://arxiv.org/abs/2501.19274))
- **Hugging Face Bucket**: `hf://buckets/maskjp/the-great-outdoors-dataset`

## Try GO-Mini

See what changes when a person corrects projected thermal labels. The gallery
compares RGB, thermal images, semantic masks and captions across **12 training
scenes** from spring and winter. It runs on a CPU without ROS, a GPU or an API key.

[Download the starter bundle](https://github.com/maskjp/go-devkit/releases/download/v0.3.0/go-mini-starter-0.3.0.zip) · [Open in Colab](https://colab.research.google.com/github/maskjp/go-devkit/blob/v0.3.0/notebooks/01_thermal_labels.ipynb)

From this checkout, use Python 3.10 or newer in a virtual environment.

```bash
pip install -e .
go-devkit demo
```

Open the printed local link to `go-demo/index.html`. Use the arrows to switch
scenes. Orange pixels mark label changes. The first scene should show **23,988
of 327,680 valid pixels changed (7.32%)** and **0.586917 mean IoU** in
`go-demo/scores.json`. These numbers measure agreement between annotations on
one selected frame. Model evaluation uses the full official splits.

Explore the [notebook](https://github.com/maskjp/go-devkit/blob/v0.3.0/notebooks/01_thermal_labels.ipynb)
in `notebooks/01_thermal_labels.ipynb` or run this example.

```python
from go_devkit.datasets import GOMini
from go_devkit.viz.annotations import compare_masks

scenes = GOMini()
sample = scenes[0]
print(sample["short_caption"])
print(compare_masks(sample["projected"], sample["refined"]))
```

The [7.49 MB archive](https://raw.githubusercontent.com/maskjp/go-devkit/v0.3.0/samples/go-mini-v2.zip) is separate from the Python wheel.
An editable checkout uses its local copy. Otherwise the devkit looks for
`go-mini-v2.zip` under `$GO_DATA_ROOT` (default `~/go_dataset`) and downloads
the SHA-256 verified sample from the `v0.3.0` GitHub tag if missing.
The checkout and source distribution include the archive in `samples/`. To use
an offline wheel, put the ZIP in the data root first. You can also prefetch with `go-devkit download --task mini`.
Mini is extracted into its own directory, separate from full training data.

For a custom cache and output directory, run
`go-devkit demo --root ./data --out ./gallery`. Re-running it refreshes the generated
gallery and scores. The [sample notes](https://github.com/maskjp/go-devkit/blob/v0.3.0/samples/README.md) cover licensing,
selection, integrity and rebuilding.

### Check a camera calibration

Open **calibration.html** in the extracted starter to move a divider between
the original and updated LiDAR projections. Switch between a tree trunk,
the full RGB scene and thermal imagery. The example runs offline in a browser.

To repeat the measurements, run [02_calibration.ipynb](notebooks/02_calibration.ipynb)
with the devkit installed in your Jupyter kernel. The 8.35 MB sample includes
three camera images, 25,356 LiDAR points and 419 stereo matches. For this
stationary pair the updated profile reduces median epipolar error from 10.51
to 0.83 pixels. Thermal accuracy requires a separate check. See the
[sample notes](samples/README.md#calibration-example) for provenance and rebuilding.

### Local starter bundle

Extract the bundle and open `go-demo/index.html` in a browser to explore it
without installing anything. To regenerate the gallery from Python, run these
commands in the extracted directory.
Use a Python environment with the dependencies installed for offline use.

```bash
python -m pip install ./great_outdoors_devkit-0.3.0-py3-none-any.whl
go-devkit demo --root . --out regenerated
```

In Colab, select **Run all**. The thermal notebook uses the v0.3.0 release by default.
To use the bundled files instead, upload the wheel and sample ZIP to the
runtime working directory before running the cells.

For a damaged cache, replace the ZIP with a verified copy locally or run
`go-devkit download --task mini --overwrite --out /path/to/data`. A network
failure leaves the previous archive intact.

## Installation

```bash
# Core SDK (downloader, calibration, ontology, radar decoding, annotations, eval & audit CLI)
pip install git+https://github.com/maskjp/go-devkit.git

# Recommended extras
pip install "great-outdoors-devkit[bag,gdrive] @ git+https://github.com/maskjp/go-devkit.git"  # ROS 1 bag reading (no ROS needed) + Google Drive downloads
pip install "great-outdoors-devkit[torch] @ git+https://github.com/maskjp/go-devkit.git"       # PyTorch Dataset adapters
pip install "great-outdoors-devkit[viz] @ git+https://github.com/maskjp/go-devkit.git"         # Rerun 3D multimodal viewer
pip install "great-outdoors-devkit[mcap] @ git+https://github.com/maskjp/go-devkit.git"        # Patched ROS 2 / Foxglove MCAP export
pip install "great-outdoors-devkit[mcp] @ git+https://github.com/maskjp/go-devkit.git"         # Model Context Protocol (MCP) server for AI agents
pip install "great-outdoors-devkit[all] @ git+https://github.com/maskjp/go-devkit.git"         # Everything
```

## Quickstart CLI

With a Hugging Face bucket sync, point `GO_DATA_ROOT` at the directory containing
`annotations_v2/`. An empty sync folder leaves existing `annotations/` data
readable. Once any recognized v2 package is present, all automatic annotation
lookups use v2. For incomplete syncs, finish the transfer or point the loader
at the older release explicitly. New downloads go into `annotations_v2/`
whenever that folder exists. Caption evaluation also discovers the package
automatically unless you specify `--gt-source`.

The refined thermal preset fetches both the thermal images and the mask overrides.
Use `go-devkit download --annotation lwir_segmentation_refined` for masks alone.
For segmentation evaluation, pass `--raw-gt-ids` for released PNG masks. Add
`--raw-pred-ids` only if predictions also use sparse base IDs. Omit both flags
when both inputs use contiguous IDs 0–22.

```bash
# 1. Inspect sequences, campaigns (2024 vs 2025), and known sensor health notes
go-devkit info
go-devkit info 2025-01-24-09-44-24_newcal

# 2. Download curated annotations (including refined LWIR masks) or raw sequences
go-devkit download --task rgb-seg --out ~/go_dataset
go-devkit download --task lwir-seg-refined --out ~/go_dataset
go-devkit download -s 2025-01-24-09-44-24_newcal --with-radar --out ~/go_dataset

# 3. Export calibrated RTK-GPS GT, KITTI, Oxford Radar, or patched MCAP
go-devkit export gt-traj 2025-01-24-09-44-24_newcal --format tum -o gt.txt
go-devkit export oxford 2025-01-23-16-57-14 -o ./oxford_seq
go-devkit export kitti 2025-01-24-09-44-24_newcal -o ./kitti_seq --images
go-devkit export mcap 2025-01-24-09-44-24_newcal -o ./seq.mcap

# 4. Run official benchmarks
go-devkit eval seg --pred-dir ./preds --gt-dir ./gt --raw-gt-ids -o seg_report.json
go-devkit eval odom --pred est_tum.txt --gt gt.txt --align se3 -o odom_report.json
go-devkit eval caption --pred-json preds.json -o cap_report.json
go-devkit eval validate odom_report.json

# 5. Launch synchronized 3D visualization in Rerun
go-devkit viz 2025-01-24-09-44-24_newcal --start 60 --duration 60
```

## Upgrading to 0.3.0

See the [release notes](RELEASE.md) for the migration steps and offline examples.

The January YAML uses schema 2. Install this checkout with
`python -m pip install -e .` or use the 0.3.0 wheel. Refresh a dataset root
with `go-devkit download --task calibrations --out /path/to/data`.
The exact winter YAML from v0.2.0 upgrades automatically. Other local changes
and symlinks are preserved with a warning unless you pass `--overwrite`.

Use separate output directories for KITTI and Oxford. Both formats write
`metadata.json`, so even `--overwrite` refuses to mix them. If an earlier export
mixed both formats, regenerate each from the original inputs in a fresh directory.
Allow space on the destination filesystem for the old and new exports together.
On a mounted drive with a `lost+found` directory, choose an empty subdirectory
to avoid needing `--overwrite`.
When archiving a LiDAR-clock Oxford export, include its `metadata.json`
alongside the `radar/` directory.
Missing clock metadata defaults to the historical radar clock.

## Python SDK

January 2025 has four recorded static transform profiles. Use `seq.calib` for
a local recording. The loader distinguishes the original filename from its
`_newcal` rewrite. For metadata-only use, pass the exact filename to
`Calibration.for_sequence` or `Calibration.from_yaml(path, bag_name=...)`.
The campaign-only loader exposes the common LiDAR-relative GPS and radar fits.
Its two sensor-plate quantities are `None` until a recording is selected.

For renamed clips, supply the source recording explicitly with
`GOSequence(name, bag_path=clip, calib=Calibration.for_sequence(source_filename))`.
KITTI exports use each camera's own P with its corresponding LiDAR transform
(`P2` and `Tr`, `P3` and `Tr_right`, `P_lwir` and `Tr_lwir`). The sampled
rectification rotations are identity. P3 alone has no stereo baseline.
KITTI `poses.txt` contains LiDAR poses relative to the first LiDAR frame by
default. With `rebase_to_first=False`, the poses are in ENU. Do not apply
`Tr` to these poses. Check `pose_frame` in `metadata.json`.
For the recorded Ouster caveat see `calib.summary_dict()["geometry_note"]`.

Check `calib.tf_profile` and `calib.tf_provisional`. All five January 24
`_newcal` bags match the same ten published static transforms. The two late
January 23 runs record a different Ouster origin. These profiles reproduce
recorded metadata, with no claim of centimeter accuracy. Version 0.2.0 exports
used one January profile. Regenerate affected camera projections with this loader.

```python
from go_devkit import GOSequence, deskew_radar_to_lidar
from go_devkit.geometry import T_OPTICAL_FROM_FLU

seq = GOSequence("2025-01-24-09-44-24_newcal", root="~/go_dataset")
calib = seq.calib
T_optical_from_lidar = T_OPTICAL_FROM_FLU @ calib.get_transform(
    "lester/stereo_left_link", calib.reference_frame
)
gt_traj, ref_lla = seq.load_rtk_gt_trajectory()

for frame in seq.iter_synced(modalities=("lidar", "rgb_left", "lwir", "radar"), stride=5):
    if frame.radar is not None:
        bev = frame.radar.to_cartesian(resolution_m=0.25, size_px=400)
        pts_lidar, intensities = deskew_radar_to_lidar(frame.radar, gt_traj, calib)
```

## AI Agent, Skill & MCP Support

`go-devkit` ships native support for AI coding agents (Antigravity, Claude Code, Codex, Cursor, Gemini CLI):

1. **Install bundled skills & Antigravity plugin into any workspace**:
   ```bash
   go-devkit agent install-skills --target workspace   # installs .agents/skills/* + .agents/plugins/go-devkit
   go-devkit agent install-skills --target claude      # installs .claude/skills/*
   go-devkit agent install-skills --target codex       # installs .codex/skills/*
   go-devkit agent install-skills --target global      # installs into ~/.gemini/config/
   ```
2. **Connect the MCP server** (`pip install "great-outdoors-devkit[mcp]"`):
   ```bash
   go-devkit agent mcp-config   # prints mcp_config.json block
   go-devkit agent mcp          # runs stdio MCP server
   ```
   Exposed MCP tools: `go_list_sequences`, `go_get_sequence_info`, `go_get_calibration`, `go_get_ontology`, `go_list_annotations`, `go_list_benchmark_tracks`, `go_inspect_local_dataset`, `go_evaluate_odometry`, `go_evaluate_segmentation`, `go_evaluate_captioning`, `go_evaluate_place_recognition`, and `go_validate_report`.

## License

- **Devkit code (`go-devkit`)**: [Apache License 2.0](LICENSE).
- **The Great Outdoors Dataset files** (ROS bags, radar archives, imagery, masks, captions): [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/legalcode) (see [NOTICE](NOTICE)).

## Citation

```bibtex
@INPROCEEDINGS{11623979,
  author={Jiang, Peng and Viswanath, Kasi and Nagariya, Akhil and Chustz, George and Wigness, Maggie and Osteen, Philip and Overbye, Timothy and Ellis, Christian and Quang, Long and Huang, Jia and Saripalli, Srikanth},
  booktitle={2026 IEEE Intelligent Vehicles Symposium (IV)},
  title={GO: The Great Outdoors Multimodal Dataset},
  year={2026},
  volume={},
  number={},
  pages={1496-1502},
  keywords={Modeling;Roads;Training;Image sensors;Printing;Radar;Testing;Cameras;Conferences;Labeling;Off-road Ground Robotics;Radar;Navigation;Semantic Segmentation},
  doi={10.1109/IV66570.2026.11623979}
}
```
