# Great Outdoors Devkit (`great-outdoors-devkit`)

Pure-Python SDK, official benchmark evaluation suite, format exporters, Rerun visualizer, and AI agent tools (Skills + Antigravity Plugin + MCP Server) for **The Great Outdoors (GO) Multimodal Off-Road Dataset**.

- **Website**: https://unmannedlab.github.io/the-great-outdoors-dataset/
- **Repository**: https://github.com/unmannedlab/go-devkit
- **Paper**: *GO: The Great Outdoors Multimodal Dataset*, 2026 IEEE Intelligent Vehicles Symposium (IV), pp. 1496–1502 ([DOI: 10.1109/IV66570.2026.11623979](https://doi.org/10.1109/IV66570.2026.11623979), [arXiv:2501.19274](https://arxiv.org/abs/2501.19274))
- **Hugging Face Bucket**: `hf://buckets/maskjp/the-great-outdoors-dataset`

[New in 0.6.2 · Continuous trajectories for all 17 recordings](#continuous-trajectories) · [Fused trajectories and calibration](#fused-trajectories-and-sensor-calibration)

## Try GO-Mini

See what changes when a person corrects projected thermal labels. The gallery
compares RGB, thermal images, semantic masks and captions across **12 training
scenes** from spring and winter. It runs on a CPU without ROS, a GPU or an API key.

[Download the starter bundle](https://github.com/unmannedlab/go-devkit/releases/download/v0.6.2/go-mini-starter-0.6.2.zip) · [Open in Colab](https://colab.research.google.com/github/unmannedlab/go-devkit/blob/v0.6.2/notebooks/01_thermal_labels.ipynb)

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

Explore the [notebook](https://github.com/unmannedlab/go-devkit/blob/v0.6.2/notebooks/01_thermal_labels.ipynb)
in `notebooks/01_thermal_labels.ipynb` or run this example.

```python
from go_devkit.datasets import GOMini
from go_devkit.viz.annotations import compare_masks

scenes = GOMini()
sample = scenes[0]
print(sample["short_caption"])
print(compare_masks(sample["projected"], sample["refined"]))
```

The [7.49 MB archive](https://raw.githubusercontent.com/unmannedlab/go-devkit/v0.6.2/samples/go-mini-v2.zip) is separate from the Python wheel.
An editable checkout uses its local copy. Otherwise the devkit looks for
`go-mini-v2.zip` under `$GO_DATA_ROOT` (default `~/go_dataset`) and downloads
the SHA-256 verified sample from the `v0.6.2` GitHub tag if missing.
The checkout and source distribution include the archive in `samples/`. To use
an offline wheel, put the ZIP in the data root first. You can also prefetch with `go-devkit download --task mini`.
Mini is extracted into its own directory, separate from full training data.

For a custom cache and output directory, run
`go-devkit demo --root ./data --out ./gallery`. Re-running it refreshes the generated
gallery and scores. The [sample notes](https://github.com/unmannedlab/go-devkit/blob/v0.6.2/samples/README.md) cover licensing,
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
python -m pip install ./great_outdoors_devkit-0.6.2-py3-none-any.whl
go-devkit demo --root . --out regenerated
```

In Colab, select **Run all**. The thermal notebook uses the v0.6.2 release by default.
To use the bundled files instead, upload the wheel and sample ZIP to the
runtime working directory before running the cells.

For a damaged cache, replace the ZIP with a verified copy locally or run
`go-devkit download --task mini --overwrite --out /path/to/data`. A network
failure leaves the previous archive intact.

## Installation

```bash
# Core SDK (downloader, calibration, ontology, radar decoding, annotations, eval & audit CLI)
pip install git+https://github.com/unmannedlab/go-devkit.git

# Recommended extras
pip install "great-outdoors-devkit[bag,gdrive] @ git+https://github.com/unmannedlab/go-devkit.git"  # ROS 1 bag reading (no ROS needed) + Google Drive downloads
pip install "great-outdoors-devkit[torch] @ git+https://github.com/unmannedlab/go-devkit.git"       # PyTorch Dataset adapters
pip install "great-outdoors-devkit[viz] @ git+https://github.com/unmannedlab/go-devkit.git"         # Rerun 3D multimodal viewer
pip install "great-outdoors-devkit[mcap] @ git+https://github.com/unmannedlab/go-devkit.git"        # Patched ROS 2 / Foxglove MCAP export
pip install "great-outdoors-devkit[mcp] @ git+https://github.com/unmannedlab/go-devkit.git"         # Model Context Protocol (MCP) server for AI agents
pip install "great-outdoors-devkit[all] @ git+https://github.com/unmannedlab/go-devkit.git"         # Everything
```

## Quickstart CLI

For new downloads on POSIX, including bags and radar archives, choose a
filesystem that supports hard links. The devkit checks before starting a
transfer. If another process installs the same file first, the devkit
reuses it only after verifying the expected hash.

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

### Download one split, resume, and verify

Use go-devkit 0.5.0 or later. Install the wheel from the starter bundle
or run `python -m pip install -e .` in the checkout. Choose a data root
separate from any running bucket sync. Preview the exact destination and total payload size before
cache reuse with `--dry-run`. The preview makes no network requests.

```bash
go-devkit download --task thermal-segmentation --split val --out ./go_data --dry-run
go-devkit download --task thermal-segmentation --split val --out ./go_data
go-devkit verify --task thermal-segmentation --split val --root ./go_data --strict
```

`thermal-segmentation` is an alias for `lwir-seg-refined`. It includes the
projected labels and refined overrides. The validation split needs **72.0 MB**
of compressed data, compared with 445.5 MB for both complete ZIPs. The CLI
prints the new data root. Load that root with the default offline settings.

```python
from go_devkit.datasets import GOSegmentationDataset

ds = GOSegmentationDataset(
    "./go_data/splits/val", modality="lwir", split="val", refined_only=True
)
assert len(ds) == 172
```

Choose `train`, `val` or `test` with any annotation preset or `--annotation`.
Each split lives in its own directory under `splits/`. The CLI reads the
corresponding ranges from a local ZIP when present. If a range differs,
the CLI preserves the ZIP and fetches the remaining ranges separately.
The server must support exact HTTP byte ranges. The CLI stops on a full response to a
split request. It checks each range and the extracted file tree against the
[bundled index](https://github.com/unmannedlab/go-devkit/blob/v0.6.2/src/go_devkit/registry/annotation_ranges.json). To regenerate
the index from the four official ZIPs, run
`python examples/build_split_index.py /path/to/annotations_v2` in the source checkout.
Extraction uses temporary storage for compressed ranges and a working copy
of the archive. On filesystems without sparse files that copy can occupy
the full ZIP size. For multiple splits, downloading the full package once
may be more convenient.

```bash
# Select a sequence and request just its radar archive
go-devkit download -s 2025-01-24-09-44-24_newcal --no-bag --with-radar --out ./go_data

# Inspect and continue interrupted files under this root
go-devkit download --resume --dry-run --out ./go_data
go-devkit download --resume --out ./go_data

# Check installed files offline
go-devkit verify --root ./go_data
```

Rerunning the original download is the easiest way to finish a whole task,
including packages that never started. Bare `--resume` handles only pending
transfers. It tries all pending files and exits nonzero if any fail or
there is nothing to resume. If a replacement was interrupted while the
original still exists, select just that file and add `--overwrite`.
The devkit reuses checksum-matched archives. Only the explicit
`download --task calibrations --overwrite` command replaces customized
calibrations. Split downloads refuse to overwrite edited directories.

Direct downloads from the bucket retry transient failures up to three
attempts. Continuing a partial file requires the same source, length,
strong ETag and any recorded checksum. Without a usable validator the
affected file or range starts over. GO-Mini, the four v2 annotation ZIPs
and all 16 radar archives have SHA-256 checksums. All 17 bags support
resumable transfers. The devkit checks the ROS header and exact size,
but the ETag cannot verify the contents of your local copy. Camera, IMU
and LiDAR messages are packaged together in each bag.

`verify` checks registered files in the download layout. Add a task, sequence
or annotation selector to also catch missing files. It checks the full ZIP
for ordinary packages and every extracted file for split downloads. It does
not audit later edits inside ordinary full-package extractions. A missing,
incomplete or invalid file or an empty selection causes a nonzero exit.
Bags are reported as `unverified` after header and length checks. Add `--strict` to
fail on those too. The `bytes` field is the full payload size before cache
reuse, or `null` for unknown sizes. The `exists` field records destination
presence and does not imply verification.

## Fused trajectories and sensor calibration

[GO trajectories v4.0.0, 79 MB](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/trajectories/v4.0.0/GO_trajectories_v4.0.0.zip) · [SHA-256](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/trajectories/v4.0.0/GO_trajectories_v4.0.0.zip.sha256) · [Optional calibration YAML](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/calibration/v0.6.0/calib_refined.yaml)

These experimental poses cover 11 January 2025 recordings and six April 2024
recordings. Use them for development and qualitative analysis. Absolute accuracy
is unverified. All poses have scoring disabled. The GPS-based trajectory loader
and benchmark inputs remain separate.

```bash
go-devkit download --task trajectories --out ./go_data
go-devkit verify --task trajectories --strict --root ./go_data
go-devkit download --task calibrations --out ./go_data
```

The first command prints a directory containing `OPEN.html` for offline plots,
`recordings.csv`, masks, TUM files, a standalone reader and audit results.
The devkit checks the ZIP on download and verifies each data file as it is read.
A manual unzip also works if you pass the parent of `GO_trajectories_v4.0.0` as
`root`. No ROS bags are needed for this example.

```python
from go_devkit import Calibration
from go_devkit.trajectories import FusedTrajectory

name = "2025-01-24-13-07-50_newcal"
track = FusedTrajectory(name, root="./go_data")
for segment in track.segments:
    first = track.at_us(segment[0].epoch_us)
    print(first.epoch_us, first.xyz_m, first.xyzw, first.status, len(segment))

calib = Calibration.for_sequence(name, refined=True)
print(calib.get_transform(calib.reference_frame, "lester/lwir_front_link"))
print(calib.cameras["lwir"].shutter)
```

- Use the exact bag ID for both APIs. The trajectory reader also accepts the
  short labels in `recordings.csv`. `at_us` takes integer LiDAR header
  microseconds. Poses map `lester/ouster_center_link` into each campaign's own
  east, north, up frame in metres. See `frames.json` before comparing years.
- The default reader selects 64,786 preview poses. Set `include_diagnostic=True`
  to include 95,371 more estimates with warnings. The TUM files contain both.
  All 635 damaged headers remain empty. Draw each segment separately.
  `track.dense(i)` iterates the nominal 100 Hz model for segment i.
  Gaps remain open. Never use model samples as verified point firing times.
- The calibration overlay ([SHA-256](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/calibration/v0.6.0/calib_refined.yaml.sha256))
  is bundled in the wheel. Use `refined=True` explicitly. The default uses the
  original campaign files. Read `calib.raw["refinement"]` for recording versus
  campaign estimates. Radar height and tilt, IMU translation and accelerometer
  axes were outside the fit. April LiDAR row errors can bias camera estimates.
  The optional point correction in the trajectory ZIP applies only to raw points.
  See [motion compensation](#motion-compensation-and-rolling-shutter) for timing.

## Continuous trajectories

[Explore all 17 tracks](https://unmannedlab.org/the-great-outdoors-dataset/trajectories/continuous/) · [Download v4.2.0](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/trajectories/v4.2.0/GO_continuous_v4.2.0.zip) · [SHA-256](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/trajectories/v4.2.0/GO_continuous_v4.2.0.zip.sha256)

For visualization and development, use the optional `continuous` task.
It preserves all V4 estimates and adds 12,857 flagged poses, including the
Route 1 companion. Each recording has its own CSV and TUM. Sampling is
approximately 10 Hz. **All scoring is disabled.**

```bash
go-devkit download --task continuous --out ./go_data
go-devkit verify --task continuous --strict --root ./go_data
```

```python
from go_devkit.trajectories import continuous_poses

track = continuous_poses("morning2", root="./go_data")
for p in track:
    print(p.epoch_us, p.xyz_m, p.xyzw, p.source, p.quality, p.notes)
```

Use a short label from `recordings.csv` or the full bag name. Keep `poses.csv` for the
original warnings, especially in the damaged 82.7 s Morning 2 section, the 3.1 s
Route 2 reversal and the last 181 s of Route 1 without further map constraints.
`source == "v4_scan"` identifies the original estimates. Filtering to these restores
gaps. The `trajectories` task and `FusedTrajectory` keep their original masks and
intervals. The previous Route 1 download remains available separately.

## Continuous Route 1 morning

[Open the viewer](https://unmannedlab.org/the-great-outdoors-dataset/trajectories/route1/) · [Download v4.1.0](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/trajectories/v4.1.0/GO_route1_continuous_v4.1.0.zip) · [SHA-256](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/trajectories/v4.1.0/GO_route1_continuous_v4.1.0.zip.sha256)

For `route1_morning_2024-04-23-08-24-52.bag`, this optional companion keeps all
6,845 V4 scan poses and adds 11,870 estimates across gaps and after LiDAR
stops. Use the separate download for visualization and development only.
All rows have `scoring=0`. The final 181 seconds have no further radar map
constraint and can drift.

```bash
go-devkit download --task route1-continuous --out ./go_data
go-devkit verify --task route1-continuous --strict --root ./go_data
```

In the printed folder, read `poses.csv` for source and quality flags or run
`python example.py`. The `route1.tum` file omits flags. The `trajectories` task
and `FusedTrajectory` keep the original V4 intervals and masks.

## Upgrading to 0.6.2

Use the [release notes](RELEASE.md) to check changes to synchronized radar
and GPS timing. The default calibration still uses the campaign YAMLs.
Verified GO-Mini and annotation downloads remain usable.

The January YAML uses schema 2. Install this checkout with
`python -m pip install -e .` or use the 0.6.2 wheel. Refresh a dataset root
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

### Motion compensation and rolling shutter

No sensor on the robot captures instantly. A LiDAR scan takes 0.1 s, a radar sweep 0.25 s, and the
thermal camera reads its rows one after another (about 16 ms per frame). The RGB cameras behave as
global shutters.

```python
from go_devkit import (
    Calibration, GOSequence, deskew_lidar, densify_with_gyro, project_world_to_rectified,
)
from go_devkit.geometry import T_OPTICAL_FROM_FLU

calib = Calibration.for_sequence("2025-01-24-13-07-50_newcal", refined=True)
seq = GOSequence("2025-01-24-13-07-50_newcal", root="./go_data", calib=calib)

# trajectory: LiDAR odometry on the LiDAR point clock. The gyro fills in the motion between poses.
# The gyro is mounted upside down: without R_lidar_imu its rates would make things worse.
fast = densify_with_gyro(
    trajectory, gyro_times_s, gyro_rad_s,
    R_lidar_imu=calib.get_transform(calib.reference_frame, "lester/imu_link")[:3, :3],
    gyro_delay_s=-calib.imu_time_offset_s,      # the MicroStrain reports about 5 ms late
)
for frame in seq.iter_lidar():
    points = deskew_lidar(frame.xyz, frame.timestamp_s + frame.time_offsets_s, fast)

lwir = calib.cameras["lwir"]                   # focal lengths and row timing
uv, depth, valid = project_world_to_rectified(
    points_world, fast,
    T_OPTICAL_FROM_FLU @ calib.get_transform("lester/lwir_front_link", calib.reference_frame),
    lwir.intrinsics(camera_info), image_stamp_s, lwir.shutter,
)
```

`refined=True` is opt-in. It replaces published values by estimates made on the recordings
themselves: camera poses, focal lengths and clocks, the thermal camera's row readout, the radar
mount, clock and range model, the GPS antenna position and clock, and the IMU rotation and clock.
Mounts are bolted down, so a recording that could not determine one gets the campaign estimate.
Clocks belong to a recording and are fitted on it wherever it can determine them.
`calib.raw["refinement"]` lists `source` and `clock_source` (`recording` or `campaign`) for every
sensor, with uncertainties and held-out errors. Its top-level `campaign_estimates` (in
`registry/calib_refined.yaml`) holds one calibration per campaign. Limits:

- The time offsets lead to the clock of the LiDAR *points*. Do not mix them with odometry that
  stamps a whole scan with its start time.
- The trajectory fit cannot see the height of the GPS antenna. The file carries a value measured
  from the LiDAR's view of the antenna housing and a photo of the vehicle (-0.26 ± 0.02 m in both
  campaigns), with `height_sigma_m` and `height_source`.
- Camera and IMU clocks are not applied for you. Pass `calib.cameras[name].shutter` to the
  projection and `-calib.imu_time_offset_s` to `densify_with_gyro`, as above.
- `GOSequence.read_camera_intrinsics()` returns the refined focal lengths, so exports made with a
  refined calibration carry them. The camera clocks are not written into exports.
- `RadarScan.to_cartesian` applies the radar range offset only when you pass
  `range_offset_m=calib.radar_specs.range_offset_m`.


## PyTorch batches

Install this checkout with `python -m pip install -e '.[torch]'`. In the starter,
install the bundled wheel and PyTorch as described in [the release notes](RELEASE.md).
Both loaders work offline by default. To try one task, run its example with
`download=True` (new since v0.3.0). This fetches the required v2 annotation
ZIPs during dataset construction, before the DataLoader starts its workers.
Each ZIP contains all three splits. The loader selects the requested split
locally. For smaller transfers, use the [single-split CLI](#download-one-split-resume-and-verify) first. Neither loader fetches ROS bags, radar data or calibrations.

| Task | Approximate first download |
| --- | ---: |
| RGB segmentation | 1.59 GB |
| Projected thermal segmentation | 443 MB |
| Refined or mixed thermal segmentation | 443 MB base + 2.3 MB masks |
| RGB captions | 782 MB |

**Thermal segmentation** (CPU)

```python
from torch.utils.data import DataLoader
from go_devkit.datasets import GOSegmentationDataset

thermal = GOSegmentationDataset(
    "./go_data", modality="lwir", split="train",
    refined_only=True, as_torch=True, download=True,
)
batch = next(iter(DataLoader(thermal, batch_size=2)))
assert batch["image"].shape == (2, 1, 512, 640)
assert batch["mask"].shape == (2, 512, 640)
assert batch["is_refined_mask"].all()
```

**RGB captions** (separate download)

```python
from torch.utils.data import DataLoader
from go_devkit.datasets import GOCaptionDataset

captions = GOCaptionDataset("./go_data", split="train", as_torch=True, download=True)
texts = next(iter(DataLoader(captions, batch_size=2)))["short_caption"]
```

The downloader checks package sizes and SHA-256 hashes. Extraction uses a
private copy of the ZIP, so allow temporary space for one extra archive.
The extraction marker records the source hash even when you first open a
local ZIP offline. Later runs can reuse the folder after you remove the ZIP.
The marker cannot detect later edits to individual files.

**Upgrading a v0.3.0 cache.** Keep the original ZIP beside its extraction.
For a filename-only marker, the devkit verifies the ZIP and compares a fresh
temporary extraction with your files before reusing them. It leaves the old
folder unchanged. This check repeats on each opt-in call. If the base
matches, the refined thermal preset needs only the missing 2.3 MB of masks.
If the original ZIP is missing, restore it beside the unchanged extraction.
If you have edited the files, select a clean root for a fresh download.

For custom data or an explicit `package_dir` or `refined_mask_dir`, leave
`download=True` off. The CLI also refuses to replace unverified extractions
by default. Keep active bucket syncs and automatic downloads in separate
roots.

Use `refined_only=True` for the 453 training images with refined masks, or
`use_refined_lwir=True` to keep all 1,888 training frames and use projected
masks where refinements are missing. The default uses projected masks.
Refinement options require `modality="lwir"`. For a custom package, pass
`refined_mask_dir` pointing to the mask tree. Bare `lwir` and `rgb` folders
are allowed in this tree. Explicit image folders such as `images/` are excluded.
Refinements match by split and filename stem. Explicit split folders inside
the package take priority. Otherwise the nearest enclosing `train`, `val`
or `test` folder supplies the split, even when loading from a subdirectory.
Without split labels, IDs must be unique across the entire source, including
images missing a projected mask and incomplete manifest entries.

**Changes since v0.3.0** — Caption images now support `as_torch=True`, and
segmentation transforms run before tensor conversion. Defaults still return PIL
images. Tensor mode requires an image for every caption. Supply PIL images,
NumPy arrays (HW or HWC) or tensors (HW or CHW). The result is float32 CHW.
Byte images are divided by 255. Floating-point values retain their scale.
Apply the same geometric transform to the image and its mask, using nearest
neighbor for masks. Mask IDs are returned as int64 HW, with void at ID 0 in GO23.

## Train a thermal segmentation model on CPU

This [offline example](examples/train_thermal.py) uses the v2 thermal images
and refined masks. Install the devkit with PyTorch as above. Set
`GO_DATA_ROOT` to the local directory containing `annotations/` or
`annotations_v2/`. The script checks the refined sample counts and session
assignments. It needs the full thermal packages for these splits. GO-Mini
contains only a small training sample.

```bash
# One optimizer update on eight training images, with no files written
python examples/train_thermal.py --smoke

# Five epochs per seed and final validation. Choose a new output directory.
python examples/train_thermal.py --out ./go-thermal
```

Both commands also accept `--root PATH` and `--threads N` (default 4).
The full run saves `seed-0.pt`, `seed-1.pt`, `seed-2.pt` and `results.json`.
Each checkpoint is a PyTorch state dictionary for `ThermalNet(23)`.
The JSON includes training losses, per-class IoUs, validation pixel counts,
timings, software versions and peak process memory where available. Pixel
counts include void targets. The loss and evaluation metrics ignore them.

**Protocol.** Train from scratch on 453 refined frames. The two-level
encoder-decoder has 29,679 parameters and takes one thermal channel in
[0, 1]. Resize images to 160 × 128 with antialiased bilinear interpolation
and training labels with nearest-neighbor sampling. Shuffle each epoch.
Use batches of eight, Adam at 0.001 and unweighted cross-entropy ignoring
void (ID 0). After epoch five, bilinearly upsample all 23 logits to 640 × 512
before argmax. Accumulate one devkit confusion matrix per seed over the 172
validation frames. Include nonvoid classes with nonzero union. The 150 test
frames are held out.

**[Local reference run](examples/thermal_results.json)** on a Ryzen Threadripper
9960X with four CPU threads, Python 3.12.13 and PyTorch 2.10.0+cpu. All data was
already local. The reference run used go-devkit 0.4.0.

| Seed | Validation mIoU | Pixel accuracy | Training | Validation |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 8.53% | 51.91% | 12.29 s | 5.00 s |
| 1 | 11.67% | 73.77% | 12.63 s | 5.62 s |
| 2 | 11.65% | 67.63% | 12.28 s | 4.93 s |

Mean validation mIoU was **10.62%** with a sample standard deviation of
**1.81 percentage points**. Only grass, trees, sky and snow achieved positive
IoU. The other 15 evaluated classes scored zero. Puddle, mud and rubble had
zero union and appear as `null`. Snow IoU ranged from 0.16% to 62.98% across
seeds. Use this example to check the training pipeline. It performs poorly
on most classes.

The smoke command took 4.2 s. The full command took 59.8 s including startup
and peaked at 781 MiB of process memory. The JSON times start after imports.
Timings and scores may vary across hardware and PyTorch versions.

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
