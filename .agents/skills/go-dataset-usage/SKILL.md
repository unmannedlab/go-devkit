---
name: go-dataset-usage
description: >-
  Use this skill when loading, downloading, synchronizing, calibrating, or building
  training/inference pipelines on The Great Outdoors (GO) Multimodal Off-Road Dataset
  (Ouster OS1-64 LiDAR, 3x RGB, FLIR Boson LWIR, Navtech CTS350-X radar, RTK GPS,
  23-class semantic masks, and human-refined captions).
---

# Using The Great Outdoors (GO) Dataset with `go-devkit`

Follow this workflow whenever a user wants to download, inspect, synchronize, or load data from the GO Dataset.

## Step 1: Discover Sequences & Local Availability
1. Check what is already downloaded locally before downloading large files:
   ```bash
   go-devkit agent inspect-local
   ```
2. Query sequence metadata, campaign (`2024` vs. `2025`), and known sensor issues:
   ```bash
   go-devkit info --json
   go-devkit info <sequence_id>
   ```
   Consult [sensors_and_quirks.md](./references/sensors_and_quirks.md) for topic names, frame IDs, and known hardware caveats.

## Step 2: Download Only What Is Needed
Use task presets so calibration and radar sync CSVs are provisioned automatically:
- RGB semantic segmentation: `go-devkit download --task rgb-seg`
- LWIR segmentation (projected): `go-devkit download --task lwir-seg`
- LWIR segmentation (refined masks, Drive): `go-devkit download --task lwir-seg-refined`
- Off-road captions: `go-devkit download --task caption`
- Clean winter odometry bags: `go-devkit download --task odom-clean`
- Specific sequence + radar: `go-devkit download -s <seq_id> --with-radar`

Note: 12 of the 17 raw bags and `lwir_segmentation_refined` are hosted on Google Drive and require `pip install 'great-outdoors-devkit[gdrive]'`.

## Step 3: Load Sensors Correctly in Python
- **Calibration**: Always resolve by sequence name (`Calibration.for_sequence(seq)`), never hardcode extrinsics.
- **Multimodal sequences**: Use `GOSequence(seq_name, root=...)` to stream synced LiDAR, RGB, LWIR, and radar without ROS 1 (`pip install 'great-outdoors-devkit[bag]'`).
- **Radar**: Always read via `RadarArchive` so timestamp drift CSVs (`radar_sync/*.csv`) are applied automatically (with auto-detection if the archive was already re-stamped). Use `deskew_radar_to_lidar()` for motion-compensated points.
- **Segmentation / Captions**: Use `GOSegmentationDataset` (supports `label_space="go23" | "traversability" | "rellis3d"` and `use_refined_lwir=True`) and `GOCaptionDataset`.

## Verification
Confirm calibration & data loading before starting training or SLAM runs:
```bash
python -c "from go_devkit import Calibration, Ontology; c = Calibration.for_sequence('2025-01-24-09-44-24_newcal'); print(c.summary_dict(), Ontology.load().num_classes)"
```
