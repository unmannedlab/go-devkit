---
name: go-data-export-viz
description: >-
  Use this skill when converting GO Dataset ROS 1 bags or radar archives to KITTI,
  Oxford Radar RobotCar, or patched MCAP (Foxglove/ROS 2) formats, or when launching
  synchronized multimodal 3D visualizations with Rerun.
---

# Exporting & Visualizing GO Dataset Sequences

## Export Formats
1. **KITTI layout** (`velodyne/*.bin`, `poses.txt`, `times.txt`, optional `image_2/` & `lwir/`):
   ```bash
   go-devkit export kitti 2025-01-24-09-44-24_newcal -o ./kitti_seq --stride 1 --images
   ```
2. **Oxford Radar RobotCar layout** (synced `400x6011` polar PNGs with patched 8-byte uint64 row timestamps, `radar.timestamps`, and RTK GT):
   ```bash
   go-devkit export oxford 2025-01-23-16-57-14 -o ./oxford_seq
   ```
3. **Patched Foxglove / ROS 2 MCAP** (bakes calibrated `calib_2024.yaml`/`calib_2025.yaml` `/tf_static` and time-corrected RTK GPS into `.mcap`; requires `pip install 'great-outdoors-devkit[mcap]'`):
   ```bash
   go-devkit export mcap 2025-01-24-09-44-24_newcal -o ./2025-01-24-09-44-24.mcap
   ```

## Synchronized Multimodal Visualization (Rerun)
Requires `pip install 'great-outdoors-devkit[viz]'`:
- Interactive GUI:
  ```bash
  go-devkit viz 2025-01-24-09-44-24_newcal --start 60 --duration 90 --stride 2
  ```
- Save portable `.rrd` recording (e.g., for headless servers or embedding on the dataset webpage):
  ```bash
  go-devkit viz 2025-01-24-09-44-24_newcal --start 60 --duration 60 --save-rrd preview.rrd
  ```

## Verification
Verify exported outputs by checking `metadata.json` (KITTI/Oxford) or opening the `.mcap` in Foxglove Studio / `.rrd` in Rerun Viewer.
