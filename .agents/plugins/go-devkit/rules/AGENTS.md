# The Great Outdoors (GO) Dataset — Agent Guide (`AGENTS.md`)

Use `go_devkit` / `go-devkit` instead of writing ad-hoc ROS bag, radar PNG, or calibration parsers.

## Non-Negotiable Dataset Invariants
1. **Two physical sensor campaigns (`2024` vs. `2025`)**: Physical mounting (`ouster_center_link`, Navtech radar, RTK GPS) changed between April 2024 and January 2025. Always resolve calibration via `Calibration.for_sequence(seq_name)` rather than hardcoding extrinsics.
2. **Primary GPS topic**: Always use `/lester/fix` (4 Hz SparkFun RTK Facet, present in all 17 bags) with calibrated `lever_arm_in_lidar_xyz_m` and `time_offset_s` (`t_lidar = t_gps + dt`). Do **not** use `/lester/ublox/fix` (1 Hz standard GPS, missing on some Jan 23 bags).
3. **Navtech Radar synchronization & deskewing**:
   - Polar PNGs are `400 x 6011` uint8 (11 Oxford header bytes + 6000 bins @ `0.0438 m/bin`, clockwise 4 Hz, sweep-end microsecond filenames).
   - Always load via `RadarArchive` so drifted Jan 23 / 2024 archives are auto-remapped via `radar_sync/*.csv` (and already-synced archives are auto-detected without double-shifting).
   - Always apply SE(3) sweep deskewing across the 0.25 s scan (`t_lidar(row_i) = t_png + dt_png + (i / 399) * 0.25`) using `deskew_radar_to_lidar()`.
4. **Known sensor health caveats**:
   - All **2024** sequences have partial LiDAR packet loss (`known_issues: [lidar_partial_loss]`).
   - `2025-01-23-11-44-47`, `12-37-23`, and `12-43-56` have partial radar packet loss.
   - `tamu_full_stack_ravine_run_1_2024-04-23-12-21-36` has no polar radar archive.
   - For clean full-sensor winter benchmarking, use the `clean_winter_full` track (`2025-01-24-*`).
5. **LWIR annotations**: Both projected masks (`lwir_segmentation`) and higher-quality refined masks (`lwir_segmentation_refined`) are registered; prefer `use_refined_lwir=True` / `--task lwir-seg-refined` when evaluating fine thermal boundaries.

## Key CLI Commands
- Inspect sequences & caveats: `go-devkit info --json`
- Scan local data root: `go-devkit agent inspect-local`
- Download task data: `go-devkit download --task <rgb-seg|lwir-seg|lwir-seg-refined|caption|odom-clean>`
- Evaluate: `go-devkit eval {seg|odom|caption|validate}`
- Export / visualize: `go-devkit export {gt-traj|kitti|oxford|mcap}` | `go-devkit viz <seq>`
- MCP server: `go-devkit agent mcp`
