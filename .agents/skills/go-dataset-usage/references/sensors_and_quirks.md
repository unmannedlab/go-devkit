# GO Dataset Sensor Reference & Known Quirks

## Sensor Topics (ROS 1 Bags)
| Modality | Topic | Rate | Frame | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Ouster OS1-64 LiDAR | `/lester/lidar_points` | 10 Hz | `lester/ouster_center_link` | Reference frame (X fwd, Y left, Z up) |
| RGB Stereo Left | `/lester/stereo_left/image_rect_color/compressed` | ~30 Hz | `lester/stereo_left_optical_frame` | Basler acA1920-50gc |
| RGB Stereo Right | `/lester/stereo_right/image_rect_color/compressed` | ~30 Hz | `lester/stereo_right_optical_frame` | Basler acA1920-50gc |
| RGB Rear Center | `/lester/rear_center/image_rect_color/compressed` | ~30 Hz | `lester/rear_center_optical_frame` | Basler acA1920-50gc |
| LWIR Thermal | `/lester/lwir_front/image_rect/compressed` | ~30 Hz | `lester/lwir_front_optical_frame` | FLIR Boson 640 |
| Navtech Radar | `/Navtech/FFTData` or Oxford `.bag.tar.gz` | 4 Hz | `navtech` | `400x6011` uint8 PNG, `0.0438 m/bin`, CW |
| RTK GPS (primary) | `/lester/fix` | 4 Hz | `gps` | SparkFun RTK Facet; present in all 17 bags |
| Filtered IMU | `/lester/imu/data` | ~200 Hz | `lester/imu_link` | MicroStrain 3DM-GX5-AHRS |
| Ouster IMU | `/lester/ouster_center/imu` | 100 Hz | `lester/os_imu` | Embedded LiDAR IMU |

The table uses recorded header frames. The calibrated GPS child in the devkit is
`lester/rtk_gps_link`. Use the corresponding camera `*_link` with
`T_OPTICAL_FROM_FLU` to project points into an optical frame.

## Known Data Health Caveats
- Check the IMU orientation covariance. A first entry of -1 means orientation is unavailable.
- The January 24 09:44 rewrite has five zero-stamped left images. Receive time can put these after the following frame.
- A nominal radar sweep spans 250 ms. Missing sweeps can make intervals longer. Use valid rows and corrected filenames for timing.
- **2024 campaign** (`route1_morning_*`, `tamu_full_*`): Partial LiDAR packet loss across runs; `tamu_full_stack_ravine_run_1` has no polar radar archive.
- **2025-01-23 morning** (`11-44-47`, `12-37-23`, `12-43-56`): Radar timestamp drift + partial radar packet loss.
- **2025-01-23 afternoon** (`16-57-14`, `17-19-16`) and 2024 drifted runs (`high_speed_run_1`, `morning_run_2`, `route1_morning`): Radar header timestamps drifted relative to bag receive time; `RadarArchive` automatically applies `registry/radar_sync/*_radar_sync.csv`.
- **2025-01-24-09-44-24_newcal**: Unsynced polar archive contains extra out-of-bag PNGs (`6921 -> 3166`); `RadarArchive` filters them out automatically using its sync CSV.
- **2025-01-24-* clean set**: Best sequences for full-sensor (LiDAR + Radar + RGB + LWIR + RTK GPS) odometry/SLAM benchmarking.
