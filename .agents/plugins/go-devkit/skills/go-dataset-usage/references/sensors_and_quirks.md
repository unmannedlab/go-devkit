# GO Dataset Sensor Reference & Known Quirks

## Sensor Topics (ROS 1 Bags)
| Modality | Topic | Rate | Frame | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Ouster OS1-64 LiDAR | `/lester/lidar_points` | 10 Hz | `lester/ouster_center_link` | Reference frame (X fwd, Y left, Z up) |
| RGB Stereo Left | `/lester/stereo_left/image_rect_color/compressed` | ~20 Hz | `lester/stereo_left_link` | Basler acA1920-50gc |
| RGB Stereo Right | `/lester/stereo_right/image_rect_color/compressed` | ~20 Hz | `lester/stereo_right_link` | Basler acA1920-50gc |
| RGB Rear Center | `/lester/rear_center/image_rect_color/compressed` | ~20 Hz | `lester/rear_center_link` | Basler acA1920-50gc |
| LWIR Thermal | `/lester/lwir_front/image_rect/compressed` | ~30 Hz | `lester/lwir_front_link` | FLIR Boson 640 |
| Navtech Radar | `/Navtech/FFTData` or Oxford `.bag.tar.gz` | 4 Hz | `navtech` | `400x6011` uint8 PNG, `0.0438 m/bin`, CW |
| RTK GPS (primary) | `/lester/fix` | 4 Hz | `lester/rtk_gps_link` | SparkFun RTK Facet; present in all 17 bags |
| Filtered IMU | `/lester/imu/data` | ~100 Hz | `lester/imu_link` | MicroStrain 3DM-GX5-AHRS |
| Ouster IMU | `/lester/ouster_center/imu` | 100 Hz | `lester/os_imu` | Embedded LiDAR IMU |

## Known Data Health Caveats
- **2024 campaign** (`route1_morning_*`, `tamu_full_*`): Partial LiDAR packet loss across runs; `tamu_full_stack_ravine_run_1` has no polar radar archive.
- **2025-01-23 morning** (`11-44-47`, `12-37-23`, `12-43-56`): Radar timestamp drift + partial radar packet loss.
- **2025-01-23 afternoon** (`16-57-14`, `17-19-16`) and 2024 drifted runs (`high_speed_run_1`, `morning_run_2`, `route1_morning`): Radar header timestamps drifted relative to bag receive time; `RadarArchive` automatically applies `registry/radar_sync/*_radar_sync.csv`.
- **2025-01-24-09-44-24_newcal**: Unsynced polar archive contains extra out-of-bag PNGs (`6921 -> 3166`); `RadarArchive` filters them out automatically using its sync CSV.
- **2025-01-24-* clean set**: Best sequences for full-sensor (LiDAR + Radar + RGB + LWIR + RTK GPS) odometry/SLAM benchmarking.
