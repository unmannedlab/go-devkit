# go-devkit 0.6.2 · Continuous tracks for all 17 recordings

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

## Existing scan trajectories

Explore [GO trajectories v4.0.0](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/trajectories/v4.0.0/GO_trajectories_v4.0.0.zip) for 17 recordings without downloading ROS bags. The 79 MB archive includes interactive offline plots, scan poses, separate 100 Hz TUM files, masks and an audit. Use these estimates for development and qualitative analysis. All scoring is disabled.

## Get started

Install the [wheel](https://github.com/unmannedlab/go-devkit/releases/download/v0.6.2/great_outdoors_devkit-0.6.2-py3-none-any.whl) in a Python 3.10+ environment. The [GO-Mini starter](https://github.com/unmannedlab/go-devkit/releases/download/v0.6.2/go-mini-starter-0.6.2.zip) also includes the wheel. Trajectories download separately.

```bash
python -m pip install ./great_outdoors_devkit-0.6.2-py3-none-any.whl
go-devkit download --task trajectories --out ./go_data
go-devkit verify --task trajectories --strict --root ./go_data
go-devkit download --task calibrations --out ./go_data
```

Open `OPEN.html` in the printed trajectory directory. The [reader examples](https://github.com/unmannedlab/go-devkit/blob/v0.6.2/README.md#fused-trajectories-and-sensor-calibration) show how to select a recording and its calibration.

## Compatibility

- `FusedTrajectory` exposes 64,786 preview poses by default. Opt in to 95,371 additional diagnostic estimates. Keep the 157 physical intervals separate. The 635 damaged headers remain excluded. GPS-based exports and benchmark inputs stay separate.
- The [optional calibration](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/calibration/v0.6.0/calib_refined.yaml) includes camera, radar, GPS and IMU estimates tied to LiDAR. Choose `Calibration.for_sequence(name, refined=True)`. The original campaign YAMLs and default calibration selection remain unchanged.
- Radar synchronization uses measured row times where available. With synchronization enabled, sweeps that cannot be timed may be skipped and stale rows masked. GPS timing and radar selection in synchronized frames can differ from 0.5.0. Pin the earlier version to reproduce earlier preprocessing.
- A full bucket sync now includes all three versioned trajectory ZIPs. Run the corresponding task to verify and unpack each one. Existing GO-Mini and annotation downloads remain usable.
