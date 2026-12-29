# go-devkit 0.6.0 · Fused trajectories and per-recording calibration

Explore [GO trajectories v4.0.0](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/trajectories/v4.0.0/GO_trajectories_v4.0.0.zip) for 17 recordings without downloading ROS bags. The 79 MB archive includes interactive offline plots, scan poses, separate 100 Hz TUM files, masks and an audit. Use these estimates for development and qualitative analysis. All scoring is disabled.

## Get started

Install the [wheel](https://github.com/unmannedlab/go-devkit/releases/download/v0.6.0/great_outdoors_devkit-0.6.0-py3-none-any.whl) in a Python 3.10+ environment. The [GO-Mini starter](https://github.com/unmannedlab/go-devkit/releases/download/v0.6.0/go-mini-starter-0.6.0.zip) also includes the wheel. Trajectories download separately.

```bash
python -m pip install ./great_outdoors_devkit-0.6.0-py3-none-any.whl
go-devkit download --task trajectories --out ./go_data
go-devkit verify --task trajectories --strict --root ./go_data
go-devkit download --task calibrations --out ./go_data
```

Open `OPEN.html` in the printed trajectory directory. The [reader examples](https://github.com/unmannedlab/go-devkit/blob/v0.6.0/README.md#fused-trajectories-and-sensor-calibration) show how to select a recording and its calibration.

## Compatibility

- `FusedTrajectory` exposes 64,786 preview poses by default. Opt in to 95,371 additional diagnostic estimates. Keep the 157 physical intervals separate. The 635 damaged headers remain excluded. GPS-based exports and benchmark inputs stay separate.
- The [optional calibration](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/calibration/v0.6.0/calib_refined.yaml) includes camera, radar, GPS and IMU estimates tied to LiDAR. Choose `Calibration.for_sequence(name, refined=True)`. The original campaign YAMLs and default calibration selection remain unchanged.
- Radar synchronization uses measured row times where available. With synchronization enabled, sweeps that cannot be timed may be skipped and stale rows masked. GPS timing and radar selection in synchronized frames can differ from 0.5.0. Pin the earlier version to reproduce earlier preprocessing.
- A full bucket sync now includes the versioned trajectory ZIP. Run the trajectories task once to verify and unpack it. Existing GO-Mini and annotation downloads remain usable.
