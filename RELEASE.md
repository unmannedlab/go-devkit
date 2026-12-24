# go-devkit 0.3.0 · Calibration by recording

**Using January 2025 data?** Version 0.2.0 used one camera profile for the entire campaign. Version 0.3.0 selects the camera and Ouster transforms by exact bag filename. Keep the `_newcal` suffix when present. Regenerate affected projections and exports before comparing results.

## Try it without ROS

[Download the starter](https://github.com/maskjp/go-devkit/releases/download/v0.3.0/go-mini-starter-0.3.0.zip), extract it, then open either page locally.

- **calibration.html** lets you move a divider between two LiDAR projections. On the included stationary stereo pair, median epipolar error falls from 10.51 to 0.83 pixels across 419 matches. Thermal accuracy remains uncertain.
- **go-demo/index.html** compares projected and manually refined thermal labels in 12 spring and winter scenes. [Open the thermal notebook in Colab](https://colab.research.google.com/github/maskjp/go-devkit/blob/v0.3.0/notebooks/01_thermal_labels.ipynb).

Both notebooks and their inputs are included. For the calibration example alone, download `02_calibration.ipynb` and `go-calibration-v1.npz` to the same directory. The browser viewers work offline. Running notebooks requires a Jupyter kernel with the devkit and dependencies installed.

## Upgrade an existing dataset

Use Python 3.10 or later. From the extracted starter, run

```bash
python -m pip install ./great_outdoors_devkit-0.3.0-py3-none-any.whl
go-devkit download --task calibrations --out /path/to/data
```

The refresh replaces the exact v0.2.0 winter file. It preserves other local edits and symlinks by default. Review warnings before overwriting custom files. Use `seq.calib` with a local recording or `Calibration.for_sequence(source_filename)` for metadata. For a renamed clip, pass the source calibration explicitly.

All five January 24 rewrites match the same ten published static transforms. The January 23 runs at 16:57 and 17:19 record a different Ouster origin. Whether the sensor physically moved remains unresolved. Camera timestamps and the campaign GPS and radar fits are unchanged.

## Export changes

- KITTI pairs each recorded camera matrix with its own LiDAR transform. Use `Tr_right` with `P3` and `Tr_lwir` with `P_lwir`. The individual camera matrices do not encode the stereo baseline.
- KITTI `poses.txt` contains LiDAR poses relative to the first LiDAR frame by default, or in ENU with `rebase_to_first=False`. Do not apply `Tr` to these poses.
- Use separate KITTI and Oxford directories. Both formats write `metadata.json`, so even `--overwrite` refuses to mix them. Regenerate any mixed exports from the original inputs in fresh directories.
- Oxford exports retain clock metadata. Keep `metadata.json` next to `radar/` when repackaging a LiDAR-clock export. Allow temporary space on the destination filesystem for replacement, including when exporting directly to a mounted directory.

Use `SHA256SUMS` to verify downloads. [Dataset and attribution](https://unmannedlab.org/the-great-outdoors-dataset/) · Data and derived examples under CC BY-NC-SA 3.0 · Code under Apache 2.0
