# GO-Mini v2

The archive contains six April 2024 and six January 2025 training examples.
Each includes RGB and thermal imagery, an RGB mask, projected and refined
thermal masks, and short and long captions. The original labels are sparse GO
IDs. The Python loader maps them to contiguous GO23 indices.

[The selection](../examples/mini_pairs.csv) uses unique timestamps within
10 ms in the same training session. Images were reviewed side by side for scene
correspondence and variety. The two cameras have different viewpoints. Avoid
pixel-wise comparison of RGB and thermal imagery without registration.

## Rebuild

From an editable devkit checkout with the four original v2 ZIPs in
`/path/to/data/annotations_v2` or `/path/to/data/annotations`, run

```bash
python examples/build_mini.py /path/to/data --out /tmp/go-mini-v2.zip
sha256sum /tmp/go-mini-v2.zip
```

Expected size is 7,489,098 bytes. The SHA-256 digest is
`3fa3d94b148d99e73f3ad35a25b248043353c0b11b7a84f860861a618401f991`.
The v0.4.0 ZIP updates only the repository link in `NOTICE.txt`. Its 84 data
files and manifest match the earlier GO-Mini v2 ZIP. Existing verified
copies remain usable without downloading the sample again.

The builder verifies the source hashes, training sessions and time differences.
The archive contains a manifest with the original timestamps in nanoseconds,
session IDs, source archives and individual file sizes and checksums. Paths
under each annotation directory preserve the source split and filename.

## Attribution

The examples are selected from [The Great Outdoors dataset](https://unmannedlab.org/the-great-outdoors-dataset/),
Peng Jiang et al., Texas A&M University and DEVCOM Army Research Laboratory,
[IEEE IV 2026](https://doi.org/10.1109/IV66570.2026.11623979).
The images, masks and captions are unchanged and distributed under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
The devkit code uses the [Apache 2.0 license](../LICENSE).

## Build the starter bundle

From the repository root, run `uv build` and then
`uv run python examples/build_starter.py`. The ZIP under `dist/` includes the
wheel, both samples and notebooks, attribution, gallery, calibration viewer,
CPU training script and reference metrics.
The wheel itself excludes all sample images. Before publishing the v0.5.0 tag,
verify that the release commit includes both samples, both notebooks and the
training files in `examples/`.
After publishing, test an empty-cache wheel install and Colab run against that tag.

## Calibration example

`go-calibration-v1.npz` is separate from the 12 GO-Mini training scenes.
It contains a stationary example from the original `2025-01-24-09-44-24.bag`
at LiDAR header time 1737730246.217393 s. The notebook tests both that
file’s profile and the `_newcal` profile on identical inputs. Load it with
`numpy.load(path, allow_pickle=False)`. The default example uses the bundled
file and requires no ROS software. View the saved outputs or install the
devkit in a Jupyter kernel and run all cells.

The sample includes decoded rectified left and right RGB and thermal images,
their recorded P matrices and header times in seconds, the scan header time,
and forward XYZ in meters in the Ouster center frame. The forward filter uses
2 < x < 40 m and |y| < 0.85x. The last array contains left and right pixel
coordinates (uL, vL, uR, vR) from SIFT, a 0.70 ratio test and MAGSAC with
a 1.5 px threshold. Neither pose was used to select the matches. The selection
illustrates one pair and does not establish general calibration accuracy.

To rebuild from the original recording, install the devkit with the `bag`
extra and OpenCV with SIFT and USAC support. From the checkout, run

```bash
python examples/build_calibration_sample.py /path/to/2025-01-24-09-44-24.bag --out /tmp/go-calibration-v1.npz
sha256sum /tmp/go-calibration-v1.npz
```

The bundled file is 8,352,141 bytes with SHA-256
`089657cb4b69e531addb1f92b1daa6c7c0b94fcc6971ba86a18c5bd76335adab`.
Feature selection and image decoding can vary by build. For a new version,
inspect the matches and recompute the notebook and browser summary before
updating the pinned digest. The starter uses saved notebook figures.
The GO data attribution above applies to the calibration sample and derived
figures under CC BY-NC-SA 3.0.
