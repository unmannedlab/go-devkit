# go-devkit 0.5.0 · Split downloads, resume and offline verification

Download one annotation split from the [Hugging Face bucket](https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset).
For thermal validation, this reduces the transfer from 445.5 MB to 72.0 MB.
All 17 ROS bags and 16 radar archives now have direct bucket links.

## Try it

[Download and extract the starter](https://github.com/unmannedlab/go-devkit/releases/download/v0.5.0/go-mini-starter-0.5.0.zip).
Open `go-demo/index.html` or `calibration.html` for the offline viewers.
You can also [open the thermal notebook in Colab](https://colab.research.google.com/github/unmannedlab/go-devkit/blob/v0.5.0/notebooks/01_thermal_labels.ipynb).

In a Python 3.10+ virtual environment, run these commands from the extracted
starter. The preview lists the destination and compressed bytes before cache
reuse. Only the second download command transfers data.

```bash
python -m pip install ./great_outdoors_devkit-0.5.0-py3-none-any.whl
go-devkit download --task thermal-segmentation --split val --out ./go_data --dry-run
go-devkit download --task thermal-segmentation --split val --out ./go_data
go-devkit verify --task thermal-segmentation --split val --root ./go_data --strict
```

Use the printed split root to read the 172 refined validation examples.

```python
from go_devkit.datasets import GOSegmentationDataset

ds = GOSegmentationDataset(
    "./go_data/splits/val", modality="lwir", split="val", refined_only=True
)
assert len(ds) == 172
```

## Recovery and verification

- Rerun the original command to finish the whole request. To continue only
  pending transfers, use `go-devkit download --resume --out ./go_data`.
  A replacement interrupted while the original still exists requires the
  selected file's download command with `--overwrite`. With no pending files,
  `--resume` exits nonzero. Only `--task calibrations --overwrite` replaces
  customized calibration files.
- GO-Mini, all four v2 annotation ZIPs and all 16 radar archives have
  SHA-256 checksums. Resuming a partial file requires a matching strong
  ETag and an exact HTTP range response. Without a usable validator the
  affected transfer restarts. Split downloads require HTTP range support.
- For a single split, verification checks every extracted file. For whole
  packages it checks the archive. All 17 raw bag downloads support resume.
  The devkit checks the ROS header and file length, reports bags as
  `unverified` and exits with an error under `--strict` because the
  registry has no SHA-256 digests for bags.

## Upgrading from 0.4.0

Install the wheel with its dependencies, including `filelock`. Existing
verified sample and annotation ZIPs still work. The Python loaders remain
offline by default. Their `download=True` option still fetches complete
packages. For the CPU training example, omit `--split` when downloading the
thermal data so training and validation are available under one root.
The bundled reference metrics were produced with v0.4.0. Calibration
profiles, timing corrections and sensor exports are unchanged.

Use [SHA256SUMS](https://github.com/unmannedlab/go-devkit/releases/download/v0.5.0/SHA256SUMS)
to verify release files. [Dataset and attribution](https://unmannedlab.org/the-great-outdoors-dataset/) ·
Data and derived examples under CC BY-NC-SA 3.0 · Code under Apache 2.0
