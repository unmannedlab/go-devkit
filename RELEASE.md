# go-devkit 0.4.0 · PyTorch data loaders and CPU thermal training

Train a small thermal segmentation model with the official GO v2 splits,
or try the two offline viewers with no Python installation. The new
segmentation and caption loader options work without ROS. PyTorch is optional.

## Start with the sample

[Download the starter](https://github.com/unmannedlab/go-devkit/releases/download/v0.4.0/go-mini-starter-0.4.0.zip)
and extract it. Open `go-demo/index.html` to compare projected and refined
thermal labels on 12 training scenes. Open `calibration.html` to compare
camera poses on a stationary stereo pair. The starter includes the Python
wheel, both notebooks and their inputs, the training script and its reference
metrics. The full training data is separate.

[Open the thermal notebook in Colab](https://colab.research.google.com/github/unmannedlab/go-devkit/blob/v0.4.0/notebooks/01_thermal_labels.ipynb)
or run either notebook in a local Jupyter kernel with the devkit installed.

## Train on your CPU

From the extracted starter, use Python 3.10 or later in a virtual environment.
Install the wheel and PyTorch. If you already have PyTorch, pip will reuse a
compatible installation.

```bash
python -m pip install ./great_outdoors_devkit-0.4.0-py3-none-any.whl "torch>=2.1"
```

Point `--root` at the parent of `annotations_v2/` or `annotations/`. The
following commands use local data. The smoke test runs one optimizer update.
The full run writes three checkpoints and a JSON report to a new directory.

```bash
python examples/train_thermal.py --root /path/to/data --smoke
python examples/train_thermal.py --root /path/to/data --out ./go-thermal
```

If you need the thermal data, run the following command first.

```bash
go-devkit download --task lwir-seg-refined --out /path/to/data
```

The two ZIPs total about 445 MB. Keep downloads
separate from any active bucket sync. GO-Mini alone cannot run this example.

The [reference run](https://github.com/unmannedlab/go-devkit/releases/download/v0.4.0/thermal_results.json) trained for five epochs on
453 refined images and scored 172 validation images at native resolution.
Across three seeds, mean IoU was **10.62%** with a sample standard deviation
of **1.81 percentage points**. Only four of 19 evaluated classes had positive
IoU. This example checks the training pipeline. The 150 test frames were
held out.

## Upgrading from 0.3.0

The repository moved to [unmannedlab/go-devkit](https://github.com/unmannedlab/go-devkit).
For an existing HTTPS clone, run `git remote set-url origin https://github.com/unmannedlab/go-devkit.git`.
The GO-Mini ZIP has a new checksum because its notice names the new repository.
The sample data is unchanged and verified older ZIPs still work.

- Both loaders stay offline by default. With `download=True`, the constructor
  fetches only the selected task's missing annotation packages. A package
  contains every split. Omit the flag for custom paths.
- Keep the original ZIP beside an older extraction. The devkit can verify
  the files before reusing them. Use a clean root for a new verified copy
  if the files differ. On POSIX, new downloads require hard link support.
  Allow temporary disk space for a private archive copy and extraction.
- Both loaders support `as_torch=True`. Tensor conversion now follows your
  transform. Images are float32 CHW, and only byte images are scaled to
  [0, 1]. Segmentation masks are int64 HW. Caption tensor batches require
  images. PIL remains the default.
- Refined masks match the sample's split and ID. Ambiguous custom matches
  raise an error. Thermal refinement options require `modality="lwir"`.
- Calibration profiles, timing corrections and sensor exports are unchanged.
  For migrations from 0.2.0, see the
  [recording-specific calibration notes](https://github.com/unmannedlab/go-devkit/releases/tag/v0.3.0).

Use `SHA256SUMS` to verify the release files.
[Dataset and attribution](https://unmannedlab.org/the-great-outdoors-dataset/) ·
Data and derived examples under CC BY-NC-SA 3.0 · Code under Apache 2.0
