"""Bundle a built wheel, both samples, notebooks and offline viewers."""

import base64
import hashlib
import json
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from go_devkit import __version__
from go_devkit.datasets import GOMini
from go_devkit.download import MINI_FILENAME
from go_devkit.viz.annotations import write_demo


def calibration_preview(root: Path) -> str:
    """Use the executed notebook figures so the browser and notebook agree."""
    notebook = json.loads((root / "notebooks/02_calibration.ipynb").read_text(encoding="utf8"))
    sample = root / "samples/go-calibration-v1.npz"
    digest = hashlib.sha256(sample.read_bytes()).hexdigest()
    if not any(digest in "".join(c["source"]) for c in notebook["cells"]):
        raise ValueError("Calibration sample differs from the notebook's checked input")
    page = (root / "examples/calibration_preview.html.in").read_text(encoding="utf8")
    figures = {c["metadata"].get("go_figure"): c for c in notebook["cells"]}
    for key in ("rgb", "crop", "thermal", "stereo", "transfer"):
        outputs = figures[key]["outputs"]
        if not outputs:
            raise ValueError("Execute 02_calibration.ipynb before building the starter")
        jpeg = "".join(outputs[0]["data"]["image/jpeg"].split())
        base64.b64decode(jpeg, validate=True)
        page = page.replace(f"@{key}@", "data:image/jpeg;base64," + jpeg)
    return page


def build() -> Path:
    root = Path(__file__).resolve().parents[1]
    dist = root / "dist"
    wheel = dist / f"great_outdoors_devkit-{__version__}-py3-none-any.whl"
    if not wheel.is_file():
        raise FileNotFoundError(f"Build {wheel.name} first with uv build")
    result = dist / f"go-mini-starter-{__version__}.zip"
    with tempfile.TemporaryDirectory(dir=dist) as folder:
        stage = Path(folder)
        dataset = GOMini(stage)
        write_demo(dataset, stage / "go-demo")
        with ZipFile(stage / result.name, "w", compression=ZIP_DEFLATED) as bundle:
            for path in (
                wheel,
                stage / MINI_FILENAME,
                root / "notebooks/01_thermal_labels.ipynb",
                root / "notebooks/02_calibration.ipynb",
                root / "samples/go-calibration-v1.npz",
                root / "RELEASE.md",
                root / "NOTICE",
                root / "LICENSE",
                root / "CITATION.cff",
            ):
                bundle.write(path, path.name)
            readme = (root / "README.md").read_text(encoding="utf8")
            readme = readme.replace("](notebooks/02_calibration.ipynb)", "](02_calibration.ipynb)")
            readme = readme.replace("](samples/README.md#", "](SAMPLES.md#")
            bundle.writestr("README.md", readme)
            samples = (root / "samples/README.md").read_text(encoding="utf8")
            samples = samples.replace("](../LICENSE)", "](LICENSE)")
            samples = samples.replace("](../examples/mini_pairs.csv)", "](mini_pairs.csv)")
            bundle.writestr("SAMPLES.md", samples)
            bundle.write(root / "examples/mini_pairs.csv", "mini_pairs.csv")
            bundle.writestr("calibration.html", calibration_preview(root))
            for name in ("index.html", "scores.json"):
                bundle.write(stage / "go-demo" / name, f"go-demo/{name}")
            bundle.write(stage / "go-demo/.go-demo", "go-demo/.go-demo")
        (stage / result.name).replace(result)
    return result


if __name__ == "__main__":
    print(build())
