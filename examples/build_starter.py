"""Bundle a built wheel, GO-Mini data, notebook and pre-rendered offline gallery."""

import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from go_devkit import __version__
from go_devkit.datasets import GOMini
from go_devkit.download import MINI_FILENAME
from go_devkit.viz.annotations import write_demo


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
                root / "README.md",
                root / "NOTICE",
                root / "LICENSE",
                root / "CITATION.cff",
            ):
                bundle.write(path, path.name)
            for name in ("index.html", "scores.json"):
                bundle.write(stage / "go-demo" / name, f"go-demo/{name}")
            bundle.write(stage / "go-demo/.go-demo", "go-demo/.go-demo")
        (stage / result.name).replace(result)
    return result


if __name__ == "__main__":
    print(build())
