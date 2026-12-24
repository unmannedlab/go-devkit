"""Check the offline calibration sample and its executed notebook outputs."""

import hashlib
import json
from pathlib import Path

import numpy as np

from go_devkit import Calibration, invert_se3
from go_devkit.geometry import T_OPTICAL_FROM_FLU
from go_devkit.io.bag import CAMERA_FRAME_MAP

ROOT = Path(__file__).resolve().parents[1]


def test_calibration_sample():
    path = ROOT / "samples/go-calibration-v1.npz"
    notebook = (ROOT / "notebooks/02_calibration.ipynb").read_text(encoding="utf-8")
    assert hashlib.sha256(path.read_bytes()).hexdigest() in notebook
    figures = {}
    for cell in json.loads(notebook)["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is not None
            assert not any(out["output_type"] == "error" for out in cell["outputs"])
        if "go_figure" in cell["metadata"]:
            figures[cell["metadata"]["go_figure"]] = cell["outputs"][0]["data"]["image/jpeg"]
    assert set(figures) == {"rgb", "crop", "stereo", "thermal", "transfer"}
    with np.load(path, allow_pickle=False) as data:
        assert data["source"].item() == "2025-01-24-09-44-24.bag"
        assert data["xyz"].shape == (25356, 3)
        assert np.isfinite(data["xyz"]).all()
        assert data["lwir"].shape == (512, 640)
        assert data["rgb_left"].shape == data["rgb_right"].shape == (1080, 1440, 3)
        for k in ("rgb_left", "rgb_right", "lwir"):
            assert data[k + "_P"].shape == (3, 4)
            assert abs(data[k + "_s"] - data["lidar_s"]) < 0.04
        assert abs(data["rgb_left_s"] - data["rgb_right_s"]) < 0.001
        assert data["matches"].shape == (419, 4)
        left, right = np.split(data["matches"], 2, axis=1)
        for suffix, expected in [(".bag", 10.51), ("_newcal.bag", 0.83)]:
            cal = Calibration.for_sequence("2025-01-24-09-44-24" + suffix)
            a, b = [
                T_OPTICAL_FROM_FLU @ cal.get_transform(CAMERA_FRAME_MAP[cam], cal.reference_frame)
                for cam in ("rgb_left", "rgb_right")
            ]
            rel = b @ invert_se3(a)
            rays = np.linalg.solve(data["rgb_left_P"][:, :3], np.c_[left, np.ones(len(left))].T)
            normals = np.cross(rel[:3, 3], (rel[:3, :3] @ rays).T)
            lines = np.linalg.solve(data["rgb_right_P"][:, :3].T, normals.T).T
            distances = abs((lines[:, :2] * right).sum(1) + lines[:, 2])
            distances /= np.linalg.norm(lines[:, :2], axis=1)
            np.testing.assert_allclose(np.median(distances), expected, atol=0.005)
