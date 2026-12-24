"""Rebuild the stationary GO stereo and thermal example from the original bag."""

import argparse
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from go_devkit import GOSequence
from go_devkit.io.bag import CAMERA_FRAME_MAP

SOURCE = "2025-01-24-09-44-24.bag"
SEQUENCE = Path(SOURCE).stem + "_newcal"
CAMERAS = ("rgb_left", "rgb_right", "lwir")
SCAN_TIME = 1737730246.217393


def matches(left, right):
    """Filter independently of both transforms being compared."""
    cv2.setNumThreads(1)
    cv2.setRNGSeed(19)
    detector = cv2.SIFT_create(nfeatures=5000)
    a, da = detector.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_RGB2GRAY), None)
    b, db = detector.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_RGB2GRAY), None)
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < 0.7 * n.distance]
    if len(good) < 8:
        raise ValueError("Too few stereo matches")
    x = np.float32([a[m.queryIdx].pt for m in good])
    y = np.float32([b[m.trainIdx].pt for m in good])
    _, mask = cv2.findFundamentalMat(x, y, cv2.USAC_MAGSAC, 1.5, 0.999, 10000)
    if mask is None or mask.sum() < 30:
        raise ValueError("Insufficient stereo inliers")
    return np.column_stack([x, y])[mask.ravel().astype(bool)]


def build(bag: Path, out: Path):
    if bag.name != SOURCE:
        raise ValueError(f"Expected the unsuffixed {SOURCE}")
    seq = GOSequence(SEQUENCE, bag_path=bag)
    frames = seq.iter_synced(
        modalities=("lidar", *CAMERAS),
        start_offset_s=379.0,
        duration_s=0.8,
        max_sync_diff_s=0.04,
    )
    with closing(frames):
        frame = next((f for f in frames if abs(f.timestamp_s - SCAN_TIME) < 1e-6), None)
    if frame is None or frame.lidar is None:
        raise ValueError("Missing reference scan")
    xyz = frame.lidar.xyz
    # Keep one common forward sector in the Ouster frame for both mount profiles.
    valid = (xyz[:, 0] > 2) & (xyz[:, 0] < 40) & (np.abs(xyz[:, 1]) < 0.85 * xyz[:, 0])
    data = {"source": SOURCE, "lidar_s": frame.timestamp_s, "xyz": xyz[valid].astype("f4")}
    for key in CAMERAS:
        cam = getattr(frame, key)
        if cam is None or cam.intrinsics is None:
            raise ValueError(f"Missing {key}")
        info = cam.intrinsics
        expected = CAMERA_FRAME_MAP[key].removesuffix("_link") + "_optical_frame"
        if info.frame_id != expected or cam.image.shape[:2] != (info.height, info.width):
            raise ValueError(f"Unexpected frame or dimensions for {key}")
        if not np.allclose(info.R, np.eye(3)) or np.any(info.P[:, 3]):
            raise ValueError("Example requires per-camera rectification with zero P translation")
        data[key] = cam.image
        data[key + "_P"] = info.P
        data[key + "_s"] = cam.timestamp_s
    if abs(data["rgb_left_s"] - data["rgb_right_s"]) > 0.001:
        raise ValueError("Expected a stereo pair within 1 ms")
    data["matches"] = matches(data["rgb_left"], data["rgb_right"])
    with out.open("xb") as f:
        np.savez_compressed(f, **data)
    print(out, len(data["xyz"]), "points,", len(data["matches"]), "stereo matches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.bag, args.out)
