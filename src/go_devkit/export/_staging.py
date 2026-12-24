"""Keep prior exports intact until their replacements have been written."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

Layout = Literal["kitti", "oxford"]
_FILES = {
    "kitti": (
        "velodyne",
        "image_2",
        "lwir",
        "times.txt",
        "timestamps_epoch.txt",
        "poses.txt",
        "poses_enu.txt",
        "gt_rtk_tum.txt",
        "calib.txt",
        "associations.json",
    ),
    "oxford": ("radar", "gt", "radar.timestamps"),
}
_METADATA_KEYS = {
    "kitti": {"pose_frame", "num_frames", "skipped_out_of_gt_support"},
    "oxford": {"clock", "lidar_offset_already_applied", "exported_scans", "gt_exported"},
}


def _check_destination(
    out: Path, layout: Layout, overwrite: bool, scratch: Path | None = None
) -> None:
    """Both layouts own metadata.json. Protect the other layout even on overwrite."""
    # A sidecar inside radar/ would shadow the parent clock in RadarArchive.
    if (
        out.name in {"radar", "gt", "velodyne", "image_2", "lwir"}
        and (out.parent / "metadata.json").exists()
    ):
        raise FileExistsError(f"{out} is inside an export. Use a separate directory.")
    if not out.exists():
        return
    names = {p.name for p in out.iterdir() if p != scratch}
    if not names:
        return
    # Two writers could otherwise both finish validation before either installs files.
    if any(name.startswith(".go-export-") for name in names):
        raise FileExistsError(
            f"Another export or recovery directory exists in {out}. "
            "Wait for it to finish or use a separate directory."
        )
    other = "oxford" if layout == "kitti" else "kitti"
    conflict = names.intersection(_FILES[other])
    if conflict:
        raise FileExistsError(
            f"Found {other} output in {out} ({min(conflict)}). "
            "Use separate directories for KITTI and Oxford."
        )
    if not overwrite:
        raise FileExistsError(f"Output directory '{out}' is not empty. Pass overwrite=True.")
    if "metadata.json" not in names:
        return

    # Also protect a sidecar left on its own, including exports from earlier versions.
    sidecar = out / "metadata.json"
    error = f"Cannot safely replace {sidecar} with {layout} metadata. Use a separate directory."
    if sidecar.is_symlink() or not sidecar.is_file():
        raise FileExistsError(error)
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FileExistsError(error) from exc
    if (
        not isinstance(meta, dict)
        or not _METADATA_KEYS[layout].intersection(meta)
        or _METADATA_KEYS[other].intersection(meta)
    ):
        raise FileExistsError(error)


@contextmanager
def staged_export(
    out: Path,
    *,
    layout: Layout,
    inputs: list[Path],
    overwrite: bool,
) -> Iterator[Path]:
    """Publish only managed children. Restore the previous set on a failed rename."""
    out = out.resolve()
    managed = (*_FILES[layout], "metadata.json")
    for path in inputs:
        # Check both the entry and its target in case the input itself is a symlink.
        for source in (Path(os.path.abspath(path)), path.resolve()):
            if out.is_relative_to(source) or any(
                source.is_relative_to(out / name) for name in managed
            ):
                raise ValueError(
                    f"Output {out} overlaps input {path}. Choose a separate directory."
                )
    _check_destination(out, layout, overwrite)
    if out.exists():
        # A mount point can be on a different filesystem from its parent.
        scratch_root = out
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        scratch_root = out.parent
    scratch = Path(tempfile.mkdtemp(dir=scratch_root, prefix=".go-export-"))
    stage, backup = scratch / "new", scratch / "old"
    cleanup = True
    try:
        stage.mkdir()
        yield stage
        _check_destination(out, layout, overwrite, scratch)
        if not out.exists():
            stage.rename(out)
            return
        backup.mkdir()
        saved: list[str] = []
        installed: list[str] = []
        try:
            for name in managed:
                dest = out / name
                if dest.exists() or dest.is_symlink():
                    # Record intent first. A signal can arrive just after rename returns.
                    saved.append(name)
                    dest.rename(backup / name)
            for name in managed:
                if (stage / name).exists():
                    installed.append(name)
                    (stage / name).rename(out / name)
        except BaseException:
            try:
                for name in reversed(installed):
                    if not (stage / name).exists():
                        (out / name).rename(stage / name)
                for name in saved:
                    prior = backup / name
                    if prior.exists() or prior.is_symlink():
                        prior.rename(out / name)
            except BaseException as exc:
                cleanup = False
                raise RuntimeError(
                    f"Could not restore prior output. Recovery files: {scratch}"
                ) from exc
            raise
    finally:
        if cleanup:
            shutil.rmtree(scratch)
