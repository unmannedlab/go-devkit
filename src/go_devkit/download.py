"""Dataset downloader supporting Hugging Face Bucket URLs and Google Drive links."""

from __future__ import annotations

import hashlib
import inspect
import os
import re
import shlex
import shutil
import tempfile
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Iterable

from tqdm import tqdm

from go_devkit.config import DataPaths
from go_devkit.registry import (
    REGISTRY_DIR,
    get_annotation,
    get_sequence,
    list_annotations,
    list_calibration_assets,
    load_odometry_tracks,
)

EXTRACT_COMPLETE_MARKER = ".go_extract_complete"
DEFAULT_HTTP_TIMEOUT_S = 60.0
MAX_ZIP_MEMBERS = 200_000
MAX_ZIP_TOTAL_BYTES = 50 * 1024**3
MAX_ZIP_MEMBER_BYTES = 10 * 1024**3
MAX_ZIP_RATIO = 100.0


def _is_gdrive_url(url: str) -> bool:
    return "drive.google.com" in url


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_head_bytes(path: Path, n: int = 512) -> bytes:
    try:
        with path.open("rb") as fh:
            return fh.read(n)
    except OSError:
        return b""


def _looks_like_html_error(path: Path) -> bool:
    if path.suffix.lower() in (".html", ".htm"):
        return False
    head = _read_head_bytes(path, 512).lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html")


def _validate_file_magic(path: Path) -> None:
    """Basic header sanity check so corrupted/HTML files aren't silently accepted."""
    if _looks_like_html_error(path):
        raise ValueError(f"File '{path}' looks like an HTML error/quota page.")
    head = _read_head_bytes(path, 16)
    name_l = path.name.lower()
    if name_l.endswith(".bag") and not head.startswith(b"#ROSBAG V2.0\n"):
        raise ValueError(f"File '{path}' is not a valid ROS 1 V2.0 bag (bad magic header).")
    if name_l.endswith(".zip") and not head.startswith(b"PK"):
        raise ValueError(f"File '{path}' is not a valid ZIP archive (bad magic header).")
    if (name_l.endswith(".gz") or name_l.endswith(".tgz")) and not head.startswith(b"\x1f\x8b"):
        raise ValueError(f"File '{path}' is not a valid gzip archive (bad magic header).")


def _extract_gdrive_id(url: str) -> str | None:
    m = re.search(r"/file/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url)
    return m.group(1) if m else None


def download_url(
    url: str,
    dest: Path,
    *,
    overwrite: bool = False,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
) -> Path:
    """Download a single file via direct HTTPS or Google Drive (requires `gdown`) with atomic staging."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not overwrite:
        _validate_file_magic(dest)
        if expected_size is not None and dest.stat().st_size != expected_size:
            raise ValueError(
                f"Existing file {dest} has size {dest.stat().st_size}, expected {expected_size}. "
                "Re-run with overwrite=True."
            )
        if expected_sha256 is not None and _sha256_file(dest) != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch on existing file {dest}. Re-run with overwrite=True.")
        return dest

    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)

    try:
        if _is_gdrive_url(url):
            try:
                import gdown
            except ImportError as exc:
                raise RuntimeError(
                    f"Google Drive download requires `gdown`. Install with: "
                    f"`pip install 'great-outdoors-devkit[gdrive]'` (URL: {url})"
                ) from exc
            sig_params = inspect.signature(gdown.download).parameters
            file_id = _extract_gdrive_id(url)
            kwargs: dict[str, object] = {"output": str(tmp), "quiet": False}
            if "timeout" in sig_params:
                kwargs["timeout"] = float(timeout_s)
            if file_id is not None and "id" in sig_params:
                kwargs["id"] = file_id
            else:
                kwargs["url"] = url
                if "fuzzy" in sig_params:
                    kwargs["fuzzy"] = True
            result = gdown.download(**kwargs)  # type: ignore[arg-type]
            if result is None or not tmp.exists() or tmp.stat().st_size == 0:
                raise RuntimeError(f"gdown failed to download {url}")
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "great-outdoors-devkit/0.2"})
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype and dest.suffix.lower() not in (".html", ".htm"):
                    raise RuntimeError(
                        f"Unexpected HTML response ({ctype}) when downloading {url} -> {dest.name}"
                    )
                content_length = resp.headers.get("Content-Length")
                total = int(content_length) if content_length and content_length.isdigit() else None
                bytes_read = 0
                with tmp.open("wb") as fh, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                    leave=False,
                ) as pbar:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        bytes_read += len(chunk)
                        pbar.update(len(chunk))
                if total is not None and bytes_read != total:
                    raise RuntimeError(
                        f"Truncated download for {dest.name}: got {bytes_read} bytes, expected {total}"
                    )

        _validate_file_magic(tmp)
        if expected_size is not None and tmp.stat().st_size != expected_size:
            raise RuntimeError(
                f"Size mismatch for {dest.name}: got {tmp.stat().st_size}, expected {expected_size}"
            )
        if expected_sha256 is not None:
            actual = _sha256_file(tmp)
            if actual != expected_sha256.lower():
                raise RuntimeError(
                    f"SHA-256 mismatch for {dest.name}: got {actual}, expected {expected_sha256.lower()}"
                )

        os.replace(tmp, dest)
        return dest
    finally:
        tmp.unlink(missing_ok=True)


def extract_zip(
    zip_path: Path,
    target_dir: Path,
    *,
    overwrite: bool = False,
    max_members: int = MAX_ZIP_MEMBERS,
    max_total_bytes: int = MAX_ZIP_TOTAL_BYTES,
    max_member_bytes: int = MAX_ZIP_MEMBER_BYTES,
    max_compression_ratio: float = MAX_ZIP_RATIO,
) -> Path:
    """Atomically extract a zip archive with CRC, zip-slip, and ZIP-bomb resource checks."""
    marker = target_dir / EXTRACT_COMPLETE_MARKER
    if target_dir.exists() and marker.is_file() and not overwrite:
        return target_dir

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=target_dir.parent, prefix=f".{target_dir.name}_stage_"
    ) as stage:
        staged_dir = Path(stage) / target_dir.name
        staged_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > int(max_members):
                raise RuntimeError(
                    f"Zip '{zip_path}' has {len(infos)} members (limit={max_members})."
                )
            staged_resolved = staged_dir.resolve()
            total_uncompressed = 0
            for info in infos:
                out_member = (staged_dir / info.filename).resolve()
                if staged_resolved not in out_member.parents and out_member != staged_resolved:
                    raise RuntimeError(f"Unsafe zip member path '{info.filename}' in {zip_path}")
                if info.file_size > int(max_member_bytes):
                    raise RuntimeError(
                        f"Zip member '{info.filename}' size {info.file_size} exceeds limit {max_member_bytes}."
                    )
                if info.file_size > 1_048_576 and info.compress_size > 0:
                    ratio = info.file_size / float(info.compress_size)
                    if ratio > float(max_compression_ratio):
                        raise RuntimeError(
                            f"Suspicious compression ratio ({ratio:.1f}x) for '{info.filename}' in {zip_path}."
                        )
                total_uncompressed += info.file_size
                if total_uncompressed > int(max_total_bytes):
                    raise RuntimeError(
                        f"Total uncompressed size of '{zip_path}' exceeds limit {max_total_bytes} bytes."
                    )

            bad_member = zf.testzip()
            if bad_member is not None:
                raise RuntimeError(f"Corrupted zip member '{bad_member}' in {zip_path}")
            zf.extractall(staged_dir)
        (staged_dir / EXTRACT_COMPLETE_MARKER).write_text(
            f"source={zip_path.name}\n", encoding="utf-8"
        )

        backup: Path | None = None
        if target_dir.exists():
            backup = Path(stage) / f"{target_dir.name}.bak"
            target_dir.rename(backup)
        try:
            staged_dir.rename(target_dir)
        except Exception:
            if backup is not None and backup.exists() and not target_dir.exists():
                backup.rename(target_dir)
            raise
    return target_dir


# Only migrate the byte-identical single-profile YAML shipped with v0.2.0.
_LEGACY_WINTER_SHA256 = "5c40779b55836dbd20b14ea7167a4264bc3bdcb3fb753f501cf336a23373621f"


def sync_bundled_calibrations(paths: DataPaths, *, overwrite: bool = False) -> list[Path]:
    """Copy bundled calibration YAMLs and radar sync CSVs into `$GO_DATA_ROOT/calibration/`."""
    paths.calibration_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fname in ("calib_2024.yaml", "calib_2025.yaml"):
        dst = paths.calibration_dir / fname
        src = REGISTRY_DIR / fname
        if not overwrite and (dst.exists() or dst.is_symlink()):
            if dst.is_file() and dst.read_bytes() == src.read_bytes():
                continue
            if (
                fname != "calib_2025.yaml"
                or dst.is_symlink()
                or not dst.is_file()
                or _sha256_file(dst) != _LEGACY_WINTER_SHA256
            ):
                warnings.warn(
                    f"Preserved local calibration {dst} because it differs from the bundled file. "
                    "Back it up before running download --task calibrations --overwrite.",
                    stacklevel=2,
                )
                continue
        with tempfile.TemporaryDirectory(dir=paths.calibration_dir) as directory:
            staged = Path(directory) / fname
            shutil.copy2(src, staged)
            staged.replace(dst)
        written.append(dst)

    sync_dst = paths.calibration_dir / "radar_timestamp_sync"
    sync_dst.mkdir(parents=True, exist_ok=True)
    for csv_src in sorted((REGISTRY_DIR / "radar_sync").glob("*.csv")):
        dst = sync_dst / csv_src.name
        if overwrite or not dst.exists():
            shutil.copy2(csv_src, dst)
            written.append(dst)
    return written


def download_annotations(
    keys: Iterable[str],
    *,
    root: str | Path | None = None,
    extract: bool = True,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Download one or more curated annotation packages."""
    paths = DataPaths.resolve(root)
    # Never write new v2 downloads into a legacy directory during a bucket sync.
    v2 = paths.root / "annotations_v2"
    destination = v2 if v2.is_dir() else paths.annotations_dir
    results: dict[str, Path] = {}
    for key in keys:
        pkg = get_annotation(key)
        zip_dest = destination / pkg.filename
        download_url(
            pkg.url,
            zip_dest,
            overwrite=overwrite,
            expected_sha256=pkg.sha256,
            expected_size=pkg.size_bytes,
        )
        if extract and zip_dest.suffix == ".zip":
            out_dir = destination / zip_dest.stem
            extract_zip(zip_dest, out_dir, overwrite=overwrite)
            results[key] = out_dir
        else:
            results[key] = zip_dest
    return results


def download_sequences(
    sequence_names: Iterable[str],
    *,
    root: str | Path | None = None,
    include_bag: bool = True,
    include_radar: bool = False,
    overwrite: bool = False,
) -> dict[str, dict[str, Path]]:
    """Download raw ROS bags and/or Oxford polar radar archives for specified sequences."""
    if not include_bag and not include_radar:
        raise ValueError("At least one of include_bag or include_radar must be True.")
    paths = DataPaths.resolve(root)
    sync_bundled_calibrations(paths, overwrite=overwrite)
    results: dict[str, dict[str, Path]] = {}

    for name in sequence_names:
        seq = get_sequence(name)
        seq_out: dict[str, Path] = {}
        if include_bag and seq.bag_url:
            seq_out["bag"] = download_url(
                seq.bag_url,
                paths.bags_dir / seq.bag,
                overwrite=overwrite,
                expected_sha256=seq.bag_sha256,
                expected_size=seq.bag_size_bytes,
            )
        if include_radar:
            if seq.radar_url and seq.radar_archive:
                seq_out["radar"] = download_url(
                    seq.radar_url,
                    paths.radar_dir / seq.radar_archive,
                    overwrite=overwrite,
                    expected_sha256=seq.radar_sha256,
                    expected_size=seq.radar_size_bytes,
                )
            else:
                raise ValueError(f"Sequence '{seq.name}' has no published polar radar archive.")
        results[seq.name] = seq_out
    return results


def _clean_winter_sequences() -> list[str]:
    return list(load_odometry_tracks()["clean_winter_full"]["sequences"])


MINI_FILENAME = "go-mini-v2.zip"
MINI_SHA256 = "d708cbe9b5e0c98ee99ea3093560349d5323fe9c36956d1f05001919a0e8216b"
MINI_SIZE = 7_489_093
MINI_URL = f"https://raw.githubusercontent.com/maskjp/go-devkit/v0.3.0/samples/{MINI_FILENAME}"
MINI_CHECKOUT = Path(__file__).resolve().parents[2] / "samples" / MINI_FILENAME


def download_mini(
    root: str | Path | None = None, *, extract: bool = True, overwrite: bool = False
) -> Path:
    """Use the local sample when available, keeping it isolated from full annotations."""
    base = DataPaths.resolve(root).root
    archive = base / MINI_FILENAME
    target = archive.with_suffix("")
    if extract and target.exists() and not (target / EXTRACT_COMPLETE_MARKER).is_file():
        raise FileExistsError(f"Refusing to replace unmanaged directory {target}. Choose another root.")

    url = MINI_CHECKOUT.as_uri() if MINI_CHECKOUT.is_file() else MINI_URL
    try:
        download_url(
            url, archive, expected_sha256=MINI_SHA256, expected_size=MINI_SIZE, overwrite=overwrite
        )
    except (OSError, RuntimeError, ValueError) as exc:
        reason = str(exc).removesuffix(" Re-run with overwrite=True.")
        message = (
            f"Could not prepare GO-Mini. {reason} "
            f"Copy a verified {MINI_FILENAME} to {archive} "
            f"(expected size {MINI_SIZE} bytes, SHA-256 {MINI_SHA256}), "
            f"or retry with `go-devkit download --task mini --overwrite --out {shlex.quote(str(base))}`."
        )
        if isinstance(exc, ValueError):
            raise ValueError(message) from exc
        raise RuntimeError(message) from exc
    if not extract:
        return archive
    return extract_zip(archive, target, overwrite=overwrite)


TASK_PRESETS: dict[str, dict[str, object]] = {
    "mini": {},
    "rgb-seg": {"annotations": ["rgb_segmentation"]},
    "lwir-seg": {"annotations": ["lwir_segmentation"]},
    "lwir-seg-refined": {"annotations": ["lwir_segmentation", "lwir_segmentation_refined"]},
    "caption": {"annotations": ["rgb_caption"]},
    "annotations-all": {"annotations": [p.key for p in list_annotations()]},
    "calibrations": {"calibrations_only": True},
    "odom-clean": {
        "sequences": _clean_winter_sequences(),
        "include_bag": True,
        "include_radar": False,
    },
    "radar-clean": {
        "sequences": _clean_winter_sequences(),
        "include_bag": False,
        "include_radar": True,
    },
}


def download_task(
    task: str,
    *,
    root: str | Path | None = None,
    extract: bool = True,
    overwrite: bool = False,
) -> dict[str, object]:
    """Download all required assets for a named benchmark task preset."""
    if task not in TASK_PRESETS:
        raise ValueError(f"Unknown task preset '{task}'. Available: {sorted(TASK_PRESETS)}")
    paths = DataPaths.resolve(root)
    if task == "mini":
        mini = download_mini(root, extract=extract, overwrite=overwrite)
        return {"root": str(paths.root), "task": task, "mini": str(mini)}
    sync_bundled_calibrations(paths, overwrite=overwrite)
    spec = TASK_PRESETS[task]
    out: dict[str, object] = {"root": str(paths.root), "task": task}
    if "annotations" in spec:
        out["annotations"] = {
            k: str(v)
            for k, v in download_annotations(
                spec["annotations"],  # type: ignore[arg-type]
                root=paths.root,
                extract=extract,
                overwrite=overwrite,
            ).items()
        }
    if "sequences" in spec:
        out["sequences"] = {
            seq_name: {k: str(v) for k, v in files.items()}
            for seq_name, files in download_sequences(
                spec["sequences"],  # type: ignore[arg-type]
                root=paths.root,
                include_bag=bool(spec.get("include_bag", True)),
                include_radar=bool(spec.get("include_radar", False)),
                overwrite=overwrite,
            ).items()
        }
    if spec.get("calibrations_only"):
        out["calibrations"] = list(list_calibration_assets().keys())
    return out
