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
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path

from tqdm import tqdm

from go_devkit._transfer import IntegrityError, partial_path, staged_http, transfer_lock
from go_devkit._version import __version__
from go_devkit.config import DataPaths
from go_devkit.registry import (
    REGISTRY_DIR,
    SequenceMeta,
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
    return head.startswith((b"<!doctype html", b"<html"))


def _validate_file_magic(path: Path, destination: Path | None = None) -> None:
    """Basic header sanity check so corrupted/HTML files aren't silently accepted."""
    if (destination or path).suffix.lower() not in (".html", ".htm") and _looks_like_html_error(
        path
    ):
        raise ValueError(f"File '{path}' looks like an HTML error/quota page.")
    head = _read_head_bytes(path, 16)
    name_l = (destination or path).name.lower()
    if name_l.endswith(".bag") and not head.startswith(b"#ROSBAG V2.0\n"):
        raise ValueError(f"File '{path}' is not a valid ROS 1 V2.0 bag (bad magic header).")
    if name_l.endswith(".zip") and not head.startswith(b"PK"):
        raise ValueError(f"File '{path}' is not a valid ZIP archive (bad magic header).")
    if name_l.endswith((".gz", ".tgz")) and not head.startswith(b"\x1f\x8b"):
        raise ValueError(f"File '{path}' is not a valid gzip archive (bad magic header).")


def _extract_gdrive_id(url: str) -> str | None:
    m = re.search(r"/file/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url)
    return m.group(1) if m else None


def _probe_hard_links(tmp: Path) -> None:
    """Check for safe no-replace installation before a potentially large transfer."""
    probe = tmp.with_name(tmp.name + ".link")
    try:
        os.link(tmp, probe)
    except OSError as exc:
        raise OSError(
            f"Cannot create a hard link in {tmp.parent}. "
            "Choose a writable filesystem supporting hard links for new downloads."
        ) from exc
    probe.unlink()


def _install_new_file(
    tmp: Path, dest: Path, expected_size: int | None, expected_sha256: str | None
) -> None:
    """Never replace a concurrent writer. Accept a byte-identical verified winner."""
    try:
        if os.name == "nt":
            tmp.rename(dest)  # Windows refuses to replace an existing file.
        else:
            os.link(tmp, dest)
    except FileExistsError:
        if not (
            expected_sha256
            and dest.is_file()
            and (expected_size is None or dest.stat().st_size == expected_size)
            and _sha256_file(dest) == expected_sha256.lower()
        ):
            raise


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

    def cached():
        _validate_file_magic(dest)
        if expected_size is not None and dest.stat().st_size != expected_size:
            raise ValueError(
                f"Existing file {dest} has size {dest.stat().st_size}, expected {expected_size}. "
                "Re-run with overwrite=True."
            )
        if expected_sha256 is not None and _sha256_file(dest) != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch on existing file {dest}. Re-run with overwrite=True."
            )
        return dest

    resumable = (
        expected_size
        and (expected_sha256 or dest.suffix.lower() == ".bag")
        and url.startswith(("http://", "https://"))
        and not _is_gdrive_url(url)
    )
    part = partial_path(dest)
    if dest.exists() and not overwrite and not (resumable and part.exists()):
        return cached()

    with ExitStack() as stack:
        if resumable:
            stack.enter_context(transfer_lock(dest))
            if (
                dest.is_file()
                and not dest.is_symlink()
                and not part.is_symlink()
                and part.is_file()
                and part.samefile(dest)
            ):
                # Interrupted after the no-replace hard link succeeded.
                part.unlink()
                part.with_suffix(".go-meta").unlink(missing_ok=True)
            if dest.exists() and (not overwrite or expected_sha256):
                try:
                    cached()
                except ValueError:
                    if not overwrite:
                        raise
                else:
                    if expected_sha256 and not part.is_symlink():
                        part.unlink(missing_ok=True)
                        part.with_suffix(".go-meta").unlink(missing_ok=True)
                    return dest
        elif dest.exists() and not overwrite:
            return cached()
        fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
        os.close(fd)
        tmp = Path(tmp_name)
        stack.callback(tmp.unlink, missing_ok=True)
        if not overwrite and os.name != "nt":
            _probe_hard_links(tmp)
        if resumable:
            tmp = stack.enter_context(
                staged_http(url, dest, expected_sha256, expected_size, timeout_s)
            )
        elif _is_gdrive_url(url):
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
            req = urllib.request.Request(
                url, headers={"User-Agent": f"great-outdoors-devkit/{__version__}"}
            )
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype and dest.suffix.lower() not in (".html", ".htm"):
                    raise RuntimeError(
                        f"Unexpected HTML response ({ctype}) when downloading {url} -> {dest.name}"
                    )
                content_length = resp.headers.get("Content-Length")
                total = int(content_length) if content_length and content_length.isdigit() else None
                bytes_read = 0
                with (
                    tmp.open("wb") as fh,
                    tqdm(
                        total=total,
                        unit="B",
                        unit_scale=True,
                        desc=dest.name,
                        leave=False,
                    ) as pbar,
                ):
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

        try:
            _validate_file_magic(tmp, dest)
        except ValueError as exc:
            if resumable:
                raise IntegrityError(str(exc)) from exc
            raise
        if expected_size is not None and tmp.stat().st_size != expected_size:
            raise IntegrityError(
                f"Size mismatch for {dest.name}: got {tmp.stat().st_size}, expected {expected_size}"
            )
        if expected_sha256 is not None:
            actual = _sha256_file(tmp)
            if actual != expected_sha256.lower():
                raise IntegrityError(
                    f"SHA-256 mismatch for {dest.name}: got {actual}, expected {expected_sha256.lower()}"
                )

        if overwrite:
            os.replace(tmp, dest)
        else:
            _install_new_file(tmp, dest, expected_size, expected_sha256)
        return dest


def _extraction_record(archive: Path, sha256: str | None) -> bytes:
    record = f"source={archive.name}\n"
    if sha256:
        record += f"sha256={sha256.lower()}\n"
    return record.encode("utf-8")


def _legacy_matches(archive: Path, folder: Path, sha256: str) -> bool:
    """Prove a filename-only extraction matches v2 without replacing local edits."""
    if not archive.is_file() or folder.is_symlink():
        return False

    def contents(root: Path) -> dict[Path, str]:
        files = {}
        for path in root.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Cannot verify symbolic link {path}. Choose a clean root.")
            if path.is_file() and path != root / EXTRACT_COMPLETE_MARKER:
                files[path.relative_to(root)] = _sha256_file(path)
        return files

    with tempfile.TemporaryDirectory(dir=folder.parent) as stage:
        reference = extract_zip(archive, Path(stage) / "reference", verified_sha256=sha256)
        expected, actual = contents(reference), contents(folder)
        # A user may retain the old extraction but have removed the original ZIP.
        notice = Path("NOTICE.txt")
        if sha256 == MINI_SHA256 and actual.get(notice) == _PRE_TRANSFER_NOTICE_SHA256:
            actual[notice] = expected[notice]
        return expected == actual


def _verified_extraction(archive: Path, folder: Path, sha256: str) -> bool:
    if not folder.exists() and not folder.is_symlink():
        return False
    marker = folder / EXTRACT_COMPLETE_MARKER
    record = marker.read_bytes().replace(b"\r\n", b"\n") if marker.is_file() else b""
    if record == _extraction_record(archive, sha256):
        return True
    legacy = record == _extraction_record(archive, None)
    if sha256 == MINI_SHA256 and record == _extraction_record(archive, _PRE_TRANSFER_MINI_SHA256):
        legacy = True
    if legacy and _legacy_matches(archive, folder, sha256):
        return True
    if archive.name == MINI_FILENAME:
        raise ValueError(
            f"Cannot verify the GO-Mini extraction at {folder}. "
            "Choose a clean root, or back up your edits before using "
            "`go-devkit download --task mini --overwrite` with the same --out directory."
        )
    advice = "Use download=False for local data or choose a clean root with --out."
    if legacy and not archive.is_file():
        advice += " For an unchanged extraction, restore the matching official ZIP beside it."
    raise ValueError(f"Cannot verify the extracted package at {folder}. {advice}")


def _snapshot_zip(archive: Path, snapshot: Path, expected: str | None) -> str:
    """Hash the exact bytes copied to private staging, even for offline ZIPs."""
    digest = hashlib.sha256()
    with archive.open("rb") as source, snapshot.open("xb") as copy:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            copy.write(chunk)
            digest.update(chunk)
    actual = digest.hexdigest()
    if expected and actual != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {archive} during extraction. Check the local ZIP.")
    return actual


def extract_zip(
    zip_path: Path,
    target_dir: Path,
    *,
    overwrite: bool = False,
    verified_sha256: str | None = None,
    max_members: int = MAX_ZIP_MEMBERS,
    max_total_bytes: int = MAX_ZIP_TOTAL_BYTES,
    max_member_bytes: int = MAX_ZIP_MEMBER_BYTES,
    max_compression_ratio: float = MAX_ZIP_RATIO,
) -> Path:
    """Atomically extract a zip archive with CRC, zip-slip, and ZIP-bomb resource checks.

    When supplied, verified_sha256 must match the private snapshot used for extraction.
    """
    marker = target_dir / EXTRACT_COMPLETE_MARKER
    if not overwrite:
        if verified_sha256:
            if _verified_extraction(zip_path, target_dir, verified_sha256):
                return target_dir
        elif marker.is_file():
            return target_dir

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=target_dir.parent, prefix=f".{target_dir.name}_stage_"
    ) as stage:
        staged_dir = Path(stage) / "extracted"
        snapshot = Path(stage) / "archive.zip"
        digest = _snapshot_zip(zip_path, snapshot, verified_sha256)
        staged_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(snapshot, "r") as zf:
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
        (staged_dir / EXTRACT_COMPLETE_MARKER).write_bytes(_extraction_record(zip_path, digest))

        # A sync or another loader may have created this directory while the
        # archive was being fetched or extracted. Never replace it implicitly.
        if not overwrite:
            if not _verified_extraction(zip_path, target_dir, digest):
                try:
                    staged_dir.rename(target_dir)
                except OSError:
                    # Another process may have published its verified tree first.
                    if not _verified_extraction(zip_path, target_dir, digest):
                        raise
            return target_dir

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
    for fname in ("calib_2024.yaml", "calib_2025.yaml", "calib_refined.yaml"):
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


def _annotation_destination(paths: DataPaths) -> Path:
    # Never write new v2 downloads into a legacy directory during a bucket sync.
    v2 = paths.root / "annotations_v2"
    return v2 if v2.is_dir() else paths.annotations_dir


def ensure_annotations(
    keys: Iterable[str], *, paths: DataPaths, split: str | None
) -> dict[str, Path]:
    """Resolve only the requested official packages for an opt-in dataset constructor."""
    if split is not None and split.lower() not in ("train", "val", "test"):
        raise ValueError("Official splits are 'train', 'val' and 'test', or None for all.")

    return download_annotations(keys, root=paths.root)


def download_annotations(
    keys: Iterable[str],
    *,
    root: str | Path | None = None,
    extract: bool = True,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Preflight the entire request before fetching any missing packages."""
    paths = DataPaths.resolve(root)
    destination = _annotation_destination(paths)
    results: dict[str, Path] = {}
    local, missing = [], []
    for key in dict.fromkeys(keys):
        pkg = get_annotation(key)
        if not pkg.sha256 or not pkg.size_bytes:
            raise ValueError(f"Missing registry checksum or size for {key}.")
        archive = destination / pkg.filename
        folder = archive.with_suffix("")
        if not overwrite:
            found = paths.find_annotation_dir(key)
            # Offline discovery sees legacy data until v2 has its first package.
            # A download into v2 must leave that separate legacy tree alone.
            legacy = (
                destination == paths.root / "annotations_v2"
                and found is not None
                and found.parent == paths.root / "annotations"
            )
            if found is not None and not legacy and found not in (archive, folder):
                raise ValueError(
                    f"Found a custom package at {found}. Use download=False for local data "
                    "or choose a clean root with --out."
                )
            if extract and _verified_extraction(archive, folder, pkg.sha256):
                results[key] = folder
                continue
        if not overwrite and (archive.exists() or archive.is_symlink()):
            if not archive.is_file():
                raise ValueError(
                    f"Expected a ZIP file at {archive}. Choose a clean root with --out."
                )
            local.append(pkg)
        else:
            missing.append(pkg)

    # Check all local ZIPs before starting any network transfer.
    for pkg in local + missing:
        archive = destination / pkg.filename
        download_url(
            pkg.url,
            archive,
            overwrite=overwrite,
            expected_sha256=pkg.sha256,
            expected_size=pkg.size_bytes,
        )
        if extract:
            results[pkg.key] = extract_zip(
                archive, archive.with_suffix(""), overwrite=overwrite, verified_sha256=pkg.sha256
            )
        else:
            results[pkg.key] = archive
    return results


def select_sequences(names: Iterable[str], bag: bool, radar: bool) -> list[SequenceMeta]:
    """Validate the entire request before starting any large transfers."""
    selected = {s.name: s for s in map(get_sequence, names)}
    for seq in selected.values():
        if bag and not seq.bag_url:
            raise ValueError(f"Sequence '{seq.name}' has no published bag.")
        if radar and not (seq.radar_url and seq.radar_archive):
            raise ValueError(f"Sequence '{seq.name}' has no published polar radar archive.")
    return list(selected.values())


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
    selected = select_sequences(sequence_names, include_bag, include_radar)
    paths = DataPaths.resolve(root)
    results = {seq.name: {} for seq in selected}
    jobs = []
    for seq in selected:
        if include_bag:
            jobs.append(
                (
                    seq.name,
                    "bag",
                    seq.bag_url,
                    paths.bags_dir / seq.bag,
                    seq.bag_sha256,
                    seq.bag_size_bytes,
                )
            )
        if include_radar:
            jobs.append(
                (
                    seq.name,
                    "radar",
                    seq.radar_url,
                    paths.radar_dir / seq.radar_archive,
                    seq.radar_sha256,
                    seq.radar_size_bytes,
                )
            )

    # Check existing destinations first. A bad local file at the end of a
    # preset must not cause gigabytes of unrelated transfers before failure.
    missing = []
    for name, kind, url, dest, digest, size in jobs:
        if not overwrite and (dest.exists() or dest.is_symlink()):
            try:
                if not dest.is_file():
                    raise ValueError(f"Expected a regular file at {dest}.")
                results[name][kind] = download_url(
                    url, dest, expected_sha256=digest, expected_size=size
                )
            except ValueError as exc:
                radar = " --no-bag --with-radar" if kind == "radar" else ""
                detail = str(exc).removesuffix(" Re-run with overwrite=True.")
                raise ValueError(
                    f"{detail} Back up this file before replacing it with "
                    f"`go-devkit download -s {name}{radar} --out {shlex.quote(str(paths.root))} --overwrite`."
                ) from exc
        else:
            missing.append((name, kind, url, dest, digest, size))
    sync_bundled_calibrations(paths)
    for name, kind, url, dest, digest, size in missing:
        results[name][kind] = download_url(
            url, dest, overwrite=overwrite, expected_sha256=digest, expected_size=size
        )
    return results


def _clean_winter_sequences() -> list[str]:
    return list(load_odometry_tracks()["clean_winter_full"]["sequences"])


MINI_FILENAME = "go-mini-v2.zip"
MINI_SHA256 = "3fa3d94b148d99e73f3ad35a25b248043353c0b11b7a84f860861a618401f991"
MINI_SIZE = 7_489_098
# The transfer changed only the source URL in GO-Mini's NOTICE.txt.
_PRE_TRANSFER_MINI_SHA256 = "d708cbe9b5e0c98ee99ea3093560349d5323fe9c36956d1f05001919a0e8216b"
_PRE_TRANSFER_MINI_SIZE = 7_489_093
_PRE_TRANSFER_NOTICE_SHA256 = "9504cd79b650529cb99f0355dddb9081c37a74b98e171fe90c072a663508241b"
MINI_URL = f"https://raw.githubusercontent.com/unmannedlab/go-devkit/v{__version__}/samples/{MINI_FILENAME}"
MINI_CHECKOUT = Path(__file__).resolve().parents[2] / "samples" / MINI_FILENAME


def download_mini(
    root: str | Path | None = None, *, extract: bool = True, overwrite: bool = False
) -> Path:
    """Use the local sample when available, keeping it isolated from full annotations."""
    base = DataPaths.resolve(root).root
    archive = base / MINI_FILENAME
    target = archive.with_suffix("")
    if extract and target.exists() and not (target / EXTRACT_COMPLETE_MARKER).is_file():
        raise FileExistsError(
            f"Refusing to replace unmanaged directory {target}. Choose another root."
        )

    url = MINI_CHECKOUT.as_uri() if MINI_CHECKOUT.is_file() else MINI_URL
    digest = MINI_SHA256
    try:
        if (
            not overwrite
            and archive.is_file()
            and archive.stat().st_size == _PRE_TRANSFER_MINI_SIZE
            and _sha256_file(archive) == _PRE_TRANSFER_MINI_SHA256
        ):
            digest = _PRE_TRANSFER_MINI_SHA256
        else:
            download_url(
                url,
                archive,
                expected_sha256=MINI_SHA256,
                expected_size=MINI_SIZE,
                overwrite=overwrite,
            )
    except (OSError, RuntimeError, ValueError) as exc:
        reason = str(exc).removesuffix(" Re-run with overwrite=True.")
        message = (
            f"Could not prepare GO-Mini. {reason} "
            f"Copy a verified {MINI_FILENAME} to {archive} "
            f"(expected size {MINI_SIZE} bytes, SHA-256 {MINI_SHA256}), "
            f"or retry with `go-devkit download --task mini --overwrite --out {shlex.quote(str(base))}`."
        )
        error_type = ValueError if isinstance(exc, ValueError) else RuntimeError
        raise error_type(message) from exc
    if not extract:
        return archive
    return extract_zip(archive, target, overwrite=overwrite, verified_sha256=digest)


TRAJECTORY_VERSION = "v4.0.0"
TRAJECTORY_FOLDER = f"GO_trajectories_{TRAJECTORY_VERSION}"
TRAJECTORY_FILENAME = TRAJECTORY_FOLDER + ".zip"
TRAJECTORY_SIZE = 79_000_939
TRAJECTORY_SHA256 = "d32d4b709054fea8cd773beaa66a5d6638f0c514049bebcf1343c73f8c88bd0c"
TRAJECTORY_URL = (
    "https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/"
    f"trajectories/{TRAJECTORY_VERSION}/{TRAJECTORY_FILENAME}"
)


ROUTE1_VERSION = "v4.1.0"
ROUTE1_FOLDER = f"GO_route1_continuous_{ROUTE1_VERSION}"
ROUTE1_FILENAME = ROUTE1_FOLDER + ".zip"
ROUTE1_SIZE = 2_158_818
ROUTE1_SHA256 = "4ed43580fd02aebfe4d0b51ca63120f4aa427048e380cad2a6629682c5ea85b7"
ROUTE1_URL = (
    "https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/"
    f"trajectories/{ROUTE1_VERSION}/{ROUTE1_FILENAME}"
)


CONTINUOUS_VERSION = "v4.2.0"
CONTINUOUS_FOLDER = f"GO_continuous_{CONTINUOUS_VERSION}"
CONTINUOUS_FILENAME = CONTINUOUS_FOLDER + ".zip"
CONTINUOUS_SIZE = 18_118_876
CONTINUOUS_SHA256 = "22ca54135e83757f1d05f97ff0cb52afaf222c96e0e6f1f395976d9b9d7f16f3"
CONTINUOUS_URL = (
    "https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/"
    f"trajectories/{CONTINUOUS_VERSION}/{CONTINUOUS_FILENAME}"
)


def _trajectory_bundle(
    root: str | Path | None,
    *,
    version: str,
    folder_name: str,
    url: str,
    size: int,
    digest: str,
    index: str,
    extract: bool,
    overwrite: bool,
) -> Path:
    base = DataPaths.resolve(root).root / "trajectories" / version
    archive = base / (folder_name + ".zip")
    target = base / "unpacked"
    if extract and (
        target.is_symlink()
        or (target.exists() and not (target / EXTRACT_COMPLETE_MARKER).is_file())
    ):
        raise FileExistsError(f"Refusing to replace unmanaged directory {target}.")
    download_url(
        url,
        archive,
        expected_sha256=digest,
        expected_size=size,
        overwrite=overwrite,
    )
    if not extract:
        return archive
    folder = extract_zip(archive, target, overwrite=overwrite, verified_sha256=digest)
    payload = folder / folder_name
    if not (payload / index).is_file():
        raise ValueError(f"Missing {index} in {payload}. Restore the verified ZIP extraction.")
    return payload


def download_trajectories(
    root: str | Path | None = None, *, extract: bool = True, overwrite: bool = False
) -> Path:
    """Fetch the experimental fused trajectories independently of bags and GPS labels."""
    return _trajectory_bundle(
        root,
        version=TRAJECTORY_VERSION,
        folder_name=TRAJECTORY_FOLDER,
        url=TRAJECTORY_URL,
        size=TRAJECTORY_SIZE,
        digest=TRAJECTORY_SHA256,
        index="recordings.csv",
        extract=extract,
        overwrite=overwrite,
    )


def download_route1_continuous(
    root: str | Path | None = None, *, extract: bool = True, overwrite: bool = False
) -> Path:
    """Fetch the optional Route 1 reconstruction separately from the scan poses."""
    return _trajectory_bundle(
        root,
        version=ROUTE1_VERSION,
        folder_name=ROUTE1_FOLDER,
        url=ROUTE1_URL,
        size=ROUTE1_SIZE,
        digest=ROUTE1_SHA256,
        index="poses.csv",
        extract=extract,
        overwrite=overwrite,
    )


def download_continuous(
    root: str | Path | None = None, *, extract: bool = True, overwrite: bool = False
) -> Path:
    """Download 17 separate continuous tracks with flagged model samples."""
    return _trajectory_bundle(
        root,
        version=CONTINUOUS_VERSION,
        folder_name=CONTINUOUS_FOLDER,
        url=CONTINUOUS_URL,
        size=CONTINUOUS_SIZE,
        digest=CONTINUOUS_SHA256,
        index="recordings.csv",
        extract=extract,
        overwrite=overwrite,
    )


TASK_PRESETS: dict[str, dict[str, object]] = {
    "continuous": {},
    "trajectories": {},
    "route1-continuous": {},
    "mini": {},
    "rgb-seg": {"annotations": ["rgb_segmentation"]},
    "thermal-segmentation": {"annotations": ["lwir_segmentation", "lwir_segmentation_refined"]},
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
    fetch = {
        "trajectories": download_trajectories,
        "route1-continuous": download_route1_continuous,
        "continuous": download_continuous,
    }.get(task)
    if fetch is not None:
        folder = fetch(root, extract=extract, overwrite=overwrite)
        return {"root": str(paths.root), "task": task, "trajectories": str(folder)}
    if task == "mini":
        mini = download_mini(root, extract=extract, overwrite=overwrite)
        return {"root": str(paths.root), "task": task, "mini": str(mini)}
    spec = TASK_PRESETS[task]
    if "sequences" not in spec:
        sync_bundled_calibrations(paths, overwrite=overwrite and task == "calibrations")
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
