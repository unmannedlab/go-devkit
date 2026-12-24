"""Install a single annotation split in a separate, loader-compatible data root."""

from __future__ import annotations

import hashlib
import json
import tempfile
import warnings
import zipfile
from pathlib import Path

from go_devkit._transfer import IntegrityError, partial_path, staged_http, transfer_lock
from go_devkit.config import DataPaths
from go_devkit.download import DEFAULT_HTTP_TIMEOUT_S, _annotation_destination, _sha256_file
from go_devkit.registry import REGISTRY_DIR, AnnotationPackage

SPLITS = ("train", "val", "test")


def split_index(pkg: AnnotationPackage, split: str):
    if split not in SPLITS:
        raise ValueError(f"Expected one of {SPLITS} for --split.")
    index = json.loads((REGISTRY_DIR / "annotation_ranges.json").read_text())[pkg.key]
    if index["sha256"] != pkg.sha256 or index["ranges"][-1]["end"] != pkg.size_bytes:
        raise ValueError(f"Split index does not match {pkg.filename}.")
    blocks = [b for b in index["ranges"] if b["split"] in ("shared", split)]
    return blocks, index["trees"][split]


def split_target(paths: DataPaths, pkg: AnnotationPackage, split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Expected one of {SPLITS} for --split.")
    return paths.root / "splits" / split / "annotations" / Path(pkg.filename).stem


def verify_tree(folder: Path, expected: str):
    """Hash the exact file list and bytes, independently of any completion marker."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Expected an extracted directory at {folder}")
    h = hashlib.sha256()
    for path in sorted(folder.rglob("*"), key=lambda p: p.relative_to(folder).as_posix()):
        if path.is_symlink():
            raise ValueError(f"Unexpected symbolic link: {path}")
        if path.is_file():
            name = path.relative_to(folder).as_posix()
            h.update(f"{_sha256_file(path)}  {name}\n".encode())
    if h.hexdigest() != expected:
        raise ValueError(
            f"Split contents differ at {folder}. Preserve local edits and choose a clean root."
        )


def split_cache(target):
    return target.with_name(f".{target.name}.ranges")


def _copy_block(source, output, block):
    h = hashlib.sha256()
    remaining = block["end"] - block["start"]
    output.seek(block["start"])
    while remaining:
        data = source.read(min(2**20, remaining))
        if not data:
            raise IntegrityError("Truncated annotation range")
        output.write(data)
        h.update(data)
        remaining -= len(data)
    if h.hexdigest() != block["sha256"]:
        raise IntegrityError(f"SHA-256 mismatch at archive offset {block['start']}")


def _assemble(pkg, blocks, archive, cache, output):
    """Recreate original offsets in private temporary storage, leaving gaps for omitted splits."""
    use_local = archive.is_file()
    for block in blocks:
        start = block["start"]
        if use_local:
            try:
                with archive.open("rb") as source:
                    source.seek(start)
                    _copy_block(source, output, block)
                continue
            except IntegrityError:
                warnings.warn(
                    f"Local ZIP {archive} differs from the v2 package. Leaving it untouched "
                    "and fetching the requested ranges separately.",
                    stacklevel=2,
                )
                use_local = False
        cached = cache / block["sha256"]
        if cached.is_symlink():
            raise ValueError(f"Unsafe cached block: {cached}")
        if cached.exists():
            try:
                with cached.open("rb") as source:
                    _copy_block(source, output, block)
            except IntegrityError:
                cached.unlink()
                raise
            continue
        with staged_http(
            pkg.url,
            cached,
            block["sha256"],
            block["end"] - start,
            DEFAULT_HTTP_TIMEOUT_S,
            start=start,
            total=pkg.size_bytes,
        ) as part:
            with part.open("rb") as source:
                _copy_block(source, output, block)
            part.replace(cached)


def _cleanup(cache, blocks):
    if not cache.is_dir():
        return
    for block in blocks:
        cached = cache / block["sha256"]
        part = partial_path(cached)
        for path in (cached, part, part.with_suffix(".go-meta")):
            path.unlink(missing_ok=True)
    if not any(cache.iterdir()):
        cache.rmdir()


def install_split(paths, pkg, split):
    target = split_target(paths, pkg, split)
    blocks, digest = split_index(pkg, split)
    archive = _annotation_destination(paths) / pkg.filename
    target.parent.mkdir(parents=True, exist_ok=True)
    with transfer_lock(target):
        cache = split_cache(target)
        if cache.is_symlink():
            raise ValueError(f"Unsafe cache: {cache}")
        if target.exists() or target.is_symlink():
            verify_tree(target, digest)
            _cleanup(cache, blocks)
            return target
        cache.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as stage:
            folder = Path(stage) / "extracted"
            with tempfile.TemporaryFile(dir=stage) as output:
                _assemble(pkg, blocks, archive, cache, output)
                # The central directory and every selected local record are pinned by SHA-256.
                with zipfile.ZipFile(output) as zf:
                    members = [
                        info
                        for info in zf.infolist()
                        if any(b["start"] <= info.header_offset < b["end"] for b in blocks)
                    ]
                    zf.extractall(folder, members)
            verify_tree(folder, digest)
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            folder.rename(target)
        _cleanup(cache, blocks)
    return target
