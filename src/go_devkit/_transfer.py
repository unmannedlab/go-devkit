"""Retry and resume a known-length HTTP object or one checksum-pinned byte range."""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock
from tqdm import tqdm

from go_devkit._version import __version__


def partial_path(dest: Path) -> Path:
    return dest.with_name(f".{dest.name}.go-part")


@contextmanager
def transfer_lock(dest: Path):
    path = dest.with_name(f".{dest.name}.go-lock")
    if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
        raise ValueError(f"Unsafe lock path: {path}")
    lock = FileLock(str(path))
    try:
        lock.acquire(timeout=0)
    except TimeoutError:
        print(f"Waiting for another download of {dest.name}", file=sys.stderr)
        lock.acquire()
    try:
        yield
    finally:
        lock.release()


class IntegrityError(RuntimeError):
    """A staged download failed a content check and must not be reused."""


def _strong(tag: str | None) -> bool:
    return isinstance(tag, str) and bool(re.fullmatch(r'"[!#-~]*"', tag))


class _Restart(Exception):
    """Server rejected a previous validator or offset."""


class _ShortRead(Exception):
    pass


def _request(url, dest, part, meta, identity, offset, tag, timeout):
    start, end, total = identity["start"], identity["end"], identity["total"]
    bounded = start != 0 or end != total
    headers = {"User-Agent": f"great-outdoors-devkit/{__version__}", "Accept-Encoding": "identity"}
    if bounded or offset:
        headers["Range"] = f"bytes={start + offset}-{end - 1}"
    if offset:
        headers["If-Range"] = tag
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        info = response.headers
        etag = info.get("ETag")
        if offset and (response.status != 206 or etag != tag):
            raise _Restart
        if offset or bounded:
            expected = f"bytes {start + offset}-{end - 1}/{total}"
            if response.status != 206 or info.get("Content-Range") != expected:
                raise RuntimeError(
                    f"Server did not honor the exact byte range for {dest.name}: {expected}"
                )
        elif response.status != 200 or info.get("Content-Range"):
            raise RuntimeError(f"Expected a complete response for {dest.name}")
        if info.get("Content-Encoding", "identity").lower() != "identity":
            raise RuntimeError(f"Unexpected Content-Encoding for {dest.name}")
        if "text/html" in info.get("Content-Type", "").lower():
            raise RuntimeError(f"Unexpected HTML response for {dest.name}")
        length = end - start
        if "Content-Length" in info and info["Content-Length"] != str(length - offset):
            raise RuntimeError(f"Size mismatch for {dest.name}")
        if not offset:
            part.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            with meta.open("x", encoding="utf-8") as f:
                json.dump(dict(identity, etag=etag if _strong(etag) else None), f)
        with (
            part.open("ab" if offset else "xb") as out,
            tqdm(
                total=length, initial=offset, unit="B", unit_scale=True, desc=dest.name, leave=False
            ) as bar,
        ):
            while chunk := response.read(1024 * 1024):
                if out.tell() + len(chunk) > length:
                    raise RuntimeError(f"Excess response bytes for {dest.name}")
                out.write(chunk)
                bar.update(len(chunk))
            if out.tell() != length:
                raise _ShortRead(
                    f"Truncated download for {dest.name}: got {out.tell()} of {length}"
                )


@contextmanager
def staged_http(url, dest, digest, size, timeout, *, start=0, total=None):
    """Hold transfer_lock through validation and publication. Never persist URLs or credentials."""
    total = size if total is None else total
    identity = {
        "source": hashlib.sha256(url.encode()).hexdigest(),
        "sha256": digest.lower() if digest else None,
        "start": start,
        "end": start + size,
        "total": total,
    }
    part = partial_path(dest)
    meta = part.with_suffix(".go-meta")
    for path in (part, meta):
        if path.is_symlink() or (
            path.exists() and (not path.is_file() or path.stat().st_nlink != 1)
        ):
            raise ValueError(f"Unsafe staging path: {path}")
    # A bag may be interrupted before we receive its first response. Keep it
    # visible to offline verification and recovery even if no bytes arrived.
    if not digest and not part.exists():
        part.touch(exist_ok=False)
    for attempt in range(3):
        try:
            state = json.loads(meta.read_bytes())
        except (OSError, ValueError):
            state = {}
        tag = state.pop("etag", None) if isinstance(state, dict) else None
        offset = part.stat().st_size if part.exists() and state == identity else 0
        if offset == size and (digest or _strong(tag)):
            break
        if not _strong(tag) or offset > size:
            offset = 0
        try:
            _request(url, dest, part, meta, identity, offset, tag, timeout)
            break
        except _Restart:
            meta.unlink(missing_ok=True)
            reason = "Server declined resume"
        except urllib.error.HTTPError as exc:
            exc.close()
            if offset and exc.code in (412, 416):
                meta.unlink(missing_ok=True)
            elif exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            reason = f"HTTP {exc.code}"
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            _ShortRead,
        ) as exc:
            reason = str(exc)
        if attempt == 2:
            raise RuntimeError(
                f"{reason} after 3 attempts for {dest.name}. Retry the same download."
            )
        time.sleep(0.5 * 2**attempt)
    try:
        yield part
    except IntegrityError:
        part.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)
        raise
    else:
        part.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)
