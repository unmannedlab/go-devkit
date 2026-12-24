"""Build the range index from verified, local GO v2 ZIPs. No network access."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from go_devkit.registry import list_annotations


def build(pkg, path):
    groups = []
    trees = {}
    with path.open("rb") as source, zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        starts = [e.header_offset for e in entries] + [archive.start_dir]
        if starts[0] != 0 or starts != sorted(set(starts)):
            raise ValueError("Expected contiguous entries in physical order")
        for info, start, end in zip(entries, starts, starts[1:]):
            name = Path(info.filename)
            split = next(
                (s for s in ("train", "val", "test") if s in name.parts or name.name == s + ".txt"),
                "shared",
            )
            if info.is_dir() or info.filename in trees:
                raise ValueError(info.filename)
            trees[info.filename] = (split, hashlib.sha256(archive.read(info)).hexdigest())
            if groups and groups[-1]["split"] == split:
                groups[-1]["end"] = end
            else:
                groups.append({"split": split, "start": start, "end": end})
        groups.append({"split": "shared", "start": archive.start_dir, "end": pkg.size_bytes})
        whole = hashlib.sha256()
        for group in groups:
            h = hashlib.sha256()
            while source.tell() < group["end"]:
                data = source.read(min(1024**2, group["end"] - source.tell()))
                if not data:
                    raise ValueError("Truncated archive")
                h.update(data)
                whole.update(data)
            group["sha256"] = h.hexdigest()
        if source.read(1) or whole.hexdigest() != pkg.sha256:
            raise ValueError(f"Source differs from registry: {path}")

    digests = {}
    for split in ("train", "val", "test"):
        h = hashlib.sha256()
        for name, (which, digest) in sorted(trees.items()):
            if which in (split, "shared"):
                h.update(f"{digest}  {name}\n".encode())
        digests[split] = h.hexdigest()
    return {"sha256": pkg.sha256, "ranges": groups, "trees": digests}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_directory", type=Path)
    args = parser.parse_args()
    index = {p.key: build(p, args.zip_directory / p.filename) for p in list_annotations()}
    print(json.dumps(index, indent=2))
