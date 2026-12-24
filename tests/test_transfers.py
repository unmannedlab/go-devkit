"""Exercise pinned HTTP transport and the CLI without an internet connection."""

import hashlib
import io
import json
import zipfile
from dataclasses import replace
from urllib.error import HTTPError

import pytest
from typer.testing import CliRunner

from go_devkit import _assets, _splits, _transfer, download
from go_devkit.cli import app
from go_devkit.registry import get_annotation, list_annotations, list_sequences

DATA = b"0123456789" * 80
URL = "https://example.invalid/file?secret=never-save"
TAG = '"original"'
KEY = "lwir_segmentation_refined"


class Reply(io.BytesIO):
    def __init__(self, body=DATA, status=200, etag=TAG, **headers):
        super().__init__(body)
        self.status = status
        self.headers = {"ETag": etag, **headers}


@pytest.fixture
def network(monkeypatch):
    responses, calls = [], []

    def serve(req, **kwargs):
        calls.append((req.get_header("Range"), req.get_header("If-range")))
        assert req.get_header("Accept-encoding") == "identity"
        reply = responses.pop(0)
        if isinstance(reply, int):
            raise HTTPError(URL, reply, "", {}, None)
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            return reply()
        return reply

    monkeypatch.setattr(_transfer.time, "sleep", lambda _: None)
    monkeypatch.setattr(_transfer.urllib.request, "urlopen", serve)
    return responses, calls


def fetch(dest, data=DATA, url=URL, **kwargs):
    return download.download_url(
        url,
        dest,
        expected_size=len(data),
        expected_sha256=hashlib.sha256(data).hexdigest(),
        **kwargs,
    )


def tail(n, etag=TAG):
    return Reply(DATA[n:], 206, etag, **{"Content-Range": f"bytes {n}-799/800"})


def test_resume_across_calls(tmp_path, network):
    replies, calls = network
    path = tmp_path / "asset"
    replies.extend([Reply(DATA[:111]), KeyboardInterrupt(), tail(111)])
    with pytest.raises(KeyboardInterrupt):
        fetch(path)
    assert not path.exists()
    assert _transfer.partial_path(path).stat().st_size == 111
    assert "secret" not in (tmp_path / ".asset.go-meta").read_text()
    assert fetch(path).read_bytes() == DATA
    assert calls == [(None, None), ("bytes=111-799", TAG), ("bytes=111-799", TAG)]
    assert not _transfer.partial_path(path).exists()
    assert fetch(path).read_bytes() == DATA


@pytest.mark.parametrize("declined", [200, 412, 416, 206])
def test_restart_if_server_declines_resume(tmp_path, network, declined):
    replies, calls = network
    response = {200: Reply(), 206: tail(100, '"new"')}.get(declined, declined)
    replies.extend([Reply(DATA[:100]), response, Reply()])
    assert fetch(tmp_path / "file").read_bytes() == DATA
    assert calls == [(None, None), ("bytes=100-799", TAG), (None, None)]


@pytest.mark.parametrize("tag", [None, 'W/"weak"', "invalid"])
def test_weak_or_missing_tag_restarts(tmp_path, network, tag):
    replies, calls = network
    replies.extend([Reply(DATA[:100], etag=tag), Reply()])
    assert fetch(tmp_path / "file").read_bytes() == DATA
    assert calls == [(None, None)] * 2


@pytest.mark.parametrize("change", ["url", "digest", "size", "metadata"])
def test_stale_identity(tmp_path, network, change):
    replies, calls = network
    replies.extend([Reply(DATA[:100]), KeyboardInterrupt()])
    dest = tmp_path / "file"
    with pytest.raises(KeyboardInterrupt):
        fetch(dest)
    if change == "metadata":
        (tmp_path / ".file.go-meta").write_bytes(b"{")
    data = {"digest": DATA[::-1], "size": DATA[:-1]}.get(change, DATA)
    replies.append(Reply(data))
    assert fetch(dest, data, URL + "x" if change == "url" else URL).read_bytes() == data
    assert calls[-1] == (None, None)


@pytest.mark.parametrize("bad", ["bytes 1-799/800", "bytes 100-798/800", "bytes 100-799/801", None])
def test_wrong_range_never_appends(tmp_path, network, bad):
    replies, _ = network
    replies.extend([Reply(DATA[:100]), Reply(DATA[100:], 206, **{"Content-Range": bad})])
    dest = tmp_path / "file"
    with pytest.raises(RuntimeError, match="range"):
        fetch(dest)
    assert _transfer.partial_path(dest).read_bytes() == DATA[:100]
    assert not dest.exists()


def test_retry_limit_and_corruption(tmp_path, network):
    replies, calls = network
    path = tmp_path / "file"
    path.write_bytes(b"existing")
    replies.extend([503, 429, TimeoutError(), 404, Reply(b"x" * len(DATA))])
    with pytest.raises(RuntimeError, match="3 attempts"):
        fetch(path, overwrite=True)
    with pytest.raises(HTTPError):
        fetch(path, overwrite=True)
    with pytest.raises(RuntimeError, match="SHA-256"):
        fetch(path, overwrite=True)
    assert len(calls) == 5 and path.read_bytes() == b"existing"
    assert not _transfer.partial_path(path).exists()


def test_lock_and_unsafe_paths(tmp_path, network):
    path = tmp_path / "file"
    other = tmp_path / "other"
    other.write_bytes(b"safe")
    _transfer.partial_path(path).symlink_to(other)
    with pytest.raises(ValueError, match="Unsafe"):
        fetch(path)
    assert other.read_bytes() == b"safe" and not network[1]


def test_resume_cli(tmp_path, network, monkeypatch):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("a.txt", "example")
    payload = data.getvalue()
    pkg = replace(
        get_annotation(KEY),
        url=URL,
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
    )
    monkeypatch.setattr(
        download, "get_annotation", lambda k: pkg if k == KEY else get_annotation(k)
    )
    replies, calls = network
    replies.extend(
        [
            Reply(payload[:50]),
            KeyboardInterrupt(),
            Reply(
                payload[50:],
                206,
                **{"Content-Range": f"bytes 50-{len(payload) - 1}/{len(payload)}"},
            ),
        ]
    )
    with pytest.raises(KeyboardInterrupt):
        download.download_annotations([KEY], root=tmp_path)
    runner = CliRunner()
    args = ["--out", str(tmp_path)]
    assert runner.invoke(app, ["verify", *args]).exit_code == 1
    result = runner.invoke(app, ["download", "--resume", *args])
    assert result.exit_code == 0, result.output
    assert calls[-1] == (f"bytes=50-{len(payload) - 1}", TAG)
    assert runner.invoke(app, ["verify", *args]).exit_code == 0
    path = tmp_path / "annotations" / pkg.filename
    plan = runner.invoke(app, ["download", "--dry-run", "--annotation", KEY, *args])
    assert json.loads(plan.output)[0]["exists"]
    # A verified extraction must not hide an interrupted ZIP replacement.
    path.unlink()
    replies.extend(
        [
            Reply(payload[:50]),
            KeyboardInterrupt(),
            Reply(
                payload[50:],
                206,
                **{"Content-Range": f"bytes 50-{len(payload) - 1}/{len(payload)}"},
            ),
        ]
    )
    with pytest.raises(KeyboardInterrupt):
        download.download_annotations([KEY], root=tmp_path, overwrite=True)
    result = runner.invoke(app, ["download", "--resume", *args])
    assert result.exit_code == 0 and path.read_bytes() == payload
    assert not _transfer.partial_path(path).exists()
    path.write_bytes(payload[:-1] + b"x")
    result = runner.invoke(app, ["verify", *args])
    assert result.exit_code == 1 and "SHA-256" in result.output


def test_split_plan(tmp_path, network):
    root = tmp_path / "new"
    plan = CliRunner().invoke(
        app,
        [
            "download",
            "--out",
            str(root),
            "--task",
            "thermal-segmentation",
            "--split",
            "val",
            "--dry-run",
        ],
    )
    assert plan.exit_code == 0, plan.output
    rows = json.loads(plan.output)
    assert [r["key"] for r in rows] == ["lwir_segmentation", KEY]
    assert sum(r["bytes"] for r in rows) == 72_012_681
    for pkg in list_annotations():
        for split in _splits.SPLITS:
            blocks, digest = _splits.split_index(pkg, split)
            assert 0 < sum(b["end"] - b["start"] for b in blocks) < pkg.size_bytes
            assert len(digest) == 64
    assert not root.exists() and not network[1]


@pytest.mark.parametrize(
    "args",
    [
        ["--task", "mini", "--split", "val"],
        ["--task", "caption", "--split", "../test"],
        ["--task", "caption", "--split", ""],
        ["--task", "rgb-seg", "--with-radar"],
        ["--sequence", "2025-01-24-09-44-24_newcal", "--sequence", "bad"],
        ["--annotation", KEY, "--sequence", "bad"],
        ["--sequence", "2025-01-24-09-44-24_newcal", "--no-bag"],
        ["--sequence", "2025-01-24-09-44-24_newcal", "--split", "val"],
        ["--task", "caption", "--split", "test", "--overwrite"],
        ["--resume", "--overwrite"],
    ],
)
def test_invalid_request_precedes_io(tmp_path, network, args):
    root = tmp_path / "new"
    result = CliRunner().invoke(app, ["download", "--out", str(root), *args])
    assert result.exit_code != 0 and not root.exists() and not network[1]


def test_migrated_bucket_registry():
    base = "https://huggingface.co/buckets/maskjp/the-great-outdoors-dataset/resolve/"
    seqs = list_sequences()
    assert len(seqs) == 17
    assert sum(seq.radar_archive is not None for seq in seqs) == 16
    for seq in seqs:
        assert seq.bag_url == base + "bags/" + seq.bag
        assert seq.bag_size_bytes > 0
        if seq.radar_archive:
            assert seq.radar_url == base + "radar_data/" + seq.radar_archive
            assert seq.radar_size_bytes > 0
            assert len(bytes.fromhex(seq.radar_sha256)) == 32


def test_radar_selection_and_unverified_bag(tmp_path, network, monkeypatch):
    seq = next(s for s in list_sequences() if s.radar_sha256)
    args = ["--sequence", seq.name, "--out", str(tmp_path)]
    runner = CliRunner()
    result = runner.invoke(app, ["download", *args, "--with-radar", "--no-bag", "--dry-run"])
    [row] = json.loads(result.output)
    assert (
        row["kind"] == "radar"
        and row["bytes"] == seq.radar_size_bytes
        and row["checksum_available"]
    )
    (tmp_path / "bags").mkdir()
    (tmp_path / "bags" / seq.bag).write_bytes(b"#ROSBAG V2.0\n")
    result = runner.invoke(app, ["verify", *args])
    assert result.exit_code == 1 and "invalid" in result.output
    # Simulate a correctly sized bag without creating a multi-gigabyte test file.
    small = replace(seq, bag_size_bytes=(tmp_path / "bags" / seq.bag).stat().st_size)
    monkeypatch.setattr(download, "get_sequence", lambda name: small)
    result = runner.invoke(app, ["verify", *args])
    assert result.exit_code == 0 and "unverified" in result.output
    assert runner.invoke(app, ["verify", *args, "--strict"]).exit_code == 1
    assert not network[1]


def test_concurrent_winner(tmp_path, network):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    path = tmp_path / "download"
    first = Event()
    release = Event()

    def slow():
        first.set()
        assert release.wait(5)
        return Reply()

    network[0].append(slow)
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(fetch, path)
        assert first.wait(5)
        b = pool.submit(fetch, path)
        release.set()
        assert a.result() == b.result() == path
    assert path.read_bytes() == DATA and len(network[1]) == 1


def test_completed_body_survives_interrupt(tmp_path, network, monkeypatch):
    dest = tmp_path / "download"
    network[0].append(Reply())
    with monkeypatch.context() as patch:

        def stop(_):
            raise KeyboardInterrupt()

        patch.setattr(download, "_sha256_file", stop)
        with pytest.raises(KeyboardInterrupt):
            fetch(dest)
    assert _transfer.partial_path(dest).read_bytes() == DATA
    assert fetch(dest).read_bytes() == DATA and len(network[1]) == 1


def test_pending_overwrite_preserves_original(tmp_path, network):
    dest = tmp_path / download.MINI_FILENAME
    dest.write_bytes(b"old")
    _transfer.partial_path(dest).write_bytes(b"new")
    result = CliRunner().invoke(app, ["download", "--resume", "--out", str(tmp_path)])
    assert result.exit_code == 1 and "--overwrite" in result.output
    assert dest.read_bytes() == b"old" and not network[1]


def test_unpinned_size(tmp_path):
    bag = tmp_path / "one.bag"
    bag.write_bytes(b"#ROSBAG V2.0\n")
    item = _assets.Asset("bag", "one", bag, 123, None)
    assert _assets.verify_assets([item])[0]["status"] == "invalid"


@pytest.fixture
def split_zip(tmp_path, monkeypatch):
    from pathlib import Path
    from runpy import run_path

    build = run_path(str(Path(__file__).parents[1] / "examples/build_split_index.py"))["build"]
    source = tmp_path / "test.zip"
    with zipfile.ZipFile(source, "w") as zf:
        zf.writestr("metadata.json", "{}")
        for split in ("test", "train", "val"):
            zf.writestr(f"masks/{split}/frame.png", DATA)
    data = source.read_bytes()
    pkg = replace(
        get_annotation(KEY), url=URL, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)
    )
    index = build(pkg, source)
    (tmp_path / "annotation_ranges.json").write_text(json.dumps({KEY: index}))
    monkeypatch.setattr(_splits, "REGISTRY_DIR", tmp_path)
    monkeypatch.setattr(
        download, "get_annotation", lambda k: pkg if k == KEY else get_annotation(k)
    )
    blocks, _ = _splits.split_index(pkg, "train")
    expected = []
    responses = []
    for block in blocks:
        a, b = block["start"], block["end"]
        expected.append((f"bytes={a}-{b - 1}", None))
        responses.append(
            Reply(data[a:b], 206, **{"Content-Range": f"bytes {a}-{b - 1}/{len(data)}"})
        )
    args = ["--out", str(tmp_path), "--annotation", KEY, "--split", "train"]
    target = tmp_path / "splits/train/annotations/go_lwir_segmentation_refined"
    return args, target, responses, expected


def test_only_requested_ranges_and_cache_recovery(split_zip, network, monkeypatch):
    args, target, replies, expected = split_zip
    runner = CliRunner()
    network[0].extend([replies[0], KeyboardInterrupt(), *replies[1:]])
    assert runner.invoke(app, ["download", *args]).exit_code != 0
    assert not target.exists()
    with monkeypatch.context() as patch:

        def crash(*_):
            raise KeyboardInterrupt()

        patch.setattr(_splits, "_cleanup", crash)
        assert runner.invoke(app, ["download", *args]).exit_code != 0
    assert target.is_dir() and _splits.split_cache(target).is_dir()
    result = runner.invoke(app, ["download", *args])
    assert result.exit_code == 0, result.output
    assert not _splits.split_cache(target).exists()
    assert network[1] == [expected[0], expected[1], *expected[1:]]
    assert not (target / "masks/val").exists()
    assert runner.invoke(app, ["verify", *args]).exit_code == 0
    path = target / "masks/train/frame.png"
    path.write_bytes(b"edited")
    assert runner.invoke(app, ["verify", *args]).exit_code == 1
    assert runner.invoke(app, ["download", *args]).exit_code == 1
    assert path.read_bytes() == b"edited"


@pytest.mark.parametrize("mode", ["ignored", "corrupt"])
def test_bounded_request_refuses_full_or_corrupt_content(split_zip, network, mode):
    args, target, replies, _ = split_zip
    if mode == "corrupt":
        replies[0].write(b"X")
        replies[0].seek(0)
        network[0].append(replies[0])
    else:
        network[0].append(Reply())
    result = CliRunner().invoke(app, ["download", *args])
    assert result.exit_code == 1 and not target.exists()
    assert ("SHA-256" if mode == "corrupt" else "range") in result.output
    assert len(network[1]) == 1


def test_bag_interrupt_verify_resume(tmp_path, network, monkeypatch):
    body = b"#ROSBAG V2.0\n" + DATA
    seq = replace(list_sequences()[0], bag_size_bytes=len(body), bag_url=URL)
    monkeypatch.setattr(download, "get_sequence", lambda name: seq)
    monkeypatch.setattr(_assets, "list_sequences", lambda: [seq])
    replies, calls = network
    replies.extend(
        [
            503,
            Reply(body[:64]),
            KeyboardInterrupt(),
            Reply(body[64:], 206, **{"Content-Range": f"bytes 64-{len(body) - 1}/{len(body)}"}),
        ]
    )
    root = ["--out", str(tmp_path)]
    runner = CliRunner()
    result = runner.invoke(app, ["download", "-s", seq.name, *root])
    assert result.exit_code != 0
    result = runner.invoke(app, ["verify", *root])
    assert result.exit_code == 1 and "incomplete" in result.output
    result = runner.invoke(app, ["download", "--resume", *root])
    assert result.exit_code == 0, result.output
    assert calls == [(None, None)] * 2 + [(f"bytes=64-{len(body) - 1}", TAG)] * 2
    assert (tmp_path / "bags" / seq.bag).read_bytes() == body
    result = runner.invoke(app, ["verify", "--strict", *root])
    assert result.exit_code == 1 and "unverified" in result.output
    result = runner.invoke(app, ["download", "--resume", *root])
    assert result.exit_code == 1 and "No pending downloads" in result.output


def test_bag_rejects_wrong_size_before_streaming(tmp_path, network):
    class NoRead(Reply):
        def read(self, n):
            pytest.fail("Read body with invalid advertised size")

    network[0].append(NoRead(**{"Content-Length": "789"}))
    file = tmp_path / "raw.bag"
    with pytest.raises(RuntimeError, match="Size mismatch"):
        download.download_url(URL, file, expected_size=800)
    assert not file.exists()


def test_sequence_preflight_before_transfer(tmp_path, network):
    first, last = list_sequences()[:2]
    (tmp_path / "bags").mkdir()
    (tmp_path / "bags" / last.bag).write_bytes(b"#ROSBAG V2.0\n")
    with pytest.raises(ValueError, match=f"download -s {last.name} .*--overwrite"):
        download.download_sequences([first.name, last.name], root=tmp_path)
    assert not network[1]


def test_sequence_reuses_digest_and_protects_calibration(tmp_path, network, monkeypatch):
    content = b"\x1f\x8b" + DATA
    seq = replace(
        list_sequences()[0],
        radar_size_bytes=len(content),
        radar_sha256=hashlib.sha256(content).hexdigest(),
    )
    monkeypatch.setattr(download, "get_sequence", lambda name: seq)
    cal = tmp_path / "calibration" / "calib_2025.yaml"
    cal.parent.mkdir()
    cal.write_text("custom")
    target = tmp_path / "radar_data" / seq.radar_archive
    target.parent.mkdir()
    target.write_bytes(content)
    part = _transfer.partial_path(target)
    part.hardlink_to(target)
    with pytest.warns(UserWarning, match="Preserved"):
        download.download_sequences(
            [seq.name], root=tmp_path, include_bag=False, include_radar=True, overwrite=True
        )
    assert target.read_bytes() == content and not part.exists()
    assert cal.read_text() == "custom" and not network[1]
    download.download_task("calibrations", root=tmp_path, overwrite=True)
    assert cal.read_text() != "custom"


def test_one_partial_does_not_block_another(tmp_path, network, monkeypatch):
    mini = tmp_path / download.MINI_FILENAME
    mini.write_bytes(b"old")
    _transfer.partial_path(mini).write_bytes(b"partial")
    content = b"\x1f\x8b" + DATA
    seq = replace(
        list_sequences()[0],
        radar_size_bytes=len(content),
        radar_sha256=hashlib.sha256(content).hexdigest(),
    )
    monkeypatch.setattr(download, "get_sequence", lambda name: seq)
    monkeypatch.setattr(_assets, "list_sequences", lambda: [seq])
    target = tmp_path / "radar_data" / seq.radar_archive
    target.parent.mkdir()
    _transfer.partial_path(target).write_bytes(b"pending")
    network[0].append(Reply(content))
    result = CliRunner().invoke(app, ["download", "--resume", "--out", str(tmp_path)])
    assert result.exit_code == 1, result.output
    report = json.loads(result.stdout)
    assert report["resumed"] == [str(target)] and report["failed"][0]["path"] == str(mini)
    assert mini.read_bytes() == b"old" and target.read_bytes() == content


def test_split_preserves_legacy_zip_and_fetches_ranges(split_zip, network, tmp_path):
    args, target, replies, expected = split_zip
    archive = tmp_path / "annotations" / get_annotation(KEY).filename
    archive.parent.mkdir()
    archive.write_bytes(b"PKlegacy")
    network[0].extend(replies)
    with pytest.warns(UserWarning, match="Local ZIP"):
        result = CliRunner().invoke(app, ["download", *args])
    assert result.exit_code == 0, result.output
    assert archive.read_bytes() == b"PKlegacy" and network[1] == expected
    assert (target / "masks/train/frame.png").read_bytes() == DATA
