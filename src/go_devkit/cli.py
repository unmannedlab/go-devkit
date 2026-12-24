"""Unified CLI for The Great Outdoors (GO) Dataset Devkit (`go-devkit`)."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

import typer

from go_devkit import __version__
from go_devkit._assets import selection, verify_assets
from go_devkit.agent.installer import install_agent_skills
from go_devkit.agent.mcp_server import default_mcp_config, inspect_local_dataset, run_mcp_stdio
from go_devkit.audit import render_audit_markdown, run_dataset_audit
from go_devkit.calibration import Calibration
from go_devkit.config import DataPaths
from go_devkit.download import TASK_PRESETS, download_annotations, download_sequences, download_task
from go_devkit.eval.captioning import evaluate_captions
from go_devkit.eval.odometry import evaluate_odometry
from go_devkit.eval.segmentation import evaluate_segmentation_dirs
from go_devkit.eval.submission import build_benchmark_report, validate_report, write_report
from go_devkit.export.kitti import export_kitti_sequence
from go_devkit.export.mcap import export_patched_mcap
from go_devkit.export.oxford import export_oxford_radar_sequence
from go_devkit.io.annotations import load_caption_samples
from go_devkit.io.bag import GOSequence
from go_devkit.io.trajectory import Trajectory
from go_devkit.ontology import Ontology
from go_devkit.registry import (
    get_sequence,
    list_annotations,
    list_sequences,
    load_odometry_tracks,
)
from go_devkit.viz.rerun_viewer import visualize_sequence_rerun


class CaptionType(str, Enum):
    short = "short"
    long = "long"


class TrajFormat(str, Enum):
    tum = "tum"
    kitti = "kitti"


class RadarClock(str, Enum):
    radar = "radar"
    lidar = "lidar"


app = typer.Typer(
    name="go-devkit",
    help="SDK, benchmark harness, exporters, visualizer, and AI agent tools for The Great Outdoors Dataset.",
    no_args_is_help=True,
)
eval_app = typer.Typer(help="Run official GO dataset benchmark evaluations.")
export_app = typer.Typer(help="Export sequences to KITTI, Oxford Radar, MCAP, or GT trajectories.")
agent_app = typer.Typer(help="AI agent integrations: MCP server and skill/plugin installation.")

app.add_typer(eval_app, name="eval")
app.add_typer(export_app, name="export")
app.add_typer(agent_app, name="agent")


@app.command("version")
def cmd_version() -> None:
    """Print go-devkit version."""
    typer.echo(f"great-outdoors-devkit {__version__}")


@app.command("info")
def cmd_info(
    sequence: Optional[str] = typer.Argument(None, help="Optional sequence ID to inspect in detail."),
    campaign: Optional[str] = typer.Option(None, help="Filter by campaign ('2024' or '2025')."),
    clean_only: bool = typer.Option(False, help="Only list sequences with no known sensor issues."),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Display sequence metadata, calibration summary, known sensor issues, and ontology info."""
    if sequence is not None:
        meta = get_sequence(sequence)
        calib = Calibration.for_sequence(meta.name)
        payload = {"sequence": meta.to_dict(), "calibration": calib.summary_dict()}
        if as_json:
            typer.echo(json.dumps(payload, indent=2))
            return
        typer.echo(f"Sequence : {meta.name} (campaign={meta.campaign}, season={meta.season})")
        typer.echo(f"Length   : {meta.length_km:.2f} km | Duration: {meta.duration_min:.1f} min")
        typer.echo(f"Radar    : {meta.radar_archive or 'none'} (sync={meta.radar_sync_status})")
        typer.echo(f"Issues   : {', '.join(meta.known_issues) if meta.known_issues else 'none (clean)'}")
        typer.echo(f"T_lidar_radar xyz (m): {calib.T_lidar_radar[:3, 3].round(4).tolist()}")
        typer.echo(
            f"RTK GPS lever arm (m): {calib.rtk_gps.lever_arm_in_lidar_xyz_m.round(4).tolist()} "
            f"| dt={calib.rtk_gps.time_offset_s:+.5f}s"
        )
        return

    seqs = list_sequences(campaign=campaign, clean_only=clean_only)
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "sequences": [s.to_dict() for s in seqs],
                    "annotations": [a.to_dict() for a in list_annotations()],
                    "ontology_classes": Ontology.load().num_classes,
                    "tracks": list(load_odometry_tracks().keys()),
                },
                indent=2,
            )
        )
        return

    typer.echo(f"The Great Outdoors Dataset — {len(seqs)} sequences:")
    for s in seqs:
        flag = "clean" if s.is_clean else ",".join(s.known_issues)
        typer.echo(f"  [{s.campaign} {s.season:6s}] {s.name:48s} {s.length_km:5.2f} km  ({flag})")
    typer.echo("\nCurated annotation packages:")
    for a in list_annotations():
        typer.echo(f"  - {a.key:26s} ({a.modality}/{a.task}): {a.description}")


@app.command("download")
def cmd_download(
    task: Optional[str] = typer.Option(
        None,
        help=f"Task preset to download. Options: {', '.join(sorted(TASK_PRESETS))}",
    ),
    sequences: Optional[list[str]] = typer.Option(
        None, "--sequence", "-s", help="Specific sequence ID(s) to download."
    ),
    annotations: Optional[list[str]] = typer.Option(
        None, "--annotation", "-a", help="Specific annotation key(s) to download."
    ),
    with_bag: bool = typer.Option(True, "--bag/--no-bag", help="Download raw ROS 1 bag(s)."),
    with_radar: bool = typer.Option(
        False, "--with-radar", help="Download Oxford polar radar archive(s)."
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Dataset root directory (defaults to $GO_DATA_ROOT or ~/go_dataset).",
    ),
    overwrite: bool = typer.Option(
        False, help="Replace selected files, reusing checksum-matched archives."
    ),
    split: Optional[str] = typer.Option(
        None, help="Download only train, val or test into OUT/splits/SPLIT."
    ),
    resume: bool = typer.Option(
        False, help="Continue pending transfers in this root. With selectors, resume is automatic."
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="List destinations, presence and total payload sizes before cache reuse.",
    ),
) -> None:
    """Download annotations, calibrations, ROS bags, or radar archives."""
    paths = DataPaths.resolve(out)
    selected = task is not None or annotations or sequences
    if not selected and not resume:
        raise typer.BadParameter("Specify --task, --sequence, --annotation or --resume.")
    if overwrite and (resume or split):
        raise typer.BadParameter("--overwrite cannot be combined with --resume or --split.")
    try:
        assets = list(selection(paths, task, sequences, annotations, with_bag, with_radar, split))
        if not selected:
            assets = [a for a in assets if a.pending]
    except (KeyError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if dry_run:
        typer.echo(json.dumps([a.describe() for a in assets], indent=2))
        return
    try:
        if not selected:
            if not assets:
                typer.echo(
                    "No pending downloads. Rerun the original request to include files that never started.",
                    err=True,
                )
                raise typer.Exit(1)
            resumed, failures = [], []
            for asset in assets:
                try:
                    resumed.append(str(asset.resume(paths)))
                except (ValueError, RuntimeError, OSError) as exc:
                    failures.append({"path": str(asset.path), "error": str(exc)})
            res = {"resumed": resumed}
            if failures:
                typer.echo(json.dumps({**res, "failed": failures}, indent=2))
                raise typer.Exit(1)
        elif split:
            res = {
                "root": str(paths.root / "splits" / split),
                "split": split,
                "annotations": {a.key: str(a.resume(paths)) for a in assets},
            }
        elif task:
            res = download_task(task, root=out, overwrite=overwrite)
        else:
            res = {}
            if annotations:
                files = download_annotations(annotations, root=out, overwrite=overwrite)
                res.update({k: str(v) for k, v in files.items()})
            if sequences:
                raw = download_sequences(
                    sequences,
                    root=out,
                    include_bag=with_bag,
                    include_radar=with_radar,
                    overwrite=overwrite,
                )
                res.update({k: {n: str(p) for n, p in files.items()} for k, files in raw.items()})
    except (ValueError, RuntimeError, OSError) as exc:
        typer.echo(f"Download failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(res, indent=2))


@app.command("verify")
def cmd_verify(
    strict: bool = typer.Option(
        False, "--strict", help="Fail for files without a published checksum."
    ),
    root: Optional[Path] = typer.Option(
        None, "--root", "--out", "-o", help="Data root to inspect offline."
    ),
    task: Optional[str] = typer.Option(None, help="Require all files for this download preset."),
    sequences: Optional[list[str]] = typer.Option(None, "--sequence", "-s"),
    annotations: Optional[list[str]] = typer.Option(None, "--annotation", "-a"),
    with_bag: bool = typer.Option(True, "--bag/--no-bag"),
    with_radar: bool = typer.Option(False, "--with-radar"),
    split: Optional[str] = typer.Option(
        None, help="Verify all extracted files for the specified split."
    ),
) -> None:
    """Check cached archives, split directories and bundled calibrations without network access."""
    try:
        assets = list(
            selection(
                DataPaths.resolve(root), task, sequences, annotations, with_bag, with_radar, split
            )
        )
    except (KeyError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if task is None and not sequences and not annotations:
        assets = [a for a in assets if a.path.exists() or a.path.is_symlink() or a.pending]
    rows = verify_assets(assets)
    typer.echo(json.dumps(rows, indent=2))
    if not rows:
        typer.echo("No registered downloads found in this root.", err=True)
    if any(row["status"] == "unverified" for row in rows):
        typer.echo(
            "Warning: some files lack a registry checksum. Use --strict to require one.", err=True
        )
    allowed = {"verified"} if strict else {"verified", "unverified"}
    if not rows or any(row["status"] not in allowed for row in rows):
        raise typer.Exit(1)


@app.command("demo")
def cmd_demo(
    root: Annotated[
        Path | None, typer.Option(help="Dataset cache (defaults to GO_DATA_ROOT or ~/go_dataset).")
    ] = None,
    out: Annotated[
        Path, typer.Option("-o", "--out", help="Directory for index.html and scores.json.")
    ] = Path("go-demo"),
) -> None:
    """Explore GO-Mini in a browser. Fetches 7.49 MB on first use."""
    from go_devkit.datasets import GOMini
    from go_devkit.viz.annotations import write_demo

    existing = any((out / name).exists() for name in ("index.html", "scores.json"))
    if existing and not (out / ".go-demo").is_file():
        raise typer.BadParameter("Choose another --out to avoid overwriting existing files.")
    page = write_demo(GOMini(root), out)
    typer.echo(f"Open {page.resolve().as_uri()}")
    typer.echo(f"Per-scene scores: {page.with_name('scores.json')}")


@eval_app.command("seg")
def cmd_eval_seg(
    pred_dir: Path = typer.Option(..., help="Directory containing predicted segmentation masks."),
    gt_dir: Path = typer.Option(..., help="Directory containing ground-truth segmentation masks."),
    raw_gt_ids: bool = typer.Option(False, help="Treat GT mask pixel values as raw RELLIS-style IDs."),
    raw_pred_ids: bool = typer.Option(False, help="Treat predicted pixel values as raw RELLIS-style IDs."),
    strict: bool = typer.Option(True, "--strict/--partial", help="Enforce 100% coverage & valid class IDs."),
    split: str = typer.Option("unspecified", help="Split name recorded in report provenance."),
    method: str = typer.Option("unnamed", help="Method name recorded in output JSON."),
    out: Optional[Path] = typer.Option(None, "-o", help="Write standardized benchmark report JSON."),
) -> None:
    """Evaluate 2D semantic segmentation predictions (mIoU, per-class IoU, traversability IoU)."""
    res = evaluate_segmentation_dirs(
        pred_dir, gt_dir, raw_gt_ids=raw_gt_ids, raw_pred_ids=raw_pred_ids, strict=strict
    )
    report = build_benchmark_report(
        "semantic_segmentation",
        res,
        method_name=method,
        provenance={"split": split, "gt_dir": str(gt_dir), "pred_dir": str(pred_dir)},
    )
    if out is not None:
        write_report(report, out)
    typer.echo(json.dumps(report, indent=2, allow_nan=False))


@eval_app.command("odom")
def cmd_eval_odom(
    pred: Path = typer.Option(..., help="Estimated trajectory file in TUM format."),
    gt: Path = typer.Option(..., help="Ground-truth trajectory file in TUM format."),
    align: str = typer.Option("se3", help="Alignment mode: se3 | sim3 | start | none."),
    strict: bool = typer.Option(True, "--strict/--partial", help="Enforce >=95% route coverage & gap limits."),
    sequence: str = typer.Option("unspecified", help="Sequence ID recorded in report provenance."),
    method: str = typer.Option("unnamed", help="Method name recorded in output JSON."),
    out: Optional[Path] = typer.Option(None, "-o", help="Write standardized benchmark report JSON."),
) -> None:
    """Evaluate an estimated odometry/SLAM trajectory against RTK-GPS ground truth."""
    est_traj = Trajectory.from_tum(pred, strict=strict)
    gt_traj = Trajectory.from_tum(gt, strict=strict)
    res = evaluate_odometry(est_traj, gt_traj, align=align, strict=strict)
    report = build_benchmark_report(
        "odometry",
        res,
        method_name=method,
        provenance={
            "sequence": sequence,
            "gt_path": str(gt),
            "pred_path": str(pred),
            "ref_lla": list(gt_traj.ref_lla) if gt_traj.ref_lla is not None else None,
        },
    )
    if out is not None:
        write_report(report, out)
    typer.echo(json.dumps(report, indent=2, allow_nan=False))


@eval_app.command("caption")
def cmd_eval_caption(
    pred_json: Path = typer.Option(..., help="JSON mapping `{sample_id: predicted_caption}`."),
    gt_source: Annotated[
        Path | None, typer.Option(help="Caption package (default: auto-detect under GO_DATA_ROOT).")
    ] = None,
    caption_type: CaptionType = typer.Option(CaptionType.short, help="Caption target: short | long."),
    split: Optional[str] = typer.Option(None, help="Optional split filter (train/val/test)."),
    strict: bool = typer.Option(True, "--strict/--partial", help="Enforce 100% reference ID coverage."),
    method: str = typer.Option("unnamed", help="Method name recorded in output JSON."),
    out: Optional[Path] = typer.Option(None, "-o", help="Write standardized benchmark report JSON."),
) -> None:
    """Evaluate predicted off-road captions (sentence BLEU, ROUGE-L, Token-F1, terrain concept F1)."""
    preds = json.loads(pred_json.read_text(encoding="utf-8"))
    if gt_source is None:
        from go_devkit.config import DataPaths

        gt_source = DataPaths.resolve().require_annotation_dir("rgb_caption", "caption")
    gt_samples = load_caption_samples(gt_source, split=split)
    refs: dict[str, str] = {}
    for s in gt_samples:
        if s.sample_id in refs:
            raise typer.BadParameter(f"Duplicate reference caption ID '{s.sample_id}' in '{gt_source}'.")
        refs[s.sample_id] = s.short_caption if caption_type == CaptionType.short else s.long_caption
    res = evaluate_captions(preds, refs, caption_type=caption_type.value, strict=strict)
    report = build_benchmark_report(
        "captioning",
        res,
        method_name=method,
        provenance={"split": split or "all", "caption_type": caption_type.value},
    )
    if out is not None:
        write_report(report, out)
    typer.echo(json.dumps(report, indent=2, allow_nan=False))


@eval_app.command("validate")
def cmd_eval_validate(
    report_path: Path = typer.Argument(..., help="Benchmark report JSON to validate."),
    allow_partial: bool = typer.Option(False, help="Allow submittable=False exploratory reports."),
) -> None:
    """Validate a benchmark submission JSON report."""
    ok, errs = validate_report(report_path, require_submittable=not allow_partial)
    if ok:
        typer.echo(f"VALID: {report_path}")
    else:
        for e in errs:
            typer.echo(f"ERROR: {e}", err=True)
        raise typer.Exit(code=1)


@export_app.command("gt-traj")
def cmd_export_gt(
    sequence: str = typer.Argument(..., help="Sequence ID."),
    out: Path = typer.Option(..., "-o", help="Output trajectory file (.txt)."),
    fmt: TrajFormat = typer.Option(TrajFormat.tum, "--format", "--fmt", help="Output format: tum | kitti."),
    root: Optional[Path] = typer.Option(None, help="Dataset root directory."),
    bag: Optional[Path] = typer.Option(None, help="Explicit path to `.bag` file."),
) -> None:
    """Export calibrated LiDAR-frame RTK-GPS ground truth trajectory."""
    seq = GOSequence(sequence, root=root, bag_path=bag)
    traj, ref_lla = seq.load_rtk_gt_trajectory()
    if fmt == TrajFormat.tum:
        traj.to_tum(out)
    else:
        traj.to_kitti(out)
    typer.echo(f"Exported {len(traj)} poses ({traj.total_length_m():.1f} m, ref_lla={ref_lla}) -> {out}")


@export_app.command("kitti")
def cmd_export_kitti(
    sequence: str = typer.Argument(..., help="Sequence ID."),
    out_dir: Path = typer.Option(..., "-o", help="Output KITTI directory."),
    root: Optional[Path] = typer.Option(None, help="Dataset root directory."),
    bag: Optional[Path] = typer.Option(None, help="Explicit path to `.bag` file."),
    start: float = typer.Option(0.0, help="Start offset in seconds."),
    duration: Optional[float] = typer.Option(None, help="Optional duration in seconds."),
    stride: int = typer.Option(1, help="Export every N-th LiDAR scan."),
    images: bool = typer.Option(False, help="Also export stereo_left RGB and LWIR PNGs."),
    overwrite: bool = typer.Option(False, help="Replace existing managed outputs in out_dir."),
) -> None:
    """Export sequence to KITTI directory structure."""
    seq = GOSequence(sequence, root=root, bag_path=bag)
    meta = export_kitti_sequence(
        seq,
        out_dir,
        start_offset_s=start,
        duration_s=duration,
        stride=stride,
        include_images=images,
        overwrite=overwrite,
    )
    typer.echo(json.dumps(meta, indent=2))


@export_app.command("oxford")
def cmd_export_oxford(
    sequence: str = typer.Argument(..., help="Sequence ID."),
    out_dir: Path = typer.Option(..., "-o", help="Output Oxford Radar directory."),
    root: Optional[Path] = typer.Option(None, help="Dataset root directory."),
    radar: Optional[Path] = typer.Option(None, help="Explicit path to `.bag.tar.gz` or polar folder."),
    bag: Optional[Path] = typer.Option(None, help="Optional `.bag` path for RTK GT export."),
    stride: int = typer.Option(1, help="Export every N-th radar sweep."),
    max_scans: Optional[int] = typer.Option(None, help="Optional cap on exported radar sweeps."),
    clock: RadarClock = typer.Option(RadarClock.radar, help="Timestamp clock: radar | lidar."),
    overwrite: bool = typer.Option(False, help="Replace existing managed outputs in out_dir."),
) -> None:
    """Export synced Navtech sweeps into Oxford Radar RobotCar layout."""
    seq = GOSequence(sequence, root=root, bag_path=bag, radar_path=radar)
    meta = export_oxford_radar_sequence(
        seq, out_dir, stride=stride, max_scans=max_scans, clock=clock.value, overwrite=overwrite
    )
    typer.echo(json.dumps(meta, indent=2))


@export_app.command("mcap")
def cmd_export_mcap(
    sequence: str = typer.Argument(..., help="Sequence ID."),
    out: Path = typer.Option(..., "-o", help="Output `.mcap` file."),
    root: Optional[Path] = typer.Option(None, help="Dataset root directory."),
    bag: Optional[Path] = typer.Option(None, help="Explicit path to `.bag` file."),
    start: float = typer.Option(0.0, help="Start offset in seconds."),
    duration: Optional[float] = typer.Option(None, help="Optional duration in seconds."),
    overwrite: bool = typer.Option(False, help="Overwrite existing output MCAP."),
) -> None:
    """Convert ROS 1 `.bag` into a Foxglove-ready `.mcap` with calibrated TFs, PointClouds, and Images."""
    seq = GOSequence(sequence, root=root, bag_path=bag)
    res = export_patched_mcap(
        seq, out, start_offset_s=start, duration_s=duration, overwrite=overwrite
    )
    typer.echo(json.dumps(res, indent=2))


@app.command("audit")
def cmd_audit(
    root: Optional[Path] = typer.Option(None, "--root", help="Dataset root directory ($GO_DATA_ROOT)."),
    workspace: Optional[Path] = typer.Option(None, "--workspace", help="Optional workspace root for credential scan."),
    website: Optional[Path] = typer.Option(None, "--website", help="Optional website repo root for parity checks."),
    radar_dir: Optional[list[Path]] = typer.Option(None, "--radar-dir", help="Additional local radar archive directory(ies)."),
    verify_registry_hashes: bool = typer.Option(
        True,
        "--verify-registry-hashes/--skip-registry-hashes",
        help="Verify annotation ZIP SHA-256 against bundled registry (skip when auditing staged remediated ZIPs).",
    ),
    min_split_gap_s: float = typer.Option(
        300.0,
        "--min-split-gap-s",
        help="Minimum temporal separation (seconds) required between any two splits.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit nonzero on any non-PASS overall_status (including WARN or INCOMPLETE).",
    ),
    out_json: Optional[Path] = typer.Option(None, "--out-json", help="Write audit report JSON."),
    out_md: Optional[Path] = typer.Option(None, "--out-md", help="Write audit report Markdown."),
) -> None:
    """Run release-gate dataset integrity, leakage, radar, calibration, and parity audits."""
    report = run_dataset_audit(
        data_root=root,
        workspace_root=workspace,
        website_root=website,
        radar_dirs=radar_dir,
        verify_registry_hashes=verify_registry_hashes,
        min_split_gap_s=min_split_gap_s,
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_audit_markdown(report), encoding="utf-8")
    typer.echo(json.dumps({"overall_status": report["overall_status"], "status_counts": report["status_counts"]}, indent=2))
    status = report["overall_status"]
    if status == "FAIL" or (strict and status != "PASS"):
        raise typer.Exit(code=1)


@app.command("viz")
def cmd_viz(
    sequence: str = typer.Argument(..., help="Sequence ID."),
    root: Optional[Path] = typer.Option(None, help="Dataset root directory."),
    bag: Optional[Path] = typer.Option(None, help="Explicit path to `.bag` file."),
    radar: Optional[Path] = typer.Option(None, help="Explicit path to radar `.bag.tar.gz`."),
    start: float = typer.Option(0.0, help="Start offset in seconds."),
    duration: Optional[float] = typer.Option(60.0, help="Duration in seconds."),
    stride: int = typer.Option(2, help="Visualize every N-th LiDAR frame."),
    save_rrd: Optional[Path] = typer.Option(None, help="Save `.rrd` recording instead of spawning GUI."),
) -> None:
    """Launch synchronized multimodal visualization in Rerun."""
    seq = GOSequence(sequence, root=root, bag_path=bag, radar_path=radar)
    res = visualize_sequence_rerun(
        seq, start_offset_s=start, duration_s=duration, stride=stride, save_rrd=save_rrd
    )
    typer.echo(json.dumps(res, indent=2))


@agent_app.command("mcp")
def cmd_agent_mcp() -> None:
    """Start the go-devkit Model Context Protocol (MCP) server over stdio."""
    run_mcp_stdio()


@agent_app.command("mcp-config")
def cmd_agent_mcp_config() -> None:
    """Print ready-to-paste `mcp_config.json` snippet for Antigravity / Claude / Cursor."""
    typer.echo(default_mcp_config())


@agent_app.command("inspect-local")
def cmd_agent_inspect_local(
    root: Optional[Path] = typer.Option(None, help="Dataset root directory to scan."),
) -> None:
    """Scan local dataset root and emit JSON inventory of available files."""
    typer.echo(json.dumps(inspect_local_dataset(str(root) if root else None), indent=2))


@agent_app.command("install-skills")
def cmd_agent_install_skills(
    target: str = typer.Option(
        "workspace",
        help="Install target: workspace (.agents) | global (~/.gemini/config) | claude (.claude) | codex (.codex).",
    ),
    dest: Optional[Path] = typer.Option(None, help="Destination project directory (defaults to CWD)."),
    include_plugin: bool = typer.Option(True, help="Also install the Antigravity plugin bundle (workspace/global)."),
    include_agents_md: bool = typer.Option(False, help="Also copy AGENTS.md into the project root."),
    overwrite: bool = typer.Option(False, help="Overwrite existing installed skills/plugin/AGENTS.md."),
) -> None:
    """Install bundled GO Dataset skills & plugin for AI coding agents."""
    paths = install_agent_skills(
        target=target,
        dest_root=dest,
        include_plugin=include_plugin,
        include_agents_md=include_agents_md,
        overwrite=overwrite,
    )
    for p in paths:
        typer.echo(f"Installed: {p}")


if __name__ == "__main__":
    app()
