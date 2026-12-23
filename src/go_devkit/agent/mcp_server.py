"""Model Context Protocol (MCP) server exposing GO dataset metadata, calibration, and evaluation tools."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from go_devkit.calibration import Calibration
from go_devkit.config import DataPaths
from go_devkit.eval.captioning import evaluate_captions
from go_devkit.eval.odometry import evaluate_odometry
from go_devkit.eval.place_recognition import evaluate_place_recognition
from go_devkit.eval.segmentation import evaluate_segmentation_dirs
from go_devkit.eval.submission import validate_report
from go_devkit.io.annotations import load_caption_samples
from go_devkit.io.trajectory import Trajectory
from go_devkit.ontology import Ontology
from go_devkit.registry import (
    get_sequence,
    list_annotations,
    list_sequences,
    load_odometry_tracks,
)


def _allowed_roots() -> list[Path]:
    """Return filesystem roots permitted for MCP file/directory tool arguments."""
    env = os.environ.get("GO_MCP_ALLOWED_ROOTS")
    if env:
        return [Path(p).expanduser().resolve() for p in env.split(os.pathsep) if p.strip()]
    data_root = DataPaths.resolve().root
    roots = [data_root]
    cwd = Path.cwd().resolve()
    # Avoid implicitly trusting `/` or the user's entire home directory
    if cwd != Path("/") and cwd != Path.home().resolve() and cwd not in roots:
        roots.append(cwd)
    return roots


def resolve_confined_path(path_str: str) -> Path:
    """Resolve `path_str` and verify it stays within permitted MCP roots."""
    resolved = Path(path_str).expanduser().resolve()
    roots = _allowed_roots()
    for r in roots:
        if resolved == r or r in resolved.parents:
            return resolved
    raise PermissionError(
        f"Path '{resolved}' is outside permitted MCP roots ({[str(r) for r in roots]}). "
        "Set GO_MCP_ALLOWED_ROOTS to explicitly grant additional directories."
    )


def inspect_local_dataset(root: str | None = None) -> dict[str, Any]:
    """Scan local GO_DATA_ROOT and report available bags, radar archives, and annotations."""
    paths = DataPaths.resolve(root)
    seqs_present: list[dict[str, Any]] = []
    for s in list_sequences():
        bag_p = paths.find_bag(s.bag)
        rad_p = paths.find_radar_archive(s.radar_archive) if s.radar_archive else None
        if bag_p is not None or rad_p is not None:
            seqs_present.append(
                {
                    "sequence": s.name,
                    "campaign": s.campaign,
                    "bag_path": str(bag_p) if bag_p else None,
                    "radar_path": str(rad_p) if rad_p else None,
                    "known_issues": list(s.known_issues),
                }
            )
    anns_present = {
        pkg.key: str(p)
        for pkg in list_annotations()
        if (p := paths.find_annotation_dir(pkg.key)) is not None
    }
    return {
        "data_root": str(paths.root),
        "sequences_found": len(seqs_present),
        "sequences": seqs_present,
        "annotations": anns_present,
    }


def _import_mcp_server_cls():
    """Support both MCP Python SDK 1.x (`FastMCP`) and 2.x (`MCPServer`)."""
    try:
        from mcp.server.mcpserver import MCPServer  # MCP SDK >= 2.0
        return MCPServer
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP  # MCP SDK 1.x
        return FastMCP
    except ImportError as exc:
        raise ImportError(
            "Running the MCP server requires `mcp`. "
            "Install with: `pip install 'great-outdoors-devkit[mcp]'`"
        ) from exc


def create_mcp_server():
    """Instantiate an MCP server for The Great Outdoors Dataset (compatible with mcp 1.x and 2.x)."""
    server_cls = _import_mcp_server_cls()
    mcp = server_cls(
        "go-devkit",
        instructions=(
            "Tools for querying The Great Outdoors (GO) Multimodal Off-Road Dataset metadata, "
            "campaign calibrations (2024 vs 2025), 23-class ontology, local files, and benchmark metrics."
        ),
    )

    @mcp.tool()
    def go_list_sequences(
        campaign: str | None = None,
        season: str | None = None,
        clean_only: bool = False,
        with_radar_only: bool = False,
    ) -> list[dict[str, Any]]:
        """List GO dataset sequences with optional filtering by campaign ('2024'|'2025'), season, or health."""
        return [
            s.to_dict()
            for s in list_sequences(
                campaign=campaign,
                season=season,
                clean_only=clean_only,
                with_radar_only=with_radar_only,
            )
        ]

    @mcp.tool()
    def go_get_sequence_info(sequence: str) -> dict[str, Any]:
        """Return full metadata, known sensor health issues, and calibration summary for one sequence."""
        meta = get_sequence(sequence)
        calib = Calibration.for_sequence(meta.name)
        return {
            "sequence": meta.to_dict(),
            "calibration": calib.summary_dict(),
        }

    @mcp.tool()
    def go_get_calibration(
        sequence: str,
        target_frame: str | None = None,
        source_frame: str | None = None,
    ) -> dict[str, Any]:
        """Return campaign calibration summary and optional 4x4 SE(3) transform T_target_source."""
        if (target_frame is None) != (source_frame is None):
            raise ValueError("Provide both `target_frame` and `source_frame`, or omit both.")
        calib = Calibration.for_sequence(sequence)
        out: dict[str, Any] = calib.summary_dict()
        if target_frame is not None and source_frame is not None:
            T = calib.get_transform(target_frame, source_frame)
            out["transform"] = {
                "target_frame": target_frame,
                "source_frame": source_frame,
                "matrix_4x4": T.round(6).tolist(),
            }
        return out

    @mcp.tool()
    def go_get_ontology() -> dict[str, Any]:
        """Return the 23-class GO semantic ontology, RGB colors, traversability groups, and RELLIS-3D IDs."""
        return Ontology.load().to_dict()

    @mcp.tool()
    def go_list_annotations() -> list[dict[str, Any]]:
        """List curated annotation packages including RGB seg, LWIR seg, Refined LWIR masks, and RGB captions."""
        return [a.to_dict() for a in list_annotations()]

    @mcp.tool()
    def go_list_benchmark_tracks() -> dict[str, Any]:
        """List canonical odometry, SLAM, and cross-season benchmark sequence tracks."""
        return load_odometry_tracks()

    @mcp.tool()
    def go_inspect_local_dataset(root: str | None = None) -> dict[str, Any]:
        """Inspect a local dataset root directory (within allowed MCP roots) for downloaded assets."""
        confined = str(resolve_confined_path(root)) if root is not None else None
        return inspect_local_dataset(confined)

    @mcp.tool()
    def go_evaluate_odometry(
        pred_tum_path: str,
        gt_tum_path: str,
        align: str = "se3",
        strict: bool = True,
    ) -> dict[str, Any]:
        """Evaluate a predicted TUM trajectory against an RTK-GPS GT TUM trajectory."""
        pred_p = resolve_confined_path(pred_tum_path)
        gt_p = resolve_confined_path(gt_tum_path)
        try:
            est = Trajectory.from_tum(pred_p, strict=strict)
            gt = Trajectory.from_tum(gt_p, strict=strict)
        except Exception as exc:
            raise ValueError(f"Failed to load TUM trajectory file: {type(exc).__name__}") from None
        return evaluate_odometry(est, gt, align=align, strict=strict)

    @mcp.tool()
    def go_evaluate_segmentation(
        pred_dir: str,
        gt_dir: str,
        raw_gt_ids: bool = False,
        raw_pred_ids: bool = False,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Evaluate predicted semantic segmentation masks against GT masks (mIoU + traversability IoU)."""
        p_dir = resolve_confined_path(pred_dir)
        g_dir = resolve_confined_path(gt_dir)
        return evaluate_segmentation_dirs(
            p_dir,
            g_dir,
            raw_gt_ids=raw_gt_ids,
            raw_pred_ids=raw_pred_ids,
            strict=strict,
        )

    @mcp.tool()
    def go_evaluate_captioning(
        pred_json_path: str,
        gt_source_path: str,
        caption_type: str = "short",
        split: str | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Evaluate predicted off-road captions against GO caption annotations."""
        p_json = resolve_confined_path(pred_json_path)
        g_src = resolve_confined_path(gt_source_path)
        ctype = caption_type.lower()
        if ctype not in ("short", "long"):
            raise ValueError("caption_type must be 'short' or 'long'.")
        preds = json.loads(p_json.read_text(encoding="utf-8"))
        gt_samples = load_caption_samples(g_src, split=split)
        refs: dict[str, str] = {}
        for s in gt_samples:
            if s.sample_id in refs:
                raise ValueError(f"Duplicate reference caption sample_id '{s.sample_id}' in '{g_src}'.")
            refs[s.sample_id] = s.short_caption if ctype == "short" else s.long_caption
        return evaluate_captions(preds, refs, caption_type=ctype, strict=strict)

    @mcp.tool()
    def go_evaluate_place_recognition(
        query_tum_path: str,
        db_tum_path: str,
        pred_json_path: str,
        radius_m: float = 25.0,
        same_sequence_exclude_frames: int = 0,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Evaluate top-K retrieval predictions (`{"indices": [[...]], "scores": [[...]]}`) against TUM poses."""
        q_p = resolve_confined_path(query_tum_path)
        d_p = resolve_confined_path(db_tum_path)
        pred_p = resolve_confined_path(pred_json_path)
        q_traj = Trajectory.from_tum(q_p, strict=strict)
        d_traj = Trajectory.from_tum(d_p, strict=strict)
        if q_traj.ref_lla is None or d_traj.ref_lla is None:
            raise ValueError(
                "Both query and database TUM trajectories must include `# ref_lla: lat lon alt` headers "
                "to guarantee they share the same ENU coordinate origin."
            )
        if not np.allclose(q_traj.ref_lla, d_traj.ref_lla, rtol=0.0, atol=1e-7):
            raise ValueError(
                f"Query ref_lla {q_traj.ref_lla} != DB ref_lla {d_traj.ref_lla}. "
                "Export both trajectories with the exact same shared ref_lla."
            )
        payload = json.loads(pred_p.read_text(encoding="utf-8"))
        return evaluate_place_recognition(
            q_traj.positions,
            d_traj.positions,
            payload["indices"],
            payload.get("scores"),
            radius_m=radius_m,
            same_sequence_exclude_frames=same_sequence_exclude_frames,
            shared_ref_lla=q_traj.ref_lla,
            strict=strict,
        )

    @mcp.tool()
    def go_validate_report(
        report_path: str,
        require_submittable: bool = True,
    ) -> dict[str, Any]:
        """Validate a benchmark submission JSON report against the GO leaderboard schema."""
        p = resolve_confined_path(report_path)
        ok, errors = validate_report(p, require_submittable=require_submittable)
        return {"valid": ok, "errors": errors, "path": str(p)}

    return mcp


def run_mcp_stdio() -> None:
    """Run the GO Devkit MCP server over stdio."""
    server = create_mcp_server()
    server.run(transport="stdio")


def default_mcp_config(python_bin: str = "go-devkit", data_root: str = "~/go_dataset") -> str:
    """Return a ready-to-paste `mcp_config.json` block with explicit root confinement."""
    cfg = {
        "mcpServers": {
            "go-devkit": {
                "command": python_bin,
                "args": ["agent", "mcp"],
                "env": {
                    "GO_DATA_ROOT": data_root,
                    "GO_MCP_ALLOWED_ROOTS": data_root,
                },
            }
        }
    }
    return json.dumps(cfg, indent=2)
