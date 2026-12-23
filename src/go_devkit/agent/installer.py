"""Install bundled AI agent skills, rules, and Antigravity plugin into any workspace or global config."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path


def _locate_agent_assets() -> tuple[Path, Path]:
    """Locate bundled `.agents/` directory and `AGENTS.md` (works in editable repo and built wheel)."""
    pkg_dir = Path(__file__).resolve().parent.parent
    wheel_assets = pkg_dir / "agent_assets"
    if (wheel_assets / ".agents").is_dir():
        return wheel_assets / ".agents", wheel_assets / "AGENTS.md"

    repo_root = pkg_dir.parent.parent
    if (repo_root / ".agents").is_dir():
        return repo_root / ".agents", repo_root / "AGENTS.md"

    raise FileNotFoundError(
        f"Bundled agent assets not found at {wheel_assets} or {repo_root}."
    )


def _paths_overlap(src: Path, dst: Path) -> bool:
    s = src.resolve()
    d = dst.resolve()
    return s == d or s in d.parents or d in s.parents


def _safe_copy_tree(src: Path, dst: Path, *, overwrite: bool) -> Path:
    """Copy a directory safely using staging, never deleting overlapping source paths."""
    if _paths_overlap(src, dst):
        return dst
    if dst.exists() and not overwrite:
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".go_devkit_stage_") as stage:
        staged = Path(stage) / dst.name
        shutil.copytree(src, staged)
        backup: Path | None = None
        if dst.exists():
            backup = Path(stage) / f"{dst.name}.bak"
            dst.rename(backup)
        try:
            staged.rename(dst)
        except Exception:
            if backup is not None and backup.exists() and not dst.exists():
                backup.rename(dst)
            raise
    return dst


def install_agent_skills(
    target: str = "workspace",
    *,
    dest_root: str | Path | None = None,
    include_plugin: bool = True,
    include_agents_md: bool = False,
    overwrite: bool = False,
) -> list[Path]:
    """Copy GO Devkit skills (and optionally plugin / AGENTS.md) into an agent configuration root.

    Supported targets:
      - 'workspace': `<dest_root or cwd>/.agents/` (Antigravity / universal `.agents` standard)
      - 'global': `~/.gemini/config/` (Antigravity machine-global customizations)
      - 'claude': `<dest_root or cwd>/.claude/` (Claude Code skills directory)
      - 'codex': `<dest_root or cwd>/.codex/` (Codex CLI skills directory)
    """
    src_agents, src_agents_md = _locate_agent_assets()
    base = Path(dest_root).expanduser().resolve() if dest_root else Path.cwd().resolve()

    target_l = target.lower()
    if target_l == "workspace":
        cfg_root = base / ".agents"
    elif target_l == "global":
        cfg_root = Path.home() / ".gemini" / "config"
    elif target_l == "claude":
        cfg_root = base / ".claude"
    elif target_l == "codex":
        cfg_root = base / ".codex"
    else:
        raise ValueError(
            f"Unsupported target '{target}'. Expected 'workspace', 'global', 'claude', or 'codex'."
        )

    installed: list[Path] = []
    src_skills = src_agents / "skills"
    dst_skills = cfg_root / "skills"
    dst_skills.mkdir(parents=True, exist_ok=True)

    for skill_dir in sorted(src_skills.iterdir()):
        if not skill_dir.is_dir():
            continue
        dst = dst_skills / skill_dir.name
        installed.append(_safe_copy_tree(skill_dir, dst, overwrite=overwrite))

    if include_plugin and target_l in ("workspace", "global"):
        src_plugin = src_agents / "plugins" / "go-devkit"
        if src_plugin.is_dir():
            dst_plugin = cfg_root / "plugins" / "go-devkit"
            installed.append(_safe_copy_tree(src_plugin, dst_plugin, overwrite=overwrite))

    if include_agents_md and src_agents_md.is_file():
        dst_md = base / "AGENTS.md"
        if not _paths_overlap(src_agents_md, dst_md) and (not dst_md.exists() or overwrite):
            shutil.copy2(src_agents_md, dst_md)
        installed.append(dst_md)

    return installed
