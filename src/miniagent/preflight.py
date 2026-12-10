"""Repository preflight: workspace jail, git guard, detection, and baseline test run."""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path

from miniagent.config import Config
from miniagent.detect import ProjectInfo, detect
from miniagent.gitguard import GitGuard, GitSnapshot
from miniagent.runner import DEFAULT_ALLOWLIST, Runner
from miniagent.testcompare import TestRun, from_command_result
from miniagent.tools import ToolContext
from miniagent.workspace import Workspace


@dataclass
class Preflight:
    """Validated repository state and baseline test outcome produced before the agent loop."""

    ws: Workspace
    git: GitGuard
    snapshot: GitSnapshot
    project: ProjectInfo
    runner: Runner
    baseline: TestRun | None


def run_preflight(repo_path: str | Path, cfg: Config) -> Preflight:
    """Validate the target git repo, detect its stack, and run baseline tests once."""
    ws = Workspace(repo_path)
    git = GitGuard(ws)
    git.ensure_repo()
    snapshot = git.snapshot()
    project = detect(ws)

    allowlist: list[tuple[str, ...]] = list(DEFAULT_ALLOWLIST)
    if project.test_command:
        cmd_prefix = tuple(shlex.split(project.test_command.replace("\\", "/")))
        if cmd_prefix and cmd_prefix not in allowlist:
            allowlist.append(cmd_prefix)

    runner = Runner(ws, cfg, allowlist=allowlist)

    baseline: TestRun | None = None
    if project.test_command:
        baseline = from_command_result(runner.run(project.test_command))

    return Preflight(
        ws=ws,
        git=git,
        snapshot=snapshot,
        project=project,
        runner=runner,
        baseline=baseline,
    )


def build_tool_context(preflight: Preflight, cfg: Config) -> ToolContext:
    """Build a ToolContext whose protected_paths comes from the git snapshot."""
    return ToolContext(
        ws=preflight.ws,
        runner=preflight.runner,
        cfg=cfg,
        protected_paths=preflight.git.protected_paths(preflight.snapshot),
    )
