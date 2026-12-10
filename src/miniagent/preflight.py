"""Repository preflight: workspace jail, git guard, detection, and baseline test run."""

from __future__ import annotations

import shlex
from dataclasses import dataclass, replace
from pathlib import Path

from miniagent.config import Config
from miniagent.detect import ProjectInfo, detect
from miniagent.gitguard import GitGuard, GitSnapshot
from miniagent.runner import DEFAULT_ALLOWLIST, CommandResult, Runner
from miniagent.testcompare import TestRun, from_command_result, harness_test_command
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
    baseline_command: CommandResult | None = None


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
    baseline_command: CommandResult | None = None
    if project.test_command:
        harness_cmd = harness_test_command(project.test_command)
        baseline_command = replace(runner.run(harness_cmd), origin="harness")
        baseline = from_command_result(baseline_command)

    return Preflight(
        ws=ws,
        git=git,
        snapshot=snapshot,
        project=project,
        runner=runner,
        baseline=baseline,
        baseline_command=baseline_command,
    )


def build_tool_context(preflight: Preflight, cfg: Config) -> ToolContext:
    """Build a ToolContext whose protected_paths comes from the git snapshot."""
    return ToolContext(
        ws=preflight.ws,
        runner=preflight.runner,
        cfg=cfg,
        protected_paths=preflight.git.protected_paths(preflight.snapshot),
    )
