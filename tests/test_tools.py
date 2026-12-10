"""Tests for miniagent.tools."""

from __future__ import annotations

from pathlib import Path

from miniagent.config import Config
from miniagent.runner import Runner
from miniagent.tools import (
    ToolContext,
    edit_file,
    execute,
    list_files,
    openai_schemas,
    read_file,
    run_check,
    search,
    write_file,
)
from miniagent.workspace import Workspace
from scripts.make_sample_repo import make_sample_repo


def _make_ctx(repo: Path, protected_paths: set[str] | None = None) -> ToolContext:
    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="test-key")
    ws = Workspace(repo)
    runner = Runner(ws, cfg)
    return ToolContext(
        ws=ws,
        runner=runner,
        cfg=cfg,
        protected_paths=protected_paths or set(),
    )


def test_list_files_skips_git_and_pycache(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_sample_repo(repo)
    pycache = repo / "mathutils" / "__pycache__"
    pycache.mkdir()
    (pycache / "calc.cpython-314.pyc").write_bytes(b"\x00\x01")

    ctx = _make_ctx(repo)
    res = list_files(ctx)

    assert res.ok is True
    assert ".git" not in res.content
    assert "__pycache__" not in res.content
    assert "mathutils/" in res.content
    assert "calc.py" in res.content

    empty_res = list_files(ctx, path="")
    assert empty_res.ok is True
    assert "mathutils/" in empty_res.content

    none_res = list_files(ctx, path=None)
    assert none_res.ok is True
    assert "mathutils/" in none_res.content


def test_search_finds_def_divide_and_handles_invalid_regex(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_sample_repo(repo)
    ctx = _make_ctx(repo)

    res = search(ctx, "def divide")
    assert res.ok is True
    assert "mathutils/calc.py:" in res.content
    assert "def divide" in res.content

    empty_search = search(ctx, "def divide", path="")
    assert empty_search.ok is True
    assert "mathutils/calc.py:" in empty_search.content

    bad = search(ctx, "[unclosed")
    assert bad.ok is False
    assert "regex" in bad.content.lower() or "expression" in bad.content.lower()


def test_read_file_numbers_lines_and_cuts_at_400(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    big = repo / "long.txt"
    big.write_text("\n".join(f"line {i}" for i in range(1, 451)), encoding="utf-8")

    ctx = _make_ctx(repo)
    res = read_file(ctx, "long.txt")

    assert res.ok is True
    assert "   1 | line 1" in res.content
    assert " 400 | line 400" in res.content
    assert " 401 | line 401" not in res.content
    assert "401" in res.content

    # Binary file is refused.
    (repo / "raw.bin").write_bytes(b"hello\x00world")
    bin_res = read_file(ctx, "raw.bin")
    assert bin_res.ok is False


def test_edit_file_success_counts_protected_and_crlf(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "sample.py"
    target.write_bytes(b"a = 1\r\nb = 2\r\nc = 1\r\n")
    dup = repo / "dup.py"
    dup.write_text("dup\ndup\n", encoding="utf-8")
    locked = repo / "tests.py"
    locked.write_text("assert True\n", encoding="utf-8")

    ctx = _make_ctx(repo, protected_paths={"tests.py"})

    # 0 matches fails with count.
    zero = edit_file(ctx, "sample.py", "missing = 99", "missing = 100")
    assert zero.ok is False
    assert "0 matches" in zero.content

    # 2 matches fails with count.
    two = edit_file(ctx, "dup.py", "dup", "unique")
    assert two.ok is False
    assert "2 matches" in two.content

    # Protected path is refused.
    prot = edit_file(ctx, "tests.py", "assert True", "assert False")
    assert prot.ok is False
    assert "protected" in prot.content.lower()

    # Valid edit returns diff, updates changed_files, and preserves CRLF.
    ok = edit_file(ctx, "sample.py", "b = 2", "b = 20")
    assert ok.ok is True
    assert "--- a/sample.py" in ok.content
    assert "+++ b/sample.py" in ok.content
    assert "-b = 2" in ok.content
    assert "+b = 20" in ok.content
    assert "sample.py" in ctx.changed_files
    assert target.read_bytes() == b"a = 1\r\nb = 20\r\nc = 1\r\n"


def test_write_file_new_and_refuse_existing(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    existing = repo / "existing.py"
    existing.write_text("x = 1\n", encoding="utf-8")

    ctx = _make_ctx(repo)

    refused = write_file(ctx, "existing.py", "x = 2\n")
    assert refused.ok is False
    assert "edit_file" in refused.content

    created = write_file(ctx, "nested/new_file.py", "y = 1\n")
    assert created.ok is True
    assert "nested/new_file.py" in ctx.created_files
    assert "nested/new_file.py" in ctx.changed_files
    assert (repo / "nested" / "new_file.py").read_text(encoding="utf-8") == "y = 1\n"

    # Files created in this run can be overwritten by write_file.
    updated = write_file(ctx, "nested/new_file.py", "y = 2\n")
    assert updated.ok is True
    assert (repo / "nested" / "new_file.py").read_text(encoding="utf-8") == "y = 2\n"

    # Protected untracked path is refused by write_file.
    untracked = repo / "notes.txt"
    untracked.write_text("keep me\n", encoding="utf-8")
    prot_ctx = _make_ctx(repo, protected_paths={"notes.txt"})
    prot_write = write_file(prot_ctx, "notes.txt", "overwrite")
    assert prot_write.ok is False
    assert "protected" in prot_write.content.lower()
    assert untracked.read_text(encoding="utf-8") == "keep me\n"


def test_run_check_and_execute_validation(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_sample_repo(repo)
    ctx = _make_ctx(repo)

    check_ok = run_check(ctx, "python -m pytest -q")
    assert check_ok.ok is True
    assert "exit code: 1" in check_ok.content
    assert len(ctx.commands) == 1

    check_refused = run_check(ctx, "python -m pytest -q; echo hacked")
    assert check_refused.ok is False
    assert "REFUSED:" in check_refused.content

    unknown = execute("does_not_exist", {}, ctx)
    assert unknown.ok is False

    missing_arg = execute("read_file", {}, ctx)
    assert missing_arg.ok is False
    assert "Missing required argument" in missing_arg.content

    control = execute("finish", {"summary": "done"}, ctx)
    assert control.ok is False

    schemas = openai_schemas(["list_files", "read_file", "submit_plan", "finish"])
    assert len(schemas) == 4
    assert schemas[0]["type"] == "function"
    assert schemas[0]["function"]["name"] == "list_files"
