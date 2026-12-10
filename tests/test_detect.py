"""Tests for miniagent.detect."""

from __future__ import annotations

import json
from pathlib import Path

from miniagent.detect import detect
from miniagent.workspace import Workspace


def test_detect_python_pytest_ini_and_readme(tmp_path: Path) -> None:
    (tmp_path / "pytest.ini").write_text("[pytest]\ntestpaths = tests\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "helper.py").write_text("y = 2\n", encoding="utf-8")

    info = detect(Workspace(tmp_path))

    assert info.languages == ["Python"]
    assert info.test_command == "python -m pytest -q"
    assert any("pytest.ini" in item for item in info.evidence)
    assert "README.md" in info.instruction_files


def test_detect_python_pyproject_and_docs_cap(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\n",
        encoding="utf-8",
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(7):
        (docs / f"doc{i}.md").write_text(f"# Doc {i}\n", encoding="utf-8")

    info = detect(Workspace(tmp_path))

    assert info.test_command == "python -m pytest -q"
    assert any("pyproject.toml" in item for item in info.evidence)
    assert len([p for p in info.instruction_files if p.startswith("docs/")]) == 5


def test_detect_node_with_real_test_script(tmp_path: Path) -> None:
    (tmp_path / "index.js").write_text("console.log(1);\n", encoding="utf-8")
    (tmp_path / "package.json").write_text(
        json.dumps({"name": "demo", "scripts": {"test": "node --test"}}),
        encoding="utf-8",
    )

    info = detect(Workspace(tmp_path))

    assert info.languages == ["JavaScript"]
    assert info.test_command == "npm test"
    assert any("package.json" in item for item in info.evidence)


def test_detect_node_with_default_placeholder_returns_none(tmp_path: Path) -> None:
    (tmp_path / "index.js").write_text("console.log(1);\n", encoding="utf-8")
    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "name": "demo",
                "scripts": {"test": 'echo "Error: no test specified" && exit 1'},
            }
        ),
        encoding="utf-8",
    )

    info = detect(Workspace(tmp_path))

    assert info.test_command is None
    assert info.notes


def test_detect_go_and_rust(tmp_path: Path) -> None:
    go_dir = tmp_path / "go_proj"
    go_dir.mkdir()
    (go_dir / "go.mod").write_text("module example.com/demo\n", encoding="utf-8")
    (go_dir / "main.go").write_text("package main\n", encoding="utf-8")

    go_info = detect(Workspace(go_dir))
    assert go_info.languages == ["Go"]
    assert go_info.test_command == "go test ./..."

    rust_dir = tmp_path / "rust_proj"
    rust_dir.mkdir()
    (rust_dir / "Cargo.toml").write_text("[package]\nname='demo'\n", encoding="utf-8")
    (rust_dir / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

    rust_info = detect(Workspace(rust_dir))
    assert rust_info.languages == ["Rust"]
    assert rust_info.test_command == "cargo test"


def test_detect_empty_repo_and_makefile_note(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty_info = detect(Workspace(empty_dir))

    assert empty_info.languages == []
    assert empty_info.test_command is None
    assert empty_info.notes

    mk_dir = tmp_path / "with_make"
    mk_dir.mkdir()
    (mk_dir / "Makefile").write_text("test:\n\techo running\n", encoding="utf-8")
    mk_info = detect(Workspace(mk_dir))

    assert mk_info.test_command is None
    assert any("Makefile" in note for note in mk_info.notes)
