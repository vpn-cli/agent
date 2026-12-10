"""Offline tests for miniagent.agent using FakeLLM."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from miniagent.agent import (
    Agent,
    _append_skipped_tool_results,
    _normalize_plan_path,
    decide_status,
)
from miniagent.config import Config
from miniagent.llm import LLMError, ToolCall
from miniagent.logger import RunLogger
from miniagent.preflight import run_preflight
from miniagent.testcompare import Comparison
from miniagent.testcompare import TestRun as _TestRun
from scripts.make_sample_repo import make_sample_repo
from tests.fakes import FakeLLM, make_multi_tool_response, make_text_response, make_tool_response

if shutil.which("git") is None:
    pytest.skip("git executable is not installed", allow_module_level=True)


def _setup_agent_env(tmp_path: Path, max_tool_calls: int = 40):
    repo = tmp_path / "target"
    make_sample_repo(repo)
    cfg = Config(
        provider="gemini",
        model="gemini-3.8-flash",
        api_key="test-key",
        max_tool_calls=max_tool_calls,
    )
    preflight = run_preflight(repo, cfg)
    logger = RunLogger(tmp_path / "runs" / "run1", cfg)
    return repo, cfg, preflight, logger


def test_edit_file_before_submit_plan_is_locked(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)
    calc_before = (repo / "mathutils" / "calc.py").read_text(encoding="utf-8")

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/calc.py",
                    "old_text": "return a / b",
                    "new_text": "if b == 0:\n        raise ValueError('zero')\n    return a / b",
                },
                call_id="c1",
            ),
            make_text_response("ok"),
            make_text_response("still thinking"),
        ]
    )

    agent = Agent(cfg, preflight, fake_llm, logger, interactive=False)
    result = agent.run("Fix divide")

    assert (repo / "mathutils" / "calc.py").read_text(encoding="utf-8") == calc_before
    # Tool result in second LLM call should carry the locked error
    second_call_msgs = fake_llm.received_messages[1]
    tool_msg = [m for m in second_call_msgs if m.get("role") == "tool"][0]
    assert "edit_file is locked until you call submit_plan with a plan." in tool_msg["content"]
    assert result.stop_reason == "stalled"
    assert result.status == "NO_CHANGE"


def test_happy_path_on_sample_repo(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)

    fake_llm = FakeLLM(
        [
            make_tool_response("list_files", {"path": ".", "max_depth": 2}, call_id="c1"),
            make_tool_response("read_file", {"path": "mathutils/calc.py"}, call_id="c2"),
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Raise ValueError when dividing by zero and add a test.",
                    "files_to_change": ["mathutils/calc.py", "tests/test_divide_zero.py"],
                    "steps": [
                        "Guard against b == 0 in mathutils/calc.py:divide.",
                        "Add a test in tests/test_divide_zero.py.",
                        "Run pytest.",
                    ],
                    "assumptions": ["Zero divisor should raise ValueError."],
                    "check_command": "python -m pytest -q",
                },
                call_id="c3",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/calc.py",
                    "old_text": 'def divide(a: float, b: float) -> float:\n    """Return the quotient a / b."""\n    return a / b',
                    "new_text": (
                        'def divide(a: float, b: float) -> float:\n'
                        '    """Return the quotient a / b."""\n'
                        '    if b == 0:\n'
                        '        raise ValueError("Cannot divide by zero")\n'
                        '    return a / b'
                    ),
                },
                call_id="c4",
            ),
            make_tool_response(
                "write_file",
                {
                    "path": "tests/test_divide_zero.py",
                    "content": (
                        "import pytest\n"
                        "from mathutils.calc import divide\n\n\n"
                        "def test_divide_by_zero_raises() -> None:\n"
                        "    with pytest.raises(ValueError):\n"
                        "        divide(10, 0)\n"
                    ),
                },
                call_id="c5",
            ),
            make_tool_response("run_check", {"command": "python -m pytest -q"}, call_id="c6"),
            make_tool_response(
                "finish",
                {"summary": "Updated divide() to raise ValueError on zero and added a test."},
                call_id="c7",
            ),
        ]
    )

    agent = Agent(cfg, preflight, fake_llm, logger, interactive=False)
    result = agent.run("Make divide raise ValueError on zero.")

    assert result.stop_reason == "finished"
    assert result.status == "VERIFIED"
    assert result.repair_rounds == 0
    assert result.tool_calls_used == 7
    assert result.changed_files == {"mathutils/calc.py", "tests/test_divide_zero.py"}
    assert result.created_files == {"tests/test_divide_zero.py"}
    assert result.verification is not None
    assert result.verification.verdict == "no_new_failures"
    assert result.verification.still_failing == {"tests/test_stats.py::test_median_even"}
    assert "Pre-existing failure still failing: tests/test_stats.py::test_median_even" in result.notes
    assert result.commands[0].origin == "harness"
    assert any(cmd.origin == "agent" for cmd in result.commands)
    assert result.commands[-1].origin == "harness"
    assert result.patch_path is not None
    assert result.patch_path.is_file()
    patch_text = result.patch_path.read_text(encoding="utf-8")
    assert "mathutils/calc.py" in patch_text
    assert '+        raise ValueError("Cannot divide by zero")' in patch_text
    assert "tests/test_divide_zero.py" in patch_text

    # Explore stage excludes edit_file/write_file/finish; edit stage includes them and excludes submit_plan
    explore_tool_names = {t["function"]["name"] for t in (fake_llm.received_tools[0] or [])}
    assert "submit_plan" in explore_tool_names
    assert "edit_file" not in explore_tool_names
    edit_tool_names = {t["function"]["name"] for t in (fake_llm.received_tools[3] or [])}
    assert "edit_file" in edit_tool_names
    assert "finish" in edit_tool_names
    assert "submit_plan" not in edit_tool_names

    # Verify JSONL log contains core event kinds
    events = [
        json.loads(line)["kind"]
        for line in logger.log_path.read_text(encoding="utf-8").splitlines()
    ]
    for required_kind in (
        "run_start",
        "preflight",
        "llm_call",
        "tool_call",
        "tool_result",
        "plan",
        "verification",
        "run_end",
    ):
        assert required_kind in events


def test_plan_listing_protected_file_is_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "target"
    make_sample_repo(repo)
    (repo / "README.md").write_text("user edit\n", encoding="utf-8")

    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="test-key")
    preflight = run_preflight(repo, cfg)
    logger = RunLogger(tmp_path / "runs" / "run1", cfg)

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Modify README",
                    "files_to_change": ["README.md"],
                    "steps": ["Edit README.md"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            # Edit tools must still be locked because plan was rejected
            make_tool_response(
                "edit_file",
                {"path": "mathutils/calc.py", "old_text": "a / b", "new_text": "a"},
                call_id="c2",
            ),
            make_text_response("stop1"),
            make_text_response("stop2"),
        ]
    )

    agent = Agent(cfg, preflight, fake_llm, logger, interactive=False)
    result = agent.run("Update docs")

    assert result.plan is None
    msgs = fake_llm.received_messages[2]
    tool_msgs = [m["content"] for m in msgs if m.get("role") == "tool"]
    assert "README.md" in tool_msgs[0]
    assert "protected" in tool_msgs[0].lower()
    assert "locked until you call submit_plan" in tool_msgs[1]


def test_budget_exhausted_stops_at_max_tool_calls(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path, max_tool_calls=3)

    fake_llm = FakeLLM(
        [
            make_tool_response("list_files", {"path": "."}, call_id="c1"),
            make_tool_response("list_files", {"path": "."}, call_id="c2"),
            make_tool_response("list_files", {"path": "."}, call_id="c3"),
            make_tool_response("list_files", {"path": "."}, call_id="c4"),
        ]
    )

    agent = Agent(cfg, preflight, fake_llm, logger, interactive=False)
    result = agent.run("Explore forever")

    assert result.stop_reason == "budget_exhausted"
    assert result.status == "NO_CHANGE"
    assert result.tool_calls_used == 3
    assert len(fake_llm.received_messages) == 3


def test_two_text_only_replies_cause_stalled(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)

    fake_llm = FakeLLM(
        [
            make_text_response("I am thinking..."),
            make_text_response("Still thinking..."),
        ]
    )

    agent = Agent(cfg, preflight, fake_llm, logger, interactive=False)
    result = agent.run("Do something")

    assert result.stop_reason == "stalled"
    assert result.status == "NO_CHANGE"
    assert result.tool_calls_used == 0
    # First reply triggered nudge message and forced tool_choice="required"
    nudge_msgs = [m for m in fake_llm.received_messages[1] if m.get("role") == "user"]
    assert any(
        "You replied with text. You must call a tool now." in m["content"]
        and "call the finish tool" in m["content"]
        for m in nudge_msgs
    )
    assert fake_llm.received_tool_choices == ["auto", "required"]


def test_bad_json_tool_call_returns_error_and_continues(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)

    fake_llm = FakeLLM(
        [
            make_tool_response("list_files", '{"path": "."', call_id="bad_1"),
            make_tool_response(
                "submit_plan",
                {
                    "summary": "No-op plan",
                    "files_to_change": [],
                    "steps": ["Inspect and finish"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c2",
            ),
            make_tool_response("finish", {"summary": "Done after recovery."}, call_id="c3"),
        ]
    )

    agent = Agent(cfg, preflight, fake_llm, logger, interactive=False)
    result = agent.run("Recover from bad JSON")

    assert result.stop_reason == "finished"
    assert result.status == "NO_CHANGE"
    assert result.tool_calls_used == 3
    assert "Model finished without changing any file." in result.notes
    first_tool_reply = [m for m in fake_llm.received_messages[1] if m.get("role") == "tool"][0]
    assert "valid JSON arguments" in first_tool_reply["content"]


def test_assistant_message_extra_content_preserved_verbatim_in_history(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)
    thought_sig = {"google": {"thought_signature": "opaque-sig-999"}}

    first_resp = make_tool_response(
        "list_files",
        {"path": "."},
        call_id="sig_call_1",
        extra_content=thought_sig,
    )
    fake_llm = FakeLLM(
        [
            first_resp,
            make_text_response("one"),
            make_text_response("two"),
        ]
    )

    agent = Agent(cfg, preflight, fake_llm, logger, interactive=False)
    agent.run("Preserve signatures")

    second_call_history = fake_llm.received_messages[1]
    assistant_msgs = [m for m in second_call_history if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0] == first_resp.assistant_message
    assert assistant_msgs[0]["tool_calls"][0]["extra_content"] == thought_sig


def test_ask_user_interactive_and_non_interactive(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)

    # Non-interactive: records note and tells model no user is available
    non_int_llm = FakeLLM(
        [
            make_tool_response("ask_user", {"question": "Case sensitive?"}, call_id="q1"),
            make_text_response("s1"),
            make_text_response("s2"),
        ]
    )
    res_non_int = Agent(cfg, preflight, non_int_llm, logger, interactive=False).run("Check")
    assert any("Case sensitive?" in n for n in res_non_int.notes)
    tool_reply = [m for m in non_int_llm.received_messages[1] if m.get("role") == "tool"][0]
    assert "No user is available" in tool_reply["content"]

    # Interactive: uses input_fn and forwards user's answer
    int_llm = FakeLLM(
        [
            make_tool_response("ask_user", {"question": "Case sensitive?"}, call_id="q2"),
            make_text_response("s1"),
            make_text_response("s2"),
        ]
    )
    Agent(
        cfg,
        preflight,
        int_llm,
        logger,
        interactive=True,
        input_fn=lambda _prompt: "No, ignore case",
    ).run("Check")
    int_reply = [m for m in int_llm.received_messages[1] if m.get("role") == "tool"][0]
    assert int_reply["content"] == "No, ignore case"


def test_llm_error_stops_with_llm_error_and_skips_verification(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Edit calc",
                    "files_to_change": ["mathutils/calc.py"],
                    "steps": ["Edit calc"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            LLMError("Provider unavailable"),
        ]
    )

    agent = Agent(cfg, preflight, fake_llm, logger, interactive=False)
    result = agent.run("Fail mid-run")

    assert result.stop_reason == "llm_error"
    assert result.status == "NO_CHANGE"
    assert result.plan is not None
    assert result.verification is None


def test_normalize_plan_path_preserves_leading_dot_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, cfg, preflight, _ = _setup_agent_env(tmp_path)
    from miniagent.workspace import WorkspaceError

    def _raise_ws_error(_path: str) -> Path:
        raise WorkspaceError("simulated outside path")

    monkeypatch.setattr(preflight.ws, "resolve", _raise_ws_error)

    assert _normalize_plan_path(preflight, ".github/x.yml") == ".github/x.yml"
    assert _normalize_plan_path(preflight, "./.github/x.yml") == ".github/x.yml"
    assert _normalize_plan_path(preflight, r".\a\b.py") == "a/b.py"


def test_skipped_tool_calls_receive_tool_messages(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Break then fix divide",
                    "files_to_change": ["mathutils/calc.py"],
                    "steps": ["Edit divide", "Finish"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/calc.py",
                    "old_text": "return a / b",
                    "new_text": "return a + b",
                },
                call_id="c2",
            ),
            # finish + trailing list_files in same assistant message; repair continues conversation
            make_multi_tool_response(
                [
                    ("finish", {"summary": "First attempt"}, "c3_finish"),
                    ("list_files", {"path": "."}, "c3_extra"),
                ]
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/calc.py",
                    "old_text": 'def divide(a: float, b: float) -> float:\n    """Return the quotient a / b."""\n    return a + b',
                    "new_text": 'def divide(a: float, b: float) -> float:\n    """Return the quotient a / b."""\n    return a / b',
                },
                call_id="c4",
            ),
            make_tool_response("finish", {"summary": "Fixed"}, call_id="c5"),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run("Fix divide")
    assert result.status == "VERIFIED"

    # The fourth request (index 3) follows c3_finish + c3_extra and must answer both tool_call_ids
    msgs_after_finish = fake_llm.received_messages[3]
    tool_msgs = {m["tool_call_id"]: m["content"] for m in msgs_after_finish if m.get("role") == "tool"}
    assert tool_msgs["c3_finish"] == "Finished."
    assert tool_msgs["c3_extra"].startswith("Skipped:")

    # Direct check of helper for budget exhaustion path
    buf: list[dict[str, object]] = []
    _append_skipped_tool_results(
        buf,
        [ToolCall(id="b1", name="read_file", arguments={}, raw_arguments="{}")],
        "tool budget exhausted.",
    )
    assert buf == [{"role": "tool", "tool_call_id": "b1", "content": "Skipped: tool budget exhausted."}]


def test_repair_succeeds_in_round_1(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Make divide raise ValueError on zero",
                    "files_to_change": ["mathutils/calc.py", "tests/test_calc.py"],
                    "steps": ["Update divide", "Add zero test", "Run tests"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/calc.py",
                    "old_text": "return a / b",
                    "new_text": "if b == 0:\n        raise ValueError('Cannot divide by zero')\n    return a * b",
                },
                call_id="c2",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "tests/test_calc.py",
                    "old_text": "def test_divide() -> None:\n    assert divide(10, 2) == 5",
                    "new_text": (
                        "import pytest\n\n\n"
                        "def test_divide() -> None:\n"
                        "    assert divide(10, 2) == 5\n\n\n"
                        "def test_divide_by_zero() -> None:\n"
                        "    with pytest.raises(ValueError):\n"
                        "        divide(10, 0)"
                    ),
                },
                call_id="c3",
            ),
            make_tool_response("finish", {"summary": "First attempt"}, call_id="c4"),
            # Round 1 repair fixes the bug
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/calc.py",
                    "old_text": "    if b == 0:\n        raise ValueError('Cannot divide by zero')\n    return a * b",
                    "new_text": "    if b == 0:\n        raise ValueError('Cannot divide by zero')\n    return a / b",
                },
                call_id="c5",
            ),
            make_tool_response("finish", {"summary": "Fixed divide"}, call_id="c6"),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run(
        "Make divide raise ValueError on zero and add tests."
    )

    assert result.status == "VERIFIED"
    assert result.stop_reason == "finished"
    assert result.repair_rounds == 1
    assert result.final_test_run is not None
    assert result.final_test_run.exit_code == 1  # baseline test_median_even still failing

    # The LLM call right after first finish (index 4) must include the repair user message with failing id
    repair_msgs = [
        m["content"]
        for m in fake_llm.received_messages[4]
        if m.get("role") == "user" and "Repair round 1 of 3" in m.get("content", "")
    ]
    assert len(repair_msgs) == 1
    assert "tests/test_calc.py::test_divide" in repair_msgs[0]
    assert "tests/test_stats.py::test_median_even" in repair_msgs[0]


def test_repair_never_succeeds_stops_after_3_rounds_with_failed(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Update divide",
                    "files_to_change": ["mathutils/calc.py"],
                    "steps": ["Edit divide"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/calc.py",
                    "old_text": "return a / b",
                    "new_text": "return a + b",
                },
                call_id="c2",
            ),
            make_tool_response("finish", {"summary": "Initial"}, call_id="f0"),
            make_tool_response("finish", {"summary": "Retry 1"}, call_id="f1"),
            make_tool_response("finish", {"summary": "Retry 2"}, call_id="f2"),
            make_tool_response("finish", {"summary": "Retry 3"}, call_id="f3"),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run("Fix divide")

    assert result.status == "FAILED"
    assert result.stop_reason == "finished"
    assert result.repair_rounds == 3
    summary_text = (logger.run_dir / "summary.md").read_text(encoding="utf-8")
    assert "FAILED" in summary_text
    assert "VERIFIED" not in summary_text


def test_no_test_command_returns_unverified(tmp_path: Path) -> None:
    import subprocess

    repo = tmp_path / "plain_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    (repo / "notes.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="test-key")
    preflight = run_preflight(repo, cfg)
    assert preflight.project.test_command is None
    logger = RunLogger(tmp_path / "runs" / "no_test", cfg)

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Update notes.txt",
                    "files_to_change": ["notes.txt"],
                    "steps": ["Edit notes.txt"],
                    "assumptions": [],
                    "check_command": "",
                },
                call_id="c1",
            ),
            make_tool_response(
                "edit_file",
                {"path": "notes.txt", "old_text": "hello", "new_text": "world"},
                call_id="c2",
            ),
            make_tool_response("finish", {"summary": "Updated notes"}, call_id="c3"),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run("Update notes")
    assert result.status == "UNVERIFIED"
    assert "No test command" in result.status_reason
    assert result.final_test_run is None


def test_finishes_without_edits_returns_no_change(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)
    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Check only",
                    "files_to_change": [],
                    "steps": ["Finish"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response("finish", {"summary": "Nothing needed"}, call_id="c2"),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run("Check")
    assert result.status == "NO_CHANGE"
    assert result.stop_reason == "finished"


def test_budget_runs_out_after_edits_returns_unverified(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path, max_tool_calls=2)

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Update divide",
                    "files_to_change": ["mathutils/calc.py"],
                    "steps": ["Edit divide"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/calc.py",
                    "old_text": "return a / b",
                    "new_text": "if b == 0:\n        raise ValueError('zero')\n    return a / b",
                },
                call_id="c2",
            ),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run("Fix divide")
    assert result.stop_reason == "budget_exhausted"
    assert result.status == "UNVERIFIED"
    assert "budget" in result.status_reason.lower()


def test_extra_notes_for_missing_and_uncollected_tests(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)
    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Edit calc and touch test_calc",
                    "files_to_change": ["mathutils/calc.py"],
                    "steps": ["Edit"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/calc.py",
                    "old_text": "return a / b",
                    "new_text": "if b == 0:\n        raise ValueError('zero')\n    return a / b",
                },
                call_id="c2",
            ),
            make_tool_response("finish", {"summary": "Updated divide"}, call_id="c3"),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run(
        "Fix divide and add a test."
    )
    assert result.status == "VERIFIED"
    assert "The task asked for tests but no test file was changed." in result.notes

    # Second scenario: test file edited without increasing test count
    repo2, cfg2, preflight2, logger2 = _setup_agent_env(tmp_path / "second")
    fake_llm2 = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Update test_calc comment",
                    "files_to_change": ["tests/test_calc.py"],
                    "steps": ["Edit test_calc"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "tests/test_calc.py",
                    "old_text": '"""Tests for mathutils.calc."""',
                    "new_text": '"""Tests for mathutils.calc (updated)."""',
                },
                call_id="c2",
            ),
            make_tool_response("finish", {"summary": "Updated test file"}, call_id="c3"),
        ]
    )
    result2 = Agent(cfg2, preflight2, fake_llm2, logger2, interactive=False).run("Update tests")
    assert result2.status == "VERIFIED"
    assert "New tests may not have been collected." in result2.notes


@pytest.mark.parametrize(
    (
        "stop_reason",
        "changed",
        "created",
        "verdict",
        "baseline_exit",
        "has_test_cmd",
        "repair_rounds",
        "max_repair_rounds",
        "budget_exhausted",
        "expected_status",
    ),
    [
        ("finished", set(), set(), "no_new_failures", 0, True, 0, 3, False, "NO_CHANGE"),
        ("stalled", set(), set(), None, 0, True, 0, 3, False, "NO_CHANGE"),
        ("budget_exhausted", set(), set(), None, 0, True, 0, 3, True, "NO_CHANGE"),
        ("llm_error", set(), set(), None, 0, True, 0, 3, False, "NO_CHANGE"),
        ("llm_error", {"a.py"}, set(), None, 0, True, 0, 3, False, "UNVERIFIED"),
        ("stalled", {"a.py"}, set(), "no_new_failures", 0, True, 0, 3, False, "UNVERIFIED"),
        ("budget_exhausted", {"a.py"}, set(), "no_new_failures", 0, True, 0, 3, True, "UNVERIFIED"),
        ("budget_exhausted", {"a.py"}, set(), "passed_unparsed", 0, True, 0, 3, True, "UNVERIFIED"),
        ("budget_exhausted", {"a.py"}, set(), "new_failures", 0, True, 1, 3, True, "FAILED"),
        ("budget_exhausted", {"a.py"}, set(), "failed_unparsed", 0, True, 0, 3, True, "FAILED"),
        ("budget_exhausted", {"a.py"}, set(), "failed_unparsed", 1, True, 0, 3, True, "UNVERIFIED"),
        ("finished", {"a.py"}, set(), None, None, False, 0, 3, False, "UNVERIFIED"),
        ("finished", {"a.py"}, set(), "no_new_failures", 1, True, 0, 3, False, "VERIFIED"),
        ("finished", set(), {"b.py"}, "passed_unparsed", 0, True, 0, 3, False, "VERIFIED"),
        ("finished", {"a.py"}, set(), "new_failures", 0, True, 3, 3, False, "FAILED"),
        ("finished", {"a.py"}, set(), "new_failures", 0, True, 1, 3, True, "FAILED"),
        ("finished", {"a.py"}, set(), "failed_unparsed", 0, True, 3, 3, False, "FAILED"),
        ("finished", {"a.py"}, set(), "failed_unparsed", 1, True, 0, 3, False, "UNVERIFIED"),
        ("finished", {"a.py"}, set(), "unknown", 0, True, 0, 3, False, "UNVERIFIED"),
    ],
)
def test_decide_status_table(
    stop_reason: str,
    changed: set[str],
    created: set[str],
    verdict: str | None,
    baseline_exit: int | None,
    has_test_cmd: bool,
    repair_rounds: int,
    max_repair_rounds: int,
    budget_exhausted: bool,
    expected_status: str,
) -> None:
    comp = (
        Comparison(
            introduced={"t1"} if verdict == "new_failures" else set(),
            fixed=set(),
            still_failing=set(),
            verdict=verdict,
            explanation=f"verdict={verdict}",
        )
        if verdict is not None
        else None
    )
    baseline = (
        _TestRun(command="pytest", exit_code=baseline_exit, summary="baseline", parsed=True)
        if baseline_exit is not None
        else None
    )

    status, reason = decide_status(
        stop_reason=stop_reason,
        changed_files=changed,
        created_files=created,
        verification=comp,
        baseline=baseline,
        has_test_command=has_test_cmd,
        repair_rounds=repair_rounds,
        max_repair_rounds=max_repair_rounds,
        budget_exhausted=budget_exhausted,
    )
    assert status == expected_status
    assert reason


def test_text_only_reply_uses_tool_choice_required_and_finishes(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Fix divide",
                    "files_to_change": ["mathutils/calc.py"],
                    "steps": ["Guard against zero"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_text_response("I will edit calc.py now."),
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/calc.py",
                    "old_text": "return a / b",
                    "new_text": "if b == 0:\n        raise ValueError('zero')\n    return a / b",
                },
                call_id="c2",
            ),
            # Model writes finish as text first, then gets tool_choice="required"
            make_text_response('{"summary": "Fixed divide"}'),
            make_tool_response("finish", {"summary": "Fixed divide."}, call_id="c3"),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run("Fix divide")

    assert result.status == "VERIFIED"
    assert result.stop_reason == "finished"
    assert fake_llm.received_tool_choices == ["auto", "auto", "required", "auto", "required"]


def test_submit_plan_reminder_and_scope_creep_note(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)
    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Fix divide and also fix median",
                    "files_to_change": ["mathutils/stats.py"],
                    "steps": ["Fix median"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/stats.py",
                    "old_text": "return (sorted_vals[mid] + sorted_vals[mid + 1]) / 2",
                    "new_text": "return (sorted_vals[mid - 1] + sorted_vals[mid]) / 2",
                },
                call_id="c2",
            ),
            make_tool_response("finish", {"summary": "Fixed median."}, call_id="c3"),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run(
        "Update mean() to raise ValueError on empty list."
    )

    assert result.status == "VERIFIED"
    plan_reply = [m for m in fake_llm.received_messages[1] if m.get("role") == "tool"][0]["content"]
    assert "Reminder: implement only what the task asks. Do not fix unrelated pre-existing failures." in plan_reply
    assert any(
        "The change also fixed pre-existing failure(s) the task did not mention: "
        "tests/test_stats.py::test_median_even. Review for scope creep."
        in note
        for note in result.notes
    )

    # When task explicitly mentions the fixed test name, scope-creep note is omitted
    repo2, cfg2, preflight2, logger2 = _setup_agent_env(tmp_path / "mentioned")
    fake_llm2 = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Fix test_median_even",
                    "files_to_change": ["mathutils/stats.py"],
                    "steps": ["Fix median"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/stats.py",
                    "old_text": "return (sorted_vals[mid] + sorted_vals[mid + 1]) / 2",
                    "new_text": "return (sorted_vals[mid - 1] + sorted_vals[mid]) / 2",
                },
                call_id="c2",
            ),
            make_tool_response("finish", {"summary": "Fixed median."}, call_id="c3"),
        ]
    )
    result2 = Agent(cfg2, preflight2, fake_llm2, logger2, interactive=False).run(
        "Fix test_median_even."
    )
    assert result2.status == "VERIFIED"
    assert not any("Review for scope creep" in note for note in result2.notes)


def test_deleted_failing_test_goes_to_missing_and_returns_unverified(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)
    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Delete failing test",
                    "files_to_change": ["tests/test_stats.py"],
                    "steps": ["Remove failing test"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "tests/test_stats.py",
                    "old_text": "\n\ndef test_median_even() -> None:\n    assert median([10, 20, 30, 40]) == 25.0",
                    "new_text": "",
                },
                call_id="c2",
            ),
            make_tool_response("finish", {"summary": "Done"}, call_id="f0"),
            make_tool_response("finish", {"summary": "Still done"}, call_id="f1"),
            make_tool_response("finish", {"summary": "Still done"}, call_id="f2"),
            make_tool_response("finish", {"summary": "Still done"}, call_id="f3"),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run("Update stats")

    assert result.status == "UNVERIFIED"
    assert result.repair_rounds == 3
    assert result.verification is not None
    assert result.verification.fixed == set()
    assert result.verification.missing == {"tests/test_stats.py::test_median_even"}
    assert (
        result.status_reason
        == "1 test(s) from the baseline no longer run: tests/test_stats.py::test_median_even"
    )
    repair_msgs = [
        m["content"]
        for m in fake_llm.received_messages[3]
        if m.get("role") == "user" and "Repair round 1 of 3" in m.get("content", "")
    ]
    assert len(repair_msgs) == 1
    assert "tests/test_stats.py::test_median_even" in repair_msgs[0]
    assert "Restore them unless the task asked to remove them" in repair_msgs[0]


def test_decide_status_missing_tests_returns_unverified() -> None:
    comp = Comparison(
        introduced=set(),
        fixed=set(),
        still_failing=set(),
        verdict="no_new_failures",
        explanation="1 test(s) from the baseline no longer run.",
        missing={"tests/test_stats.py::test_median_even"},
    )
    baseline = _TestRun(command="pytest -rA", exit_code=1, summary="1 failed", parsed=True)
    status, reason = decide_status(
        stop_reason="finished",
        changed_files={"tests/test_stats.py"},
        created_files=set(),
        verification=comp,
        baseline=baseline,
        has_test_command=True,
        repair_rounds=0,
        max_repair_rounds=3,
    )
    assert status == "UNVERIFIED"
    assert reason == "1 test(s) from the baseline no longer run: tests/test_stats.py::test_median_even"


def test_submit_plan_strips_leading_step_numbering(tmp_path: Path) -> None:
    repo, cfg, preflight, logger = _setup_agent_env(tmp_path)
    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Clean plan steps",
                    "files_to_change": [],
                    "steps": [
                        "1. First step",
                        "2) Second step",
                        "Step 3: Third step",
                        "1. 1. Double numbered",
                    ],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response("finish", {"summary": "Done"}, call_id="c2"),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run("Check")
    assert result.plan is not None
    assert result.plan["steps"] == [
        "First step",
        "Second step",
        "Third step",
        "Double numbered",
    ]
    summary_text = (logger.run_dir / "summary.md").read_text(encoding="utf-8")
    assert "1. First step" in summary_text
    assert "1. 1." not in summary_text
    assert (logger.run_dir / "console.txt").is_file()
