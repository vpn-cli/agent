"""Offline tests for miniagent.agent using FakeLLM."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from miniagent.agent import Agent, _normalize_plan_path
from miniagent.config import Config
from miniagent.llm import LLMError
from miniagent.logger import RunLogger
from miniagent.preflight import run_preflight
from scripts.make_sample_repo import make_sample_repo
from tests.fakes import FakeLLM, make_text_response, make_tool_response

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
    assert result.status == "stalled"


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

    assert result.status == "finished"
    assert result.tool_calls_used == 7
    assert result.changed_files == {"mathutils/calc.py", "tests/test_divide_zero.py"}
    assert result.created_files == {"tests/test_divide_zero.py"}
    assert result.verification is not None
    assert result.verification.verdict == "no_new_failures"
    assert result.verification.still_failing == {"tests/test_stats.py::test_median_even"}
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

    assert result.status == "budget_exhausted"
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

    assert result.status == "stalled"
    assert result.tool_calls_used == 0
    # First reply triggered nudge message
    nudge_msgs = [m for m in fake_llm.received_messages[1] if m.get("role") == "user"]
    assert any("Continue by calling a tool" in m["content"] for m in nudge_msgs)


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

    assert result.status == "finished"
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

    assert result.status == "llm_error"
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
