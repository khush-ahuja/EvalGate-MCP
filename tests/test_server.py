"""End-to-end through a real MCP client session (in process)."""

import json
import shutil
from pathlib import Path

import anyio
import pytest
from mcp import Client

from evalgate_mcp.server import server

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "results"


@pytest.fixture
def root(tmp_path, monkeypatch):
    for f in EXAMPLES.glob("*.jsonl"):
        shutil.copy(f, tmp_path / f.name)
    monkeypatch.setenv("EVALGATE_ROOT", str(tmp_path))
    monkeypatch.delenv("EVALGATE_READ_ONLY", raising=False)
    return tmp_path


def _payload(result) -> dict:
    if getattr(result, "structured_content", None):
        return result.structured_content
    return json.loads(result.content[0].text)


def run(coro):
    return anyio.run(coro)


def test_lists_tools_resource_and_prompt(root):
    async def go():
        async with Client(server) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            resources = [str(r.uri) for r in (await c.list_resources()).resources]
            prompts = [p.name for p in (await c.list_prompts()).prompts]
            return tools, resources, prompts

    tools, resources, prompts = run(go)
    assert set(tools) == {"list_result_files", "summarize", "compare_systems", "plan_eval_size", "log_results"}
    assert tools["compare_systems"].annotations.read_only_hint is True
    assert tools["log_results"].annotations.read_only_hint is False
    assert resources == ["evalgate://guide"]
    assert prompts == ["review_change"]


def test_compare_over_mcp_fails_the_regressed_system(root):
    async def go():
        async with Client(server) as c:
            r = await c.call_tool(
                "compare_systems",
                {"files": ["baseline.jsonl", "regressed.jsonl"], "baseline": "baseline", "candidate": "regressed"},
            )
            return _payload(r)

    out = run(go)
    assert out["verdict"] == "FAIL" and len(out["regressions"]) == 3


def test_path_escape_comes_back_as_an_error_not_a_crash(root):
    async def go():
        async with Client(server) as c:
            r = await c.call_tool("summarize", {"files": ["../../etc/passwd.jsonl"]})
            return _payload(r)

    assert "not allowed" in run(go)["error"]


def test_read_only_mode_blocks_writes(root, monkeypatch):
    monkeypatch.setenv("EVALGATE_READ_ONLY", "1")

    async def go():
        async with Client(server) as c:
            r = await c.call_tool(
                "log_results",
                {"file": "x.jsonl", "system": "v1", "run": 0, "results": [{"question_id": "q1", "correct": True}]},
            )
            return _payload(r)

    assert "read-only" in run(go)["error"]
    assert not (root / "x.jsonl").exists()
