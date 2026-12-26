import json
import shutil
from pathlib import Path

import pytest

from evalgate_mcp import core
from evalgate_mcp.sandbox import SandboxError, resolve

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "results"


@pytest.fixture
def root(tmp_path):
    for f in EXAMPLES.glob("*.jsonl"):
        shutil.copy(f, tmp_path / f.name)
    return tmp_path


def test_list_result_files(root):
    out = core.list_result_files(root)
    files = {f["file"]: f["systems"] for f in out["files"]}
    assert set(files) == {"baseline.jsonl", "regressed.jsonl", "same.jsonl"}
    assert files["baseline.jsonl"] == {"baseline": {"questions": 60, "runs": 5}}


def test_summarize_has_ci_and_flip_rate(root):
    out = core.summarize(root, ["baseline.jsonl"])
    s = out["systems"][0]
    assert s["system"] == "baseline" and s["questions"] == 60 and s["runs"] == 5
    assert s["ci95"][0] <= s["accuracy"] <= s["ci95"][1]
    assert 0 < s["flip_rate"] < 1


def test_same_system_passes(root):
    out = core.compare_systems(root, ["baseline.jsonl", "same.jsonl"], "baseline", "same")
    assert out["verdict"] == "PASS"
    assert out["difference_ci95"][0] < 0 < out["difference_ci95"][1]
    assert out["regressions"] == []


def test_broken_questions_fail_the_gate(root):
    out = core.compare_systems(root, ["baseline.jsonl", "regressed.jsonl"], "baseline", "regressed")
    assert out["verdict"] == "FAIL"
    assert len(out["regressions"]) == 3
    assert "FAIL" in out["markdown"]


def test_unknown_system_is_a_clear_error(root):
    with pytest.raises(ValueError, match="not found; have: baseline, same"):
        core.compare_systems(root, ["baseline.jsonl", "same.jsonl"], "baseline", "nope")


def test_plan_eval_size_both_directions():
    small = core.plan_eval_size(0.125, questions=24)
    assert small["detectable_gap"] is None
    need = core.plan_eval_size(0.125, diff=0.0417)
    assert 500 < need["questions_needed"] < 600
    with pytest.raises(ValueError):
        core.plan_eval_size(0.1)


ESCAPES = ["/etc/passwd.jsonl", "../outside.jsonl", "a/../../x.jsonl", "notes.txt", "", "a\x00.jsonl"]


@pytest.mark.parametrize("name", ESCAPES)
def test_sandbox_rejects_escapes(root, name):
    with pytest.raises(SandboxError):
        resolve(root, name, must_exist=False)


def test_sandbox_rejects_symlink_out(root, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "secret.jsonl"
    outside.write_text("{}\n")
    (root / "link.jsonl").symlink_to(outside)
    with pytest.raises(SandboxError, match="outside"):
        resolve(root, "link.jsonl")
    assert "link.jsonl" not in {f["file"] for f in core.list_result_files(root)["files"]}


def test_log_results_appends_and_compares(root):
    rows = [{"question_id": f"q{i}", "correct": i % 2 == 0} for i in range(10)]
    for run in range(3):
        out = core.log_results(root, "runs/prompt_v2.jsonl", "v2", run, rows)
        assert out["written"] == 10
    lines = (root / "runs" / "prompt_v2.jsonl").read_text().splitlines()
    assert len(lines) == 30 and json.loads(lines[0])["system"] == "v2"
    s = core.summarize(root, ["runs/prompt_v2.jsonl"])["systems"][0]
    assert s["accuracy"] == 0.5 and s["flip_rate"] == 0


def test_log_results_refuses_duplicates_and_bad_rows(root):
    rows = [{"question_id": "q1", "correct": True}]
    core.log_results(root, "r.jsonl", "v1", 0, rows)
    with pytest.raises(ValueError, match="next run number"):
        core.log_results(root, "r.jsonl", "v1", 0, rows)
    with pytest.raises(ValueError, match="twice"):
        core.log_results(root, "r.jsonl", "v1", 1, rows + rows)
    with pytest.raises(ValueError):
        core.log_results(root, "r.jsonl", "v1", 2, [{"question_id": "q1", "correct": "maybe"}])
    with pytest.raises(SandboxError):
        core.log_results(root, "../escape.jsonl", "v1", 0, rows)
