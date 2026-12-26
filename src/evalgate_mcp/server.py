"""EvalGate MCP server.

Gives an agent (Claude Code, Claude Desktop, Cursor, ...) tools to judge whether a change to
an LLM system actually helped, using repeated runs, confidence intervals and a per-question
regression gate instead of one accuracy number from one run.

Run:  EVALGATE_ROOT=path/to/results evalgate-mcp
"""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from . import core
from .sandbox import SandboxError, read_only, results_root

INSTRUCTIONS = """\
Use these tools before claiming that a prompt, model or retrieval change made an LLM system better or worse.

Workflow:
1. list_result_files to see what results exist.
2. If you ran an eval yourself, log_results once per run (run 0, 1, 2 ...). Run each question
   at least 5 times: below 4 runs the per-question gate cannot flag anything.
3. summarize for accuracy with confidence intervals and flip rate.
4. compare_systems for the verdict: PASS, FAIL or INCONCLUSIVE. INCONCLUSIVE means too few runs to tell,
   so never report it as a pass. Report its verdict, the difference with its CI and any
   regressions. Do not call a change an improvement when the CI includes 0.
5. plan_eval_size when the question set looks too small to settle the question.
"""

GUIDE = """\
# Reading EvalGate results

- verdict: PASS, FAIL, or INCONCLUSIVE when there are too few runs for the per-question gate to flag even a
  question that went from always right to always wrong. warning says what to do about it.
- accuracy, ci95: share of question-runs answered correctly, with a 95% bootstrap interval that
  resamples questions (runs of a question stay together).
- flip_rate: share of questions whose verdict changes between identical runs. Above ~10% means
  single-run comparisons are mostly noise.
- difference, difference_ci95: candidate minus baseline. If the interval includes 0, the data do
  not show a difference either way.
- regressions: questions that fail at least min_drop more runs than before AND whose drop passes a
  one-sided Fisher exact test (p < alpha). These fail the gate.
- fdr=true corrects for testing many questions at once (Benjamini-Hochberg). Use it with 10 runs; with 5
  it hides real regressions.
- noisy_drops: drops of the same size that are consistent with chance on flaky questions. Worth a
  look, not a failure.
- smallest_detectable_gap: the smallest accuracy gap this question set could detect with 80% power.
  A tie below this size says little.

Results format (JSONL, one record per system, run and question):
{"system": "docpilot", "run": 0, "question_id": "q17", "correct": true, "category": "unanswerable"}
"""

server = MCPServer(
    name="evalgate",
    title="EvalGate",
    instructions=INSTRUCTIONS,
    version="0.2.0",
    website_url="https://github.com/khush-ahuja/EvalGate-MCP",
)


class QuestionResult(BaseModel):
    """One graded answer."""

    question_id: str = Field(min_length=1, description="Stable id, the same in every run and system")
    correct: bool = Field(description="Whether the answer was graded correct")
    category: str | None = Field(default=None, description="Optional group, e.g. unanswerable")
    latency_s: float | None = Field(default=None, ge=0, description="Optional latency in seconds")
    cost_usd: float | None = Field(default=None, ge=0, description="Optional cost in US dollars")


READ = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)


def _safe(fn, *args, **kwargs) -> dict[str, Any]:
    """Report expected input problems as MCP tool errors (isError), with a message the agent can act on."""
    try:
        return fn(*args, **kwargs)
    except (SandboxError, ValueError) as e:
        raise ToolError(str(e)) from e


@server.tool(annotations=READ)
def list_result_files() -> dict[str, Any]:
    """List the results files (.jsonl) in the results folder, with the systems, questions and runs in each."""
    return _safe(lambda: core.list_result_files(results_root()))


@server.tool(annotations=READ)
def summarize(
    files: Annotated[list[str], Field(description="Results file names relative to the results folder")],
) -> dict[str, Any]:
    """Accuracy with a 95% confidence interval and flip rate for every system in the given results files."""
    return _safe(lambda: core.summarize(results_root(), files))


@server.tool(annotations=READ)
def compare_systems(
    files: Annotated[list[str], Field(description="Results file names relative to the results folder")],
    baseline: Annotated[str, Field(description="System name of the current version")],
    candidate: Annotated[str, Field(description="System name of the changed version")],
    min_drop: Annotated[int, Field(ge=1, le=100, description="Extra failed runs that count as a regression")] = 2,
    alpha: Annotated[float, Field(gt=0, lt=1, description="Significance level for per-question drops")] = 0.05,
    allow_overall_drop: Annotated[float, Field(ge=0, le=1, description="Tolerated drop in overall accuracy")] = 0.0,
    fdr: Annotated[bool, Field(description="Correct for testing many questions; use with 10 runs")] = False,
) -> dict[str, Any]:
    """Compare a candidate against a baseline: paired accuracy difference with CI, sign test, per-question
    regressions beyond run-to-run noise, and a PASS, FAIL or INCONCLUSIVE verdict with a markdown report."""
    return _safe(
        lambda: core.compare_systems(
            results_root(), files, baseline, candidate, min_drop, alpha, allow_overall_drop, fdr
        )
    )


@server.tool(annotations=READ)
def plan_eval_size(
    discordant: Annotated[float, Field(gt=0, lt=1, description="Share of questions where the two systems disagree")],
    questions: Annotated[int | None, Field(ge=2, description="Question count, to get the detectable gap")] = None,
    diff: Annotated[
        float | None, Field(gt=0, lt=1, description="Accuracy gap to detect, to get questions needed")
    ] = None,
) -> dict[str, Any]:
    """How big a gap a question set can detect, or how many questions are needed to detect a given gap."""
    return _safe(core.plan_eval_size, discordant, questions, diff)


@server.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
)
def log_results(
    file: Annotated[str, Field(description="Results file name (.jsonl) relative to the results folder")],
    system: Annotated[str, Field(description="Name of the system or variant being evaluated")],
    run: Annotated[int, Field(ge=0, description="Run number, 0 for the first run")],
    results: Annotated[list[QuestionResult], Field(min_length=1, description="One entry per question")],
) -> dict[str, Any]:
    """Append one run of one system to a results file (append-only; existing records are never changed).
    Disabled when the server runs read-only."""
    if read_only():
        raise ToolError("this server is read-only (EVALGATE_READ_ONLY is set)")
    return _safe(
        lambda: core.log_results(results_root(), file, system, run, [r.model_dump(exclude_none=True) for r in results])
    )


@server.resource("evalgate://guide", name="guide", title="How to read EvalGate results", mime_type="text/markdown")
def guide() -> str:
    return GUIDE


@server.prompt(name="review_change", title="Review an eval before shipping a change")
def review_change(baseline: str, candidate: str) -> str:
    return (
        f"Decide whether '{candidate}' can replace '{baseline}'. Use list_result_files, then compare_systems "
        "on the files that contain both systems. Report the verdict, the accuracy difference with its 95% CI, "
        "every regression by question id, and the smallest detectable gap. If the CI includes 0, say the data "
        "do not show a difference. If there is only one run per system, say that the result cannot separate a "
        "real change from noise and suggest running each question at least 5 times. "
        "Never report INCONCLUSIVE as a pass."
    )


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
