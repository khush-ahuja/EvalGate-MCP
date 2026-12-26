"""The work behind each tool, as plain functions that return JSON-ready dicts.

Kept separate from the MCP layer so it can be tested directly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from evalgate import stats
from evalgate.gate import GateConfig, GateResult, QuestionChange, compare
from evalgate.report import markdown
from evalgate.results import Record, group, load_jsonl

from .sandbox import MAX_RECORDS_PER_LOG, SandboxError, list_results, resolve, resolve_many


def _num(x: float | None, digits: int = 4) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, digits)


def _load_systems(root: Path, files: list[str]):
    records = [r for p in resolve_many(root, files) for r in load_jsonl(p)]
    if not records:
        raise SandboxError("the files contain no results")
    return group(records)


def list_result_files(root: Path) -> dict:
    """Every results file under the root, with the systems, questions and runs in it."""
    files = []
    for p in list_results(root):
        rel = p.relative_to(root).as_posix()
        try:
            systems = group(load_jsonl(p))
            files.append(
                {
                    "file": rel,
                    "systems": {
                        n: {"questions": len(s.questions), "runs": len(s.runs)} for n, s in sorted(systems.items())
                    },
                }
            )
        except (ValueError, OSError) as e:
            files.append({"file": rel, "error": str(e)})
    return {"root": str(root), "files": files}


def summarize(root: Path, files: list[str], seed: int = 0) -> dict:
    """Accuracy with a 95% bootstrap CI over questions, and flip rate, per system."""
    systems = _load_systems(root, files)
    out = []
    for name, s in sorted(systems.items()):
        lo, hi = stats.bootstrap_ci(s, seed=seed)
        out.append(
            {
                "system": name,
                "questions": len(s.questions),
                "runs": len(s.runs),
                "accuracy": _num(stats.accuracy(s)),
                "ci95": [_num(lo), _num(hi)],
                "flip_rate": _num(stats.flip_rate(s)),
            }
        )
    note = (
        "flip_rate is the share of questions whose verdict changes between identical runs; "
        "with one run it is 0 by definition, so run each question several times."
    )
    return {"systems": out, "note": note}


def _change(c: QuestionChange) -> dict:
    return {
        "question_id": c.question_id,
        "category": c.category,
        "baseline": f"{c.baseline_pass}/{c.baseline_runs}",
        "candidate": f"{c.candidate_pass}/{c.candidate_runs}",
        "p_value": _num(c.p_value),
    }


def _run_warning(r: GateResult) -> str | None:
    if not r.blind:
        return None
    return (
        f"Not a pass: {r.baseline_runs} baseline and {r.candidate_runs} candidate run(s) are too few for the "
        "per-question gate to flag even a question that went from always right to always wrong. Run each question "
        "at least 5 times (10 with fdr=true), log the extra runs, then compare again."
    )


def _gate_dict(r: GateResult) -> dict:
    return {
        "verdict": r.verdict,
        "reasons": r.reasons,
        "warning": _run_warning(r),
        "questions": r.n_questions,
        "runs": {"baseline": r.baseline_runs, "candidate": r.candidate_runs},
        "accuracy": {
            "baseline": _num(r.baseline_acc),
            "baseline_ci95": [_num(r.baseline_ci[0]), _num(r.baseline_ci[1])],
            "candidate": _num(r.candidate_acc),
            "candidate_ci95": [_num(r.candidate_ci[0]), _num(r.candidate_ci[1])],
        },
        "difference": _num(r.diff),
        "difference_ci95": [_num(r.diff_ci[0]), _num(r.diff_ci[1])],
        "sign_test": {
            "baseline_better": r.sign.a_better,
            "candidate_better": r.sign.b_better,
            "p_value": _num(r.sign.p_value),
        },
        "flip_rate": {"baseline": _num(r.baseline_flip_rate), "candidate": _num(r.candidate_flip_rate)},
        "regressions": [_change(c) for c in r.regressions],
        "noisy_drops": [_change(c) for c in r.noisy_drops],
        "improvements": [_change(c) for c in r.improvements],
        "smallest_detectable_gap": _num(r.detectable),
        "markdown": markdown(r),
    }


def compare_systems(
    root: Path,
    files: list[str],
    baseline: str,
    candidate: str,
    min_drop: int = 2,
    alpha: float = 0.05,
    allow_overall_drop: float = 0.0,
    fdr: bool = False,
    seed: int = 0,
) -> dict:
    """Paired comparison plus the regression gate verdict."""
    if not 1 <= min_drop <= 100:
        raise ValueError("min_drop must be between 1 and 100")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    systems = _load_systems(root, files)
    for name in (baseline, candidate):
        if name not in systems:
            raise ValueError(f"system {name!r} not found; have: {', '.join(sorted(systems))}")
    cfg = GateConfig(min_drop=min_drop, alpha=alpha, allow_overall_drop=allow_overall_drop, fdr=fdr, seed=seed)
    return _gate_dict(compare(systems[baseline], systems[candidate], cfg))


def plan_eval_size(
    discordant: float, questions: int | None = None, diff: float | None = None, power: float = 0.8
) -> dict:
    """Either the smallest gap a question set can detect, or the questions needed for a gap."""
    if not 0 < discordant < 1:
        raise ValueError("discordant must be between 0 and 1 (share of questions where the systems disagree)")
    if (questions is None) == (diff is None):
        raise ValueError("give exactly one of questions (to get the detectable gap) or diff (to get questions needed)")
    if questions is not None:
        if questions < 2:
            raise ValueError("questions must be at least 2")
        d = stats.detectable_diff(questions, discordant, power=power)
        if math.isnan(d):
            return {
                "questions": questions,
                "detectable_gap": None,
                "answer": f"With {questions} questions and {discordant:.0%} disagreement, "
                "no gap is reliably detectable. Add questions.",
            }
        return {
            "questions": questions,
            "detectable_gap": _num(d),
            "answer": f"With {questions} questions, gaps smaller than about {d:.1%} "
            f"can't be told apart from noise ({power:.0%} power, alpha 0.05).",
        }
    if not 0 < diff < 1:
        raise ValueError("diff must be between 0 and 1")
    n = stats.questions_needed(diff, discordant, power=power)
    return {
        "diff": diff,
        "questions_needed": n,
        "answer": f"To detect a {diff:.1%} gap when {discordant:.0%} of questions get different verdicts, "
        f"you need about {n} questions ({power:.0%} power, alpha 0.05).",
    }


def log_results(root: Path, file: str, system: str, run: int, results: list[dict]) -> dict:
    """Append one run of one system to a results file (created if missing)."""
    if not system or len(system) > 100:
        raise ValueError("system name must be 1-100 characters")
    if run < 0:
        raise ValueError("run must be 0 or more")
    if not results:
        raise ValueError("results is empty")
    if len(results) > MAX_RECORDS_PER_LOG:
        raise SandboxError(f"at most {MAX_RECORDS_PER_LOG} results per call")
    path = resolve(root, file, must_exist=False)
    records = []
    for i, r in enumerate(results):
        if not isinstance(r, dict):
            raise ValueError(f"results[{i}] must be an object with question_id and correct")
        d = {"system": system, "run": run, **{k: v for k, v in r.items() if k not in ("system", "run")}}
        records.append(Record.from_dict(d))
    ids = [r.question_id for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("a question_id appears twice in this run")
    if path.exists():
        existing = {(r.system, r.run, r.question_id) for r in load_jsonl(path)}
        clash = [q for q in ids if (system, run, q) in existing]
        if clash:
            raise ValueError(
                f"run {run} of {system!r} already has {len(clash)} of these questions, e.g. {clash[0]}; "
                "use the next run number"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            d = {"system": r.system, "run": r.run, "question_id": r.question_id, "correct": r.correct}
            if r.category is not None:
                d["category"] = r.category
            for k in ("latency_s", "cost_usd"):
                if getattr(r, k) is not None:
                    d[k] = getattr(r, k)
            f.write(json.dumps(d) + "\n")
    return {
        "file": path.relative_to(root).as_posix(),
        "system": system,
        "run": run,
        "written": len(records),
        "accuracy_this_run": _num(sum(r.correct for r in records) / len(records)),
    }
