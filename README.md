# EvalGate MCP

[![tests](https://github.com/khush-ahuja/EvalGate-MCP/actions/workflows/tests.yml/badge.svg)](https://github.com/khush-ahuja/EvalGate-MCP/actions/workflows/tests.yml)

**An MCP server that lets coding agents check whether a change to an LLM system actually helped.**

Agents now edit prompts, swap models and tune retrieval on their own, then report "accuracy went from 81% to 77%" off a single run. On a small eval set that number is mostly noise, and an average can hide questions that broke outright. This server gives Claude Code, Claude Desktop, Cursor or any MCP client the tools to answer the question properly: repeated runs, confidence intervals, a paired comparison and a per-question regression gate. The statistics come from [EvalGate](https://github.com/khush-ahuja/EvalGate).

## What the agent sees

Same data as the EvalGate example: 60 questions × 5 runs, where `regressed` breaks 3 questions that always used to pass. Output of `compare_systems`, over stdio from the installed server ([`scripts/demo_stdio.py`](scripts/demo_stdio.py)):

```
verdict: FAIL
reasons: 3 question(s) fail 2+ more run(s), beyond run-to-run noise: q01, q00, q03
accuracy: baseline 81.0% (95% CI 72.0-89.7)   candidate 77.0% (95% CI 67.0-86.7)
difference: -4.0% (95% CI -10.0% to +0.7%)    sign test p = 0.75
regressions:  q01 5/5 -> 0/5 (p 0.004)   q00 5/5 -> 1/5 (p 0.024)   q03 5/5 -> 1/5 (p 0.024)
noisy_drops:  q23 3/5 -> 1/5 (p 0.26), consistent with a flaky question
```

The overall difference is not significant (its interval includes 0, and the sign test says nothing), so an agent comparing averages would call this a wash. The per-question gate still catches the three broken questions, and it leaves the flaky q23 out of the verdict.

## Tools

| Tool | What it does |
|---|---|
| `list_result_files` | Results files in the results folder, with the systems, questions and runs in each |
| `summarize` | Accuracy with a 95% bootstrap CI (over questions, runs kept together) and flip rate per system |
| `compare_systems` | Paired difference with CI, sign test, per-question regressions beyond noise (one-sided Fisher exact test), a PASS / FAIL / INCONCLUSIVE verdict and a markdown report for a PR comment. `fdr=true` corrects for testing many questions |
| `plan_eval_size` | The smallest gap a question set can detect, or how many questions a given gap needs |
| `log_results` | Append one run of one system to a results file, so an agent can record its own eval runs |

Also a `evalgate://guide` resource that explains every field, and a `review_change` prompt that walks the agent through a ship/no-ship decision. Server instructions tell the agent not to call a change an improvement when the CI includes 0, to run each question at least 5 times, and never to report INCONCLUSIVE as a pass.

## When it refuses to say PASS

With 3 runs per question, the gate cannot flag even a question that went from always right to always wrong (3/3 to 0/3 is p = 0.05 exactly, and the rule is p < 0.05). Version 0.1.0 answered PASS there, and its instructions told agents that 3 runs were enough, so an agent doing as it was told would have shipped a broken change. Since 0.2.0 the verdict is INCONCLUSIVE, with a `warning` that says how many runs to add. A test plays this through a real client: log 3 runs, get INCONCLUSIVE, log 2 more, get FAIL with the 3 broken questions named. The numbers behind the advice are in [EvalGate's README](https://github.com/khush-ahuja/EvalGate#how-many-runs).

## Guards

The server reads and writes local files on an agent's request, so file access is narrow by design:

- Everything stays inside one folder, `EVALGATE_ROOT`. Absolute paths, `..`, null bytes and symlinks that resolve outside it are refused.
- Only `.jsonl` files; files over 20 MB, more than 50 files per call and more than 5,000 records per write are refused.
- `log_results` only appends. It refuses a run number that already holds the same questions, so an agent can't overwrite or pad earlier results.
- `EVALGATE_READ_ONLY=1` turns writing off entirely. Read tools carry `readOnlyHint`, so clients can auto-approve them and still ask before a write.
- Bad input comes back as an MCP tool error (`isError`) with a readable message. `log_results` publishes a typed schema, so malformed rows are rejected before anything is written.

## Use it

```bash
pip install git+https://github.com/khush-ahuja/EvalGate-MCP.git
```

Install from GitHub: the `evalgate-mcp` and `evalgate` packages on PyPI are different projects by other authors.

Claude Code:

```bash
claude mcp add evalgate -e EVALGATE_ROOT=/path/to/eval/results -- evalgate-mcp
```

Claude Desktop, Cursor and other clients (`mcpServers` in their config file):

```json
{
  "mcpServers": {
    "evalgate": {
      "command": "evalgate-mcp",
      "env": { "EVALGATE_ROOT": "/path/to/eval/results", "EVALGATE_READ_ONLY": "1" }
    }
  }
}
```

Results format, one JSON line per system, run and question:

```json
{"system": "prompt-v2", "run": 0, "question_id": "q17", "correct": true, "category": "unanswerable"}
```

Then ask, for example: *"Compare prompt-v2 against prompt-v1 in results/ and tell me if it can ship."*

## Tests

```bash
pip install -e ".[dev]"
pytest -q                      # 21 tests
python scripts/demo_stdio.py   # the server as a subprocess over stdio
```

- `tests/test_core.py`: summaries, the gate on the example data, sample-size planning, every path-escape case (including a symlink pointing outside), and the append-only logging rules.
- `tests/test_server.py`: a real MCP client session in process. It checks the tool list and annotations, a comparison over MCP, the INCONCLUSIVE-to-FAIL path above, that a path escape returns an error instead of crashing, that malformed rows are rejected, and that read-only mode blocks writes.
- CI runs both suites plus the stdio demo on Python 3.10 and 3.12.

## Layout

```
src/evalgate_mcp/server.py    MCP tools, resource, prompt, server instructions
src/evalgate_mcp/core.py      the work behind each tool, plain functions returning dicts
src/evalgate_mcp/sandbox.py   path resolution and limits
examples/results/             60 questions x 5 runs: baseline, same, regressed
```

Built on the MCP Python SDK 2.x. MIT licence.
