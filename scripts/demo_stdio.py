"""Talk to the installed server over stdio, the way Claude Desktop or Claude Code does."""

import json
import os
import sys

import anyio
from mcp import Client, StdioServerParameters

ROOT = os.path.join(os.path.dirname(__file__), "..", "examples", "results")


async def main() -> None:
    params = StdioServerParameters(
        command="evalgate-mcp", env={**os.environ, "EVALGATE_ROOT": ROOT, "EVALGATE_READ_ONLY": "1"}
    )
    async with Client(params) as c:
        tools = [t.name for t in (await c.list_tools()).tools]
        print("tools:", ", ".join(tools))
        for name, args in [
            ("summarize", {"files": ["baseline.jsonl", "same.jsonl", "regressed.jsonl"]}),
            (
                "compare_systems",
                {"files": ["baseline.jsonl", "regressed.jsonl"], "baseline": "baseline", "candidate": "regressed"},
            ),
        ]:
            r = await c.call_tool(name, args)
            data = r.structured_content or json.loads(r.content[0].text)
            data.pop("markdown", None)
            print(f"\n{name}:", json.dumps(data, indent=1)[:1500])


if __name__ == "__main__":
    anyio.run(main)
    sys.exit(0)
