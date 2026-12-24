# -*- coding: utf-8 -*-
"""Replay the COMMONS-1 training stream, then serve a shop that has never seen the problem. No LLM.

    python -m examples.share_memory
"""

import json
import tempfile
from pathlib import Path

from gamememo.shared import ShareMemory, TenantEpisode

DATA = Path(__file__).resolve().parent.parent / "bench/data/commons1.json"


def main() -> None:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        mem = ShareMemory(tmp, salt="demo-only")
        for e in sorted(data["episodes"], key=lambda e: e["order"]):
            mem.record(TenantEpisode(
                tenant_id=e["tenant"], episode_id=e["episode_id"], task_type=e["task_type"],
                condition_tags=tuple(e["condition_tags"]), candidate_action=e["action"],
                observed_response=e["agent_response"], success=e["success"],
                private_facts=(e["shop"], *e["facts"].values())))
        source = next(e for e in data["episodes"] if e["episode_id"] == "e003")
        print(f"one shop's private record\n  {source['customer_message']}\n")

        query = next(q for q in data["queries"] if q["query_id"] == "h04_w2")
        print(f"a new shop asks\n  {query['customer_message']}\n")
        print("what crosses over")
        for rule in mem.recall(query["task_type"], tuple(query["condition_tags"])):
            print(f"  {rule.action}\n  worked for {rule.successes} shop(s), failed for {rule.failures}, "
                  f"confidence {rule.confidence:.2f}")

        shared = "".join(p.read_text(encoding="utf-8") for p in (Path(tmp) / "shared").glob("*.json"))
        facts = [v for e in data["episodes"] for v in (e["shop"], *e["facts"].values())]
        print(f"\nprivate facts found in the shared plane: {sum(f in shared for f in facts)} of {len(facts)}")


if __name__ == "__main__":
    main()
