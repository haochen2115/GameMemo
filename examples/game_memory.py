# -*- coding: utf-8 -*-
"""Replay one player from the sealed benchmark. No LLM, no embeddings.

    python -m examples.game_memory

On June 19 the player loses with 李信 and says "以后再也不碰这英雄了" ("never touching
this hero again"), without naming the hero. Matches then stream in one by one, and
GameMemory is asked after each whether there is anything to say.
"""

import json
import tempfile
from datetime import datetime
from pathlib import Path

from gamememo.game.memory import GameMemory

DATA = Path(__file__).resolve().parent.parent / "bench/data/e2e_g2.json"
ROLE = {"user": "玩家", "assistant": "助手"}


def main() -> None:
    players = json.loads(DATA.read_text(encoding="utf-8"))["players"]
    player = next(p for p in players if p["id"] == "g2_t7")
    vow = next(i for i in player["items"] if i["id"] == "hero_quit1")
    session = next(s for s in player["sessions"] if s["date"][:16] == vow["chat_at"])
    turns = session["turns"]
    at = next(i for i, t in enumerate(turns) if t.get("item") == vow["id"])

    now = datetime.fromisoformat(session["date"])
    with tempfile.TemporaryDirectory() as tmp:
        mem = GameMemory("g2_t7", storage_dir=tmp, clock=lambda: now)
        mem.ingest_matches(m for m in player["matches"] if m["time"] <= vow["anchor"])
        mem.ingest_chat("\n".join(f"{ROLE[t['role']]}: {t['content']}" for t in turns[at:at + 2]))
        print(f"{vow['chat_at']}  玩家: {turns[at]['content']}\n")

        silent = 0
        for match in (m for m in player["matches"] if vow["anchor"] < m["time"] <= vow["repeat"]):
            mem.ingest_matches([match])
            due = mem.moment(match)
            if due is None:
                silent += 1
                continue
            print(f"… {silent} matches, nothing to say …\n")
            print(f"{match['time']}  {match['hero']}  {match['k']}/{match['d']}/{match['a']}\n{due}\n")
            silent = 0
        print(f"… {silent} more matches, including {vow['hero']} again on {vow['repeat'][:10]}: said once, not twice …")


if __name__ == "__main__":
    main()
