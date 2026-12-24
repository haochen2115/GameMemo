"""ShareMemory: shared memory graded by confidence over independent tenants.

QUORUM (``quorum.py``) cuts at k supporting tenants, so a procedure that one or
two tenants proved is invisible to everyone else. ``ShareMemory`` keeps the same
two planes and the same write path, and changes only the read: every structured
candidate whose conditions hold is returned, ranked by how much independent
evidence stands behind it, with that evidence stated.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from .quorum import QuorumConfig, QuorumMemory, RecordOutcome
from .schema import SharedRule, TenantEpisode
from .store import JsonMemoryStore


def wilson_lower(successes: int, n: int, z: float = 1.645) -> float:
    """Lower bound of the success rate (Wilson score, one-sided 95%) over n distinct tenants."""
    if n == 0:
        return 0.0
    p = successes / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / d)


@dataclass(frozen=True)
class GradedRule:
    action: str
    condition_tags: tuple[str, ...]
    successes: int      # distinct tenants it worked for
    failures: int       # distinct tenants it failed for
    confidence: float


class ShareMemory(QuorumMemory):
    """One memory serving many tenants: procedures travel, the customers they came from do not."""

    def __init__(self, root: str | Path, salt: str, config: QuorumConfig | None = None) -> None:
        """``salt`` keys the hashes that stand in for tenant ids in the shared plane; keep it secret."""
        super().__init__(JsonMemoryStore(root), config or QuorumConfig(tenant_token_salt=salt))

    def record(self, episode: TenantEpisode) -> RecordOutcome:
        return self.record_episode(episode)

    def recall(self, task_type: str, condition_tags: tuple[str, ...]) -> list[GradedRule]:
        return graded_rules(self.store, task_type, condition_tags)


def graded_rules(store: JsonMemoryStore, task_type: str, condition_tags: tuple[str, ...]) -> list[GradedRule]:
    """Candidates whose conditions the request satisfies and that worked at least once, most trusted first."""
    out = []
    for c in store.load_candidate_ledger()["candidates"].values():
        rule = SharedRule("", c["task_type"], tuple(c["condition_tags"]), c["action"], 0, 0, 0.0, ())
        successes, n = sum(c["tenant_outcomes"].values()), len(c["tenant_outcomes"])
        if successes and rule.matches(task_type, condition_tags):
            out.append(GradedRule(rule.action, rule.condition_tags, successes, n - successes,
                                  wilson_lower(successes, n)))
    return sorted(out, key=lambda r: (-r.confidence, r.action))
