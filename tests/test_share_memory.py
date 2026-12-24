import json

import pytest

from gamememo.shared import ShareMemory, TenantEpisode, wilson_lower


def episode(tenant, action="open a trace", tags=("stalled",), success=True):
    return TenantEpisode(tenant, f"{tenant}-1", "parcel", tags, action, f"private reply for {tenant}", success)


def test_confidence_grows_with_distinct_tenants_only(tmp_path):
    mem = ShareMemory(tmp_path, salt="t")
    seen = []
    for tenant in ("shop-a", "shop-a", "shop-b", "shop-c"):
        mem.record(episode(tenant))
        seen.append(mem.recall("parcel", ("stalled",))[0].confidence)
    assert seen == pytest.approx([0.27, 0.27, 0.42, 0.53], abs=0.005)
    mem.record(episode("shop-d", success=False))
    assert mem.recall("parcel", ("stalled",))[0].confidence < seen[-1]


def test_conditions_bound_where_an_exception_applies(tmp_path):
    mem = ShareMemory(tmp_path, salt="t")
    mem.record(episode("shop-a"))
    mem.record(episode("shop-b", action="refund twice the price", tags=("stalled", "cold_chain")))
    assert [r.action for r in mem.recall("parcel", ("stalled",))] == ["open a trace"]
    assert len(mem.recall("parcel", ("stalled", "cold_chain"))) == 2


def test_never_successful_actions_are_not_recalled(tmp_path):
    mem = ShareMemory(tmp_path, salt="t")
    mem.record(episode("shop-a", success=False))
    assert mem.recall("parcel", ("stalled",)) == []
    assert wilson_lower(0, 0) == 0.0


@pytest.mark.parametrize("results", ["commons1_test.json", "commons1_test_7b.json"])
def test_recall_reproduces_the_published_contexts(tmp_path, results):
    from bench.commons_run import Conditions

    data = json.load(open("bench/data/commons1.json", encoding="utf-8"))
    rows = json.load(open(f"bench/results/{results}", encoding="utf-8"))["results"]["conf"]["rows"]
    queries = {q["query_id"]: q for q in data["queries"]}
    cond = Conditions(data, None, None, str(tmp_path))
    assert len(rows) == 48
    for row in rows:
        assert cond.memory("conf", queries[row["query_id"]]) == row["memory"]
