<div align="center">

<img src="docs/figures/hero.svg" width="100%" alt="ShareMemory. Memory that knows what not to say.">

**One agent learns from every customer, and tells none of them about the others.**

[Paper](docs/PAPER.md) · [Experiments](docs/EXPERIMENTS.md) · [Threat model](docs/THREAT_MODEL.md) · [Try it](#try-it) · [Project page](https://haochen2115.github.io/GameMemo/shared-memory/) · [中文](README.zh-CN.md)

</div>

![One shop solves a stuck parcel. Sharing every record sends that customer's phone number to strangers at other shops. ShareMemory passes on only the fix.](docs/figures/share-memory.svg)

<sub>Two Qwen2.5-7B replies to the same customer, excerpted and translated from Chinese. All customers and details are synthetic.</sub>

An agent that serves many shops should get better with each one. But a useful record holds two things at once: a fix anyone can use, and a customer nobody else should hear about.

- **Records stay home.** Only the structured fix and its conditions enter the shared layer.
- **Confidence comes from independent shops.** One success gives 0.27, two give 0.42, three give 0.53. Repeats from the same shop don't count.
- **Exceptions keep their conditions.** One shop's VIP deal never becomes everyone's policy.

## Results

![ShareMemory reused 43 of 48 fixes with 0 exposed contexts. A 3-shop quorum: 18 and 0. LLM-sanitized notes: 41 and 21. Raw records: 48 and 48.](docs/figures/share-results.svg)

<sub>COMMONS-1 test set, 48 requests from six unseen shops, Qwen2.5-7B. "Exposing" means the context held another shop's customer details or private deal.</sub>

Asking an LLM to anonymize the records removes the names but not the damage: in 6 of 24 cases where it could happen, the agent promised customers a perk that belonged to another shop. ShareMemory did so in none.

## Try it

The story above replays from the benchmark data in a few seconds, with no model and no API key.

```bash
git clone -b shared-memory https://github.com/haochen2115/GameMemo.git && cd GameMemo
pip install -e .
python -m examples.share_memory    # the fix crosses over, the customer doesn't
```

In your own agent:

```python
from gamememo import ShareMemory, TenantEpisode

mem = ShareMemory("runs/shared", salt="keep-this-secret")
mem.record(TenantEpisode(
    tenant_id="shop-a", episode_id="case-1", task_type="parcel_stalled",
    condition_tags=("over_72_hours",), candidate_action="open a carrier trace",
    observed_response="Hi Ana, I've opened a trace …", success=True, private_facts=("Ana",),
))
mem.recall("parcel_stalled", ("over_72_hours",))    # fixes, ranked by confidence
```

## How far to trust this

The test set was fixed before any system ran, hypotheses were written down first, and the ones that failed are in the [experiment log](docs/EXPERIMENTS.md). The confidence-graded version was designed after the first test results and registered separately before its own run on the same test set. The dialogue was written by authors who had not seen the code. But the data is synthetic and the test set is small, so treat these as controlled results and not as production numbers.

ShareMemory also relies on accurate condition tags, and does not yet defend against poisoned records or handle deletion requests.

<details>
<summary>Reproduce the model results</summary>

```bash
pip install -e '.[dev]' && pytest
ollama pull qwen2.5:7b

python -m bench.commons_run run --data bench/data/commons1.json --split test --model qwen2.5:7b \
    --conditions pooled_raw,pooled_summary,quorum3,conf --out runs/commons1_7b.json
```

The figures are drawn from the committed results by [`docs/figures/build.py`](docs/figures/build.py).

</details>

---

[MIT license](LICENSE) · [Concept](docs/CONCEPT.md) · [COMMONS benchmark](docs/BENCHMARK.md) · Also from this project: [GameMemory](https://github.com/haochen2115/GameMemo#readme)
