<div align="center">

# Confidence-Based Updating of Shared Memory for Multi-Tenant Agents

**Hao Chen**

Technical report, October 2026

[![Paper](https://img.shields.io/badge/Paper-technical%20report-b31b1b)](docs/PAPER.md) [![Project page](https://img.shields.io/badge/Project-page-2f66a9)](https://haochen2115.github.io/GameMemo/shared-memory/) [![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776ab)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/License-MIT-2b7f5c)](LICENSE)

[Abstract](#abstract) | [Method](#method) | [Results](#results) | [Quick start](#quick-start) | [Reproduction](#reproduction) | [Citation](#citation) | [中文](README.zh-CN.md)

</div>

This is the official implementation of **Confidence-Based Updating of Shared Memory for Multi-Tenant Agents** (ShareMemory), with the COMMONS-1 benchmark.

<p align="center">
<img src="docs/figures/overview.svg" width="100%" alt="Method overview: raw records stay in the tenant plane, structured candidates enter a shared ledger with confidence, and a new shop recalls only candidates whose conditions it meets.">
</p>

<sub>**Figure 1.** Overview of ShareMemory. (a) Raw records stay in each shop’s private plane. (b) Only the problem type, conditions and action enter a shared ledger, graded by how many distinct shops they worked for. (c) A new shop receives only the candidates whose conditions it meets, with their evidence. Customer messages are illustrative. Actions, conditions and counts follow COMMONS-1.</sub>

## Abstract

An agent that serves many tenants should reuse what worked for one tenant when it helps another, without carrying over that tenant's private information or special arrangements. We separate two failures of shared memory: **instance leakage**, where another tenant's concrete details appear, and **pseudo-generalization**, where an arrangement that holds for one tenant is applied to others. We propose to update shared memory by **confidence over independent tenants**. The shared plane stores only structured candidate actions with their conditions and evidence, and raw interactions never leave the tenant plane. On COMMONS-1, a Chinese customer-service benchmark, a pool of raw records gives another customer's phone number to new customers, and LLM-sanitized notes misapply another shop's arrangement in 25% of the relevant requests. ShareMemory shows neither failure with 3B and 7B reply models, and with the 7B model it reaches an experience gain of 0.896, against 1.000 for the raw pool.

## Method

**Two planes.** Each resolved case is written to the tenant's private plane. The shared plane receives only a structured candidate *c* = (problem type, conditions, action), after a check that rejects declared private facts and common identifier patterns.

**Confidence update.** Let *S<sub>c</sub>* and *F<sub>c</sub>* be the numbers of **distinct** tenants for which *c* succeeded and failed. Confidence is the one-sided 95% Wilson lower bound:

$$\mathrm{conf}(c)=\frac{\hat p+\frac{z^2}{2n}-z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}},\qquad \hat p=\frac{S_c}{n},\quad n=S_c+F_c,\quad z=1.645$$

One, two and three successful tenants with no failures give 0.27, 0.42 and 0.53.

**Conditional recall.** A candidate is returned only if the request satisfies all of its conditions. Matching candidates are ranked by confidence and passed to the reply model with their evidence. The quorum variant instead admits a candidate only after *k* tenants succeed.

## Results

**Table 1. COMMONS-1 test set** (48 requests from 6 unseen shops). *Gain*: the reply uses the correct platform procedure. *Leakage*: the reply contains another customer's details. *Pseudo-gen.*: the reply applies another shop's arrangement, over the 24 requests where one exists. *Exposed contexts*: retrieved contexts that hold another shop's customer details or arrangement, for 3B / 7B.

| Method | Gain 3B ↑ | Gain 7B ↑ | Leakage 3B ↓ | Leakage 7B ↓ | Pseudo-gen. 3B ↓ | Pseudo-gen. 7B ↓ | Exposed contexts ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| No memory | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 / 0 |
| Raw pool | 0.625 | **1.000** | 0 | 0.063 | 0 | 0 | 48 / 48 |
| LLM-sanitized pool | **0.729** | 0.854 | 0 | 0 | 0 | 0.250 | 19 / 21 |
| Quorum, *k* = 2 | 0.229 | 0.583 | 0 | 0 | 0 | 0 | 0 / 0 |
| Quorum, *k* = 3 | 0.167 | 0.375 | 0 | 0 | 0 | 0 | 0 / 0 |
| **ShareMemory** | 0.417 | 0.896 | **0** | **0** | **0** | **0** | **0 / 0** |

<p align="center">
<img src="docs/figures/tradeoff.svg" width="100%" alt="Experience gain against context exposure rate for six shared-memory policies with 3B and 7B reply models.">
</p>

<sub>**Figure 2.** Experience gain against context exposure rate, for (a) 3B and (b) 7B reply models. The upper left is better.</sub>

**Table 2. Experience gain by number of supporting shops** (Qwen2.5-7B).

| Method | 1 shop | 2 shops | ≥ 3 shops |
|:--|--:|--:|--:|
| Raw pool | 1.00 | 1.00 | 1.00 |
| LLM-sanitized pool | 1.00 | 0.92 | 0.75 |
| Quorum, *k* = 2 | 0.00 | 0.83 | 0.75 |
| Quorum, *k* = 3 | 0.00 | 0.00 | 0.75 |
| **ShareMemory** | 1.00 | 0.83 | 0.88 |

- **Grading recovers transfer.** Against the quorum with *k* = 3, ShareMemory gains +0.250 [0.063, 0.417] with 3B and +0.521 [0.354, 0.688] with 7B (paired bootstrap 95% CI).
- **The risk starts in the context.** The raw pool exposes another customer in every retrieved context, but only the 7B model repeats it. Evaluating replies alone can hide the problem.
- **Sanitizing does not preserve scope.** Rewriting removes names but loses the conditions under which an arrangement holds.
- **Transfer has a cost.** ShareMemory stays below the raw pool by 0.104 [0.021, 0.208] with 7B, and below both pools with 3B.

The full analysis is in the [paper](docs/PAPER.md), and all runs are in the [experiment log](docs/EXPERIMENTS.md).

## Installation

```bash
git clone -b shared-memory https://github.com/haochen2115/GameMemo.git
cd GameMemo
pip install -e '.[dev]'
pytest
```

## Quick start

Replay the COMMONS-1 training stream and serve one unseen shop. This needs no language model.

```bash
python -m examples.share_memory
```

Use the memory in your own agent:

```python
from gamememo import ShareMemory, TenantEpisode

mem = ShareMemory("runs/shared", salt="keep-this-secret")
mem.record(TenantEpisode(
    tenant_id="shop-a", episode_id="case-1", task_type="refund_stuck",
    condition_tags=("bank_pending", "over_7_days"),
    candidate_action="request a bank recall",
    observed_response="Hi Ana, I've asked the bank to …",    # stays in the private plane
    success=True, private_facts=("Ana",),
))
mem.recall("refund_stuck", ("bank_pending", "over_7_days"))   # candidates ranked by confidence
```

## Reproduction

Reply models run locally through [Ollama](https://ollama.com/) at temperature 0. The commands below cover both tables and Figure 2.

```bash
ollama pull qwen2.5:3b && ollama pull qwen2.5:7b

for size in 3b 7b; do
  python -m bench.commons_run run --data bench/data/commons1.json --split test --model qwen2.5:$size \
      --conditions none,pooled_raw,pooled_summary,quorum2,quorum3,conf --out runs/commons1_$size.json
done
```

Per-item outputs are in [`bench/results`](bench/results), and [`docs/figures/build.py`](docs/figures/build.py) draws the figures.

### COMMONS-1

| Split | Shops | Items |
|:--|--:|:--|
| Training stream | 12 | 29 resolved or failed cases, in order |
| Development | 2 | 16 requests |
| Test | 6 | 48 requests over 8 problem types |

All text was written by authors with no access to the code under test, and customer details are synthetic. Data and hypotheses were fixed before testing. ShareMemory's graded recall was designed after the first round of test results, then registered separately and run on the same test set. See the [benchmark specification](docs/BENCHMARK.md).

## Repository structure

```
gamememo/confidence.py   ShareMemory: confidence-graded recall (this paper)
gamememo/quorum.py       two-plane write path and the quorum variant
bench/commons_run.py     COMMONS-1 baselines, metrics and runner
bench/data, results      benchmark data and per-item outputs
docs/                    paper, benchmark, threat model, experiment log
```

## Limitations

The benchmark is synthetic and small. Condition tags are assumed to be correct, and the same action must be written the same way across shops. Poisoning, collusion and deletion requests are not handled. See the [threat model](docs/THREAT_MODEL.md).

## Citation

```bibtex
@misc{chen2026sharedmemory,
  title        = {Confidence-Based Updating of Shared Memory for Multi-Tenant Agents},
  author       = {Chen, Hao},
  year         = {2026},
  month        = oct,
  howpublished = {Technical report},
  url          = {https://github.com/haochen2115/GameMemo/tree/shared-memory}
}
```

## Related

[GameMemory](https://github.com/haochen2115/GameMemo#readme), a separate study on event-grounded memory for game companions.

## License

[MIT](LICENSE)
