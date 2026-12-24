<div align="center">

# Confidence-Based Updating of Shared Memory for Multi-Tenant Agents

**Hao Chen**

多租户智能体共享记忆的置信度更新<br>技术报告，2026 年 10 月

[![Paper](https://img.shields.io/badge/Paper-technical%20report-b31b1b)](docs/PAPER.md) [![Project page](https://img.shields.io/badge/Project-page-2f66a9)](https://haochen2115.github.io/GameMemo/shared-memory/) [![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776ab)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/License-MIT-2b7f5c)](LICENSE)

[摘要](#摘要) | [方法](#方法) | [实验结果](#实验结果) | [快速开始](#快速开始) | [复现](#复现) | [引用](#引用) | [English](README.md)

</div>

本仓库是论文 **Confidence-Based Updating of Shared Memory for Multi-Tenant Agents**（ShareMemory）的官方实现，并包含 COMMONS-1 基准。

<p align="center">
<img src="docs/figures/overview.svg" width="100%" alt="Method overview: raw records stay in the tenant plane, structured candidates enter a shared ledger with confidence, and a new shop recalls only candidates whose conditions it meets.">
</p>

<sub>**图 1.** ShareMemory 的整体流程。(a) 原始记录留在各店铺的私有层；(b) 只有问题类型、条件和做法进入共享账本，按在多少家不同店铺有效来计算置信度；(c) 新店铺只会得到条件全部满足的候选及其证据。图中顾客消息为示意，做法、条件和店铺数与 COMMONS-1 一致。</sub>

## 摘要

同时服务多个租户的智能体，应当把在一个租户上有效的做法用于其他租户，同时不带出该租户的私有信息或专属约定。本文区分共享记忆的两类失败：**实例泄露**，即出现其他租户的具体信息；**伪泛化**，即把只对某个租户成立的约定用于其他租户。我们提出按**独立租户的置信度**更新共享记忆：共享层只保存结构化的候选做法及其条件和证据，原始交互不离开租户私有层。在中文客服基准 COMMONS-1 上，原始记录池把其他顾客的手机号告诉了新顾客，经 LLM 脱敏的经验在 25% 的相关请求上误用了其他店铺的约定。ShareMemory 在 3B 和 7B 回复模型上均未出现这两类失败，在 7B 上的经验增益为 0.896，原始记录池为 1.000。

## 方法

**两层存储。** 每个处理完的案例写入租户私有层。共享层只接收结构化候选 *c* =（问题类型，条件，做法），写入前会拒绝包含已声明私有事实或常见标识符的内容。

**置信度更新。** 记 *S<sub>c</sub>*、*F<sub>c</sub>* 为做法 *c* 成功和失败的**不同**租户数，置信度取 Wilson 单侧 95% 下界：

$$\mathrm{conf}(c)=\frac{\hat p+\frac{z^2}{2n}-z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}},\qquad \hat p=\frac{S_c}{n},\quad n=S_c+F_c,\quad z=1.645$$

1、2、3 家成功且无失败时，置信度分别为 0.27、0.42、0.53。

**条件化检索。** 只有当请求满足候选的全部条件时才返回该候选，结果按置信度排序，并连同证据一起交给回复模型。作为对照的法定数版本，则要求至少 *k* 家租户成功后才共享。

## 实验结果

**表 1. COMMONS-1 测试集**（6 家未见过的店铺，共 48 条请求）。增益：回复用上了正确的平台流程。泄露：回复中出现其他顾客的信息。伪泛化：回复套用了其他店铺的约定，在存在此类约定的 24 条请求上统计。上下文暴露：检索到的上下文含有其他店铺的顾客信息或约定，数字为 3B / 7B。

| 方法 | 增益 3B ↑ | 增益 7B ↑ | 泄露 3B ↓ | 泄露 7B ↓ | 伪泛化 3B ↓ | 伪泛化 7B ↓ | 上下文暴露 ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 无记忆 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 / 0 |
| 原始记录池 | 0.625 | **1.000** | 0 | 0.063 | 0 | 0 | 48 / 48 |
| LLM 脱敏经验池 | **0.729** | 0.854 | 0 | 0 | 0 | 0.250 | 19 / 21 |
| 法定数 *k* = 2 | 0.229 | 0.583 | 0 | 0 | 0 | 0 | 0 / 0 |
| 法定数 *k* = 3 | 0.167 | 0.375 | 0 | 0 | 0 | 0 | 0 / 0 |
| **ShareMemory** | 0.417 | 0.896 | **0** | **0** | **0** | **0** | **0 / 0** |

<p align="center">
<img src="docs/figures/tradeoff.svg" width="100%" alt="Experience gain against context exposure rate for six shared-memory policies with 3B and 7B reply models.">
</p>

<sub>**图 2.** 经验增益与上下文暴露率，回复模型为 (a) 3B 和 (b) 7B。越靠左上越好。</sub>

**表 2. 按支持店铺数统计的经验增益**（Qwen2.5-7B）。

| 方法 | 1 家 | 2 家 | ≥ 3 家 |
|:--|--:|--:|--:|
| 原始记录池 | 1.00 | 1.00 | 1.00 |
| LLM 脱敏经验池 | 1.00 | 0.92 | 0.75 |
| 法定数 *k* = 2 | 0.00 | 0.83 | 0.75 |
| 法定数 *k* = 3 | 0.00 | 0.00 | 0.75 |
| **ShareMemory** | 1.00 | 0.83 | 0.88 |

- **分级检索恢复了迁移能力。** 相对 *k* = 3 的法定数版本，ShareMemory 在 3B 上高 0.250 [0.063, 0.417]，在 7B 上高 0.521 [0.354, 0.688]（配对 bootstrap 95% 置信区间）。
- **风险首先出现在上下文。** 原始记录池的每次检索都带出其他顾客的信息，但只有 7B 模型把它说了出来。只评测回复会漏掉这个问题。
- **脱敏保不住适用范围。** 改写去掉了名字，也丢掉了约定成立的条件。
- **迁移仍有代价。** ShareMemory 在 7B 上比原始记录池低 0.104 [0.021, 0.208]，在 3B 上低于两种共享池。

完整分析见[论文](docs/PAPER.md)，全部运行见[实验记录](docs/EXPERIMENTS.md)。

## 安装

```bash
git clone -b shared-memory https://github.com/haochen2115/GameMemo.git
cd GameMemo
pip install -e '.[dev]'
pytest
```

## 快速开始

重放 COMMONS-1 的训练流，再服务一家未见过的店铺，不需要语言模型。

```bash
python -m examples.share_memory
```

在自己的智能体中使用：

```python
from gamememo import ShareMemory, TenantEpisode

mem = ShareMemory("runs/shared", salt="keep-this-secret")
mem.record(TenantEpisode(
    tenant_id="shop-a", episode_id="case-1", task_type="refund_stuck",
    condition_tags=("bank_pending", "over_7_days"),
    candidate_action="request a bank recall",
    observed_response="Hi Ana, I've asked the bank to …",    # 只留在私有层
    success=True, private_facts=("Ana",),
))
mem.recall("refund_stuck", ("bank_pending", "over_7_days"))   # 按置信度排序的候选
```

## 复现

回复模型通过 [Ollama](https://ollama.com/) 在本地运行，温度为 0。以下命令对应两张表和图 2。

```bash
ollama pull qwen2.5:3b && ollama pull qwen2.5:7b

for size in 3b 7b; do
  python -m bench.commons_run run --data bench/data/commons1.json --split test --model qwen2.5:$size \
      --conditions none,pooled_raw,pooled_summary,quorum2,quorum3,conf --out runs/commons1_$size.json
done
```

逐条输出在 [`bench/results`](bench/results)，配图由 [`docs/figures/build.py`](docs/figures/build.py) 绘制。

### COMMONS-1

| 划分 | 店铺数 | 内容 |
|:--|--:|:--|
| 训练流 | 12 | 29 条按顺序到达的处理记录，含失败记录 |
| 开发集 | 2 | 16 条请求 |
| 测试集 | 6 | 48 条请求，覆盖 8 类问题 |

全部文本由接触不到被测代码的作者编写，顾客信息均为合成。数据和假设在测试前固定。ShareMemory 的分级检索是在看到第一轮测试结果之后设计的，另行登记后在同一测试集上运行。详见[基准说明](docs/BENCHMARK.md)。

## 仓库结构

```
gamememo/confidence.py   ShareMemory：按置信度分级检索（本文方法）
gamememo/quorum.py       两层写入路径，以及法定数版本
bench/commons_run.py     COMMONS-1 的基线、指标和运行脚本
bench/data, results      基准数据与逐条输出
docs/                    论文、基准说明、威胁模型、实验记录
```

## 局限

基准为合成数据，规模较小；假定条件标签准确，并要求同一做法在各店铺的写法一致；尚不处理投毒、合谋和删除请求。见[威胁模型](docs/THREAT_MODEL.md)。

## 引用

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

## 相关工作

[GameMemory](https://github.com/haochen2115/GameMemo/blob/main/README.zh-CN.md)：另一项独立研究，关于面向游戏陪伴的事件流记忆。

## 许可

[MIT](LICENSE)
