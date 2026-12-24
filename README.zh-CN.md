<div align="center">

# Event-Grounded Memory for Game Companions

**Hao Chen**

面向游戏陪伴的事件流记忆<br>技术报告，2026 年 10 月

[![Paper](https://img.shields.io/badge/Paper-technical%20report-b31b1b)](docs/PAPER.md) [![Project page](https://img.shields.io/badge/Project-page-2f66a9)](https://haochen2115.github.io/GameMemo/game-memory/zh/) [![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776ab)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/License-MIT-2b7f5c)](LICENSE)

[摘要](#摘要) | [方法](#方法) | [实验结果](#实验结果) | [快速开始](#快速开始) | [复现](#复现) | [引用](#引用) | [English](README.md)

</div>

本仓库是论文 **Event-Grounded Memory for Game Companions**（GameMemory）的官方实现。

<p align="center">
<img src="docs/figures/overview.svg" width="100%" alt="Method overview: anchor an utterance to the match it followed, compile its intention into a predicate over matches, trigger recall on the first match that satisfies it.">
</p>

<sub>**图 1.** 事件流记忆的整体流程，例子来自测试集。(1) 把一句话锚定到它紧随的那局，从而确定“这英雄”是谁；(2) 把其中的意图编译成关于对局的谓词；(3) 之后首个满足谓词的对局触发它；(4) 取回原话。实心点为胜，空心点为负。图中文字译自中文，回复由 Qwen2.5-7B 生成。</sub>

## 摘要

大语言模型智能体的长期记忆通常把交互历史存为文本，再用查询读取。这一假设不适合游戏陪伴：陪伴助手同时观察主观、稀疏的对话流和客观、稠密的对局流，而最需要记忆的时刻往往由对局事件界定，不是由提问界定。本文提出**事件流记忆**，把对局流转换为事件流，用作系统记录、对话的锚点和意图的触发器。在两个预登记、测试集封存的中文基准上，所有系统的输入完全相同：事件触发回忆得分 0.765，检索为 0.452，长上下文为 0.417，Mem0 为 0.252；游戏状态问答达到 0.944，最好的基线为 0.306。

## 方法

给定对局流 *M* 和对话流 *D*，记忆由三部分组成。

1. **以事件流为系统记录。** *E* = φ(*M*) 包含对局本身，以及升段、连败、赛季切换等派生事件。段位、胜率、连败都由它计算，不从对话中抽取。
2. **对话锚定。** 每段话 *u* 对应到 *a*(*u*)，即同一晚上它之前的最后一局，用来解析“这英雄”“这把”等指代。
3. **意图编译。** 誓言、目标、规矩和约定被编译为对局谓词 κ<sub>*u*</sub>，类型包括英雄、段位、连败和双排对象。之后首个满足 κ<sub>*u*</sub>(*m*) = 1 的对局触发该意图。

写入和触发都不调用语言模型，原话不做改写。没有意图被触发时，直接保持沉默，也不调用回复模型。

## 实验结果

**表 1. 信息对等下的事件触发回忆**（e2e_g2 测试集，Qwen2.5-3B）。所有系统都获得全部对话和截至当前的全部对局记录。主分是 48 个应开口时刻与 67 个应沉默时刻的平均。最后一列是 GameMemory 的领先幅度和配对 bootstrap 95% 置信区间。

| 方法 | 主分 | 召回 | 沉默率 | 重复时沉默 | 上下文字数 | GameMemory 领先 |
|:--|--:|--:|--:|--:|--:|--:|
| 无记忆 | 0.452 | 0.000 | 0.776 | 0.826 | 15 | +0.313 [0.235, 0.400] |
| 检索 | 0.452 | 0.000 | 0.776 | 0.870 | 730 | +0.313 [0.235, 0.400] |
| 长上下文 | 0.417 | 0.083 | 0.657 | 0.739 | 12,753 | +0.348 [0.252, 0.444] |
| Mem0 | 0.252 | 0.021 | 0.418 | 0.478 | 997 | +0.513 [0.417, 0.609] |
| **GameMemory** | **0.765** | **0.438** | **1.000** | **1.000** | 60 | |

<p align="center">
<img src="docs/figures/tradeoff.svg" width="100%" alt="Recall against false alarm rate for GameMemory, long context, Mem0 and retrieval.">
</p>

<sub>**图 2.** 召回与误触发率（1 − 沉默率）。(a) 与表 1 设置相同；(b) 7B 回复模型，基线只看到对话。两图的提示模板不同，不能直接比较。</sub>

**表 2. 游戏状态与对话问答**（e2e_g1 测试集，150 题，Qwen2.5-3B）。检索和长上下文同样获得全部对局记录。

| 方法 | 总分 | 游戏状态 | 生活事实 | 承诺 | 事件 × 对话 |
|:--|--:|--:|--:|--:|--:|
| 仅对话记忆 | 0.447 | 0.153 | **0.844** | 0.938 | 0.000 |
| 检索 | 0.460 | 0.236 | 0.781 | **1.000** | 0.000 |
| 长上下文 | 0.467 | 0.306 | 0.625 | 0.875 | 0.000 |
| **GameMemory** | **0.833** | **0.944** | 0.813 | **1.000** | **0.286** |

**表 3. 消融实验**（e2e_g2 测试集，Qwen2.5-3B，提示模板与表 1 不同）。

| 变体 | 主分 | 召回 | 沉默率 | 重复时沉默 |
|:--|--:|--:|--:|--:|
| 完整方法 | 0.861 | 0.667 | 1.000 | 1.000 |
| 由回复模型决定是否开口 | 0.739 | 0.375 | 1.000 | 1.000 |
| 取消“首次满足”约束 | 0.817 | 0.688 | 0.910 | 0.000 |
| 提示中不呈现锚点对局 | 0.896 | 0.750 | 1.000 | 1.000 |

- **触发几乎不出错。** 不使用任何语言模型时，48 个正例触发 47 个，67 个负例触发 0 个。其余损失来自回复模型的措辞。
- **应由记忆决定何时开口。** 交给回复模型决定，主分下降 0.122 [0.052, 0.191]。
- **一个负面结果。** 预期在提示中呈现锚点对局会有帮助，实际没有，差异不显著。
- **不依赖规则。** 把基于规则的意图识别换成 Qwen2.5-7B，得分 0.844，规则版为 0.861。

完整分析见[论文](docs/PAPER.md)，全部实验（包括失败的）见[实验记录](docs/EXPERIMENTS.md)。

## 安装

```bash
git clone https://github.com/haochen2115/GameMemo.git
cd GameMemo
pip install -e '.[dev]'
pytest
```

## 快速开始

用基准数据重放图 1 的例子，不需要语言模型。

```bash
python -m examples.game_memory
```

在自己的陪伴助手中使用：

```python
from gamememo.game.memory import GameMemory

mem = GameMemory("player_001")
mem.ingest_matches(history)
mem.ingest_chat("玩家: 以后再也不碰这英雄了\n助手: 好，先放一放")

mem.ingest_matches([match])
mem.moment(match)                   # 这局之后该提起的话，或 None
mem.context("我上赛季最高到哪了")      # 系统记录 + 相关原话
```

GameMemory 目前支持中文对话和《王者荣耀》对局。一局是一个字典，包含 `time`、`season`、`mode`、`hero`、`position`、`win`、`k`、`d`、`a`、`rank_before`、`rank_after` 和 `duo`。

## 复现

回复模型通过 [Ollama](https://ollama.com/) 在本地运行，温度为 0。

```bash
ollama pull qwen2.5:3b && ollama pull qwen2.5:7b

# 表 1 与图 2(a)
python -m bench.run_moments --data bench/data/e2e_g2.json --split test --context-first \
    --contexts none,gamememo,rag_all,full_all

# 表 2
python -m bench.run_game --data bench/data/e2e_g1.json --split test --contexts chat,gamememo,rag,full

# 表 3
python -m bench.run_moments --data bench/data/e2e_g2.json --split test \
    --contexts gamememo,gm_decide,gm_nofirst,gm_noground

# 图 2(b)
python -m bench.run_moments --data bench/data/e2e_g2.json --split test --model qwen2.5:7b \
    --contexts gamememo,full,rag
```

Mem0 基线需要先单独建库，步骤见[论文附录](docs/PAPER.md)。逐条输出在 [`bench/results`](bench/results)，配图由 [`docs/figures/build.py`](docs/figures/build.py) 绘制。

### 基准

| 基准 | 任务 | 测试集 |
|:--|:--|:--|
| [e2e_g2](bench/data/e2e_g2.json) | 事件触发回忆 | 8 名玩家，正例 48、负例 67、重复 23 |
| [e2e_g1](bench/data/e2e_g1.json) | 状态与对话问答 | 150 题 |

对局由模拟器生成，对话由接触不到被测代码的作者编写。测试集在任何系统运行前封存，假设在测试前登记。

## 仓库结构

```
gamememo/game/       事件流、对话锚定、意图索引（本文方法）
gamememo/personal/   原话对话记忆，以及早期的改写式版本
bench/               基准、基线、封存数据与结果
examples/            可运行的示例
docs/                论文、实验记录、发现
```

## 局限

数据为模拟，测试集规模较小；目前只覆盖四类谓词；小的回复模型会丢掉一部分已触发的内容，最常见的是没有复述誓言本身。

## 引用

```bibtex
@misc{chen2026eventgrounded,
  title        = {Event-Grounded Memory for Game Companions},
  author       = {Chen, Hao},
  year         = {2026},
  month        = oct,
  howpublished = {Technical report},
  url          = {https://github.com/haochen2115/GameMemo}
}
```

## 相关工作

[ShareMemory](https://github.com/haochen2115/GameMemo/blob/shared-memory/README.zh-CN.md)：另一项独立研究，关于多租户智能体的共享记忆。

## 许可

[MIT](LICENSE)
