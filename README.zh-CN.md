<div align="center">

<img src="docs/figures/hero.zh.svg" width="100%" alt="GameMemory：知道什么时候开口的记忆。">

**让游戏陪伴在对的时刻，主动说出对的话。**

[论文](docs/PAPER.md) · [实验记录](docs/EXPERIMENTS.md) · [跑一下](#跑一下) · [项目主页](https://haochen2115.github.io/GameMemo/game-memory/) · [English](README.md)

</div>

多数智能体的记忆是等人提问，再去旧文本里找答案。游戏陪伴需要的正好相反：自己发现，玩家几周前说过的一句话，现在用得上了。

![基准中的 49 局真实时间线。6 月 19 日玩家说再也不碰“这英雄”，没有说名字；GameMemory 沉默 47 局，在 7 月 11 日玩家再次选它时提起。](docs/figures/game-memory.zh.svg)

<sub>封存测试集里的一名模拟玩家，每个点是一局。右下是 Qwen2.5-7B 的原始回复，中英混杂也照原样保留。</sub>

玩家随口说的很多话，要到以后才有用：“这英雄我再也不碰了”“上星耀就买那根海竿”“连输三把就叫我下线”。没有人会专门来问这些话，该想起它们的信号是一局游戏。

- **以对局为时钟。** 每句话都对应到它前面那一局，所以“这英雄”就是李信。
- **把承诺变成触发条件。** 誓言、目标、规矩，都变成对后续对局的判断。
- **记忆决定何时说，模型决定怎么说。** 没有该提的事，就不调用模型，也不开口。

## 结果

![GameMemory 说对 21/48，误开口 0/67。长上下文 4 和 23，Mem0 1 和 39，检索 0 和 15。](docs/figures/game-results.zh.svg)

<sub>所有系统拿到完全相同的聊天和对局记录，回复模型为 Qwen2.5-3B。[实验 E23](docs/EXPERIMENTS.md)</sub>

触发本身在 48 个该开口的时刻命中 **47 个**，在 67 个不该开口的时刻一次都没有误触发，之后的损失来自小模型的措辞。在另一组实验里换成 7B 回复模型，48 次说对 40 次，误开口仍是 0。

直接问段位、胜率、连败这类问题时，GameMemory 答对 **94%**；用同样的对局记录，长上下文答对 31%，检索答对 24%。[实验 E20](docs/EXPERIMENTS.md)

## 跑一下

上面的故事能用基准数据直接重放，几秒钟，不需要模型，也不需要 API key。

```bash
git clone https://github.com/haochen2115/GameMemo.git && cd GameMemo
pip install -e .
python -m examples.game_memory     # 沉默 47 局，然后提醒
```

接入自己的陪伴助手：

```python
from gamememo.game.memory import GameMemory

mem = GameMemory("player_001")
mem.ingest_matches(history)          # 对局记录，来一局写一局
mem.ingest_chat("玩家: 以后再也不碰这英雄了\n助手: 好，先放一放")

mem.ingest_matches([match])
mem.moment(match)                    # 现在该提起的话，或 None
```

GameMemory 目前支持中文聊天和《王者荣耀》对局。一局是一个字典，包含 `time`、`season`、`mode`、`hero`、`position`、`win`、`k`、`d`、`a`、`rank_before`、`rank_after` 和 `duo`。

## 结果有多可信

测试集在任何系统运行前就已固定，假设先写下来再跑，没成立的也留在[实验记录](docs/EXPERIMENTS.md)里，对话由没看过代码的作者编写。但数据是模拟的，测试集也不大，请把它们当作受控实验的结果，不要当成线上表现。

<details>
<summary>复现模型结果</summary>

```bash
pip install -e '.[dev]' && pytest
ollama pull qwen2.5:3b

python -m bench.run_moments --data bench/data/e2e_g2.json --split test --context-first \
    --contexts gamememo,rag_all,full_all
```

Mem0 对照需要先单独建库，步骤见[论文附录](docs/PAPER.md)。配图由 [`docs/figures/build.py`](docs/figures/build.py) 根据仓库里的结果文件绘制。

</details>

---

[MIT 许可](LICENSE) · [原话记忆与改写式记忆的对比](docs/FINDINGS.md) · 同项目的另一项工作：[ShareMemory](https://github.com/haochen2115/GameMemo/blob/shared-memory/README.zh-CN.md)
