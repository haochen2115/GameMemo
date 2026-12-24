<div align="center">

<a href="#gamememory"><img src="docs/figures/hero.zh.svg" width="100%" alt="GameMemo。GameMemory 知道什么时候开口，ShareMemory 知道什么不能说。"></a>

**让智能体的记忆，知道什么时候开口，也知道什么不能说。**

[GameMemory](#gamememory) · [ShareMemory](#sharememory) · [跑一下](#跑一下) · [项目主页](https://haochen2115.github.io/GameMemo/) · [English](README.md)

</div>

多数智能体的记忆是等人提问，再去旧文本里找答案。GameMemo 用两项研究补上它漏掉的部分。**GameMemory** 让游戏陪伴在对的时刻主动说出对的话，不用等人问。**ShareMemory** 让一个智能体从许多顾客身上学经验，又不把任何一位顾客的信息带给下一位。

## GameMemory

![基准中的 49 局真实时间线。6 月 19 日玩家说再也不碰“这英雄”，没有说名字；GameMemory 沉默 47 局，在 7 月 11 日玩家再次选它时提起。](docs/figures/game-memory.zh.svg)

<sub>封存测试集里的一名模拟玩家，每个点是一局。右下是 Qwen2.5-7B 的原始回复，中英混杂也照原样保留。</sub>

玩家随口说的很多话，要到以后才有用：“这英雄我再也不碰了”“上星耀就买那根海竿”“连输三把就叫我下线”。没有人会专门来问这些话，该想起它们的信号是一局游戏。

- **以对局为时钟。** 每句话都对应到它前面那一局，所以“这英雄”就是李信。
- **把承诺变成触发条件。** 誓言、目标、规矩，都变成对后续对局的判断。
- **记忆决定何时说，模型决定怎么说。** 没有该提的事，就不调用模型，也不开口。

![GameMemory 说对 21/48，误开口 0/67。长上下文 4 和 23，Mem0 1 和 39，检索 0 和 15。](docs/figures/game-results.zh.svg)

<sub>所有系统拿到完全相同的聊天和对局记录，回复模型为 Qwen2.5-3B。[实验 E23](docs/EXPERIMENTS.md)</sub>

触发本身在 48 个该开口的时刻命中 **47 个**，在 67 个不该开口的时刻一次都没有误触发，之后的损失来自小模型的措辞。在另一组实验里换成 7B 回复模型，48 次说对 40 次，误开口仍是 0。

[论文](docs/PAPER.md) · [代码](gamememo/game) · [全部实验](docs/EXPERIMENTS.md)

## ShareMemory

![一家店解决了物流停滞。共享全部记录，会把那位顾客的手机号发给其他店铺的陌生顾客；ShareMemory 只传办法。](docs/figures/share-memory.zh.svg)

<sub>Qwen2.5-7B 对同一位顾客的两次回复（节选）。所有顾客和信息均为合成。</sub>

同时服务很多店铺的智能体，应该越做越好。但一条有用的记录里总有两样东西：谁都能用的办法，和不该让别人知道的顾客。

- **原始记录不出店。** 只有结构化的办法和适用条件进入共享层。
- **可信度来自互相独立的店铺。** 1 家成功是 0.27，2 家 0.42，3 家 0.53，同一家重复不算。
- **特例带着条件走。** 一家店给 VIP 的优惠，不会变成所有店的规矩。

![ShareMemory 用上办法 43/48，暴露 0/48。满 3 家才共享：18 和 0。LLM 脱敏改写：41 和 21。原始记录：48 和 48。](docs/figures/share-results.zh.svg)

<sub>COMMONS-1 测试集，6 家没见过的店铺共 48 条请求，Qwen2.5-7B。“带出别家店铺信息”指上下文里有其他店铺的顾客信息或专属约定。</sub>

让大模型先把记录脱敏，名字没了，问题还在：在 24 条可能出错的请求里，有 6 条把别家店铺的专属优惠许给了顾客。ShareMemory 一条都没有。

[论文](docs/shared/PAPER.md) · [代码](gamememo/shared) · [威胁模型](docs/shared/THREAT_MODEL.md) · [全部实验](docs/shared/EXPERIMENTS.md)

## 跑一下

上面两个故事都能用基准数据直接重放，几秒钟，不需要模型，也不需要 API key。

```bash
git clone https://github.com/haochen2115/GameMemo.git && cd GameMemo
pip install -e .

python -m examples.game_memory     # 沉默 47 局，然后提醒
python -m examples.share_memory    # 办法传过去，顾客留下
```

接入自己的智能体：

```python
from gamememo.game.memory import GameMemory

mem = GameMemory("player_001")
mem.ingest_matches(history)          # 对局记录，来一局写一局
mem.ingest_chat("玩家: 以后再也不碰这英雄了\n助手: 好，先放一放")

mem.ingest_matches([match])
mem.moment(match)                    # 现在该提起的话，或 None
```

```python
from gamememo.shared import ShareMemory, TenantEpisode

mem = ShareMemory("runs/shared", salt="换成你自己的密钥")
mem.record(TenantEpisode(
    tenant_id="shop-a", episode_id="case-1", task_type="parcel_stalled",
    condition_tags=("over_72_hours",), candidate_action="发起轨迹追查",
    observed_response="金女士您好，已为您发起追查……", success=True, private_facts=("金女士",),
))
mem.recall("parcel_stalled", ("over_72_hours",))    # 按可信度排序的办法
```

GameMemory 目前支持中文聊天和《王者荣耀》对局。一局是一个字典，包含 `time`、`season`、`mode`、`hero`、`position`、`win`、`k`、`d`、`a`、`rank_before`、`rank_after` 和 `duo`。

## 结果有多可信

测试集在任何系统运行前就已固定，假设先写下来再跑，没成立的也留在实验记录里，对话由没看过代码的作者编写。但数据是模拟的，测试集也不大，请把它们当作受控实验的结果，不要当成线上表现。

ShareMemory 还依赖准确的条件标签，目前不防投毒，也不处理删除请求。

<details>
<summary>复现模型结果</summary>

```bash
pip install -e '.[dev]' && pytest
ollama pull qwen2.5:3b && ollama pull qwen2.5:7b

# GameMemory，信息对等
python -m bench.run_moments --data bench/data/e2e_g2.json --split test --context-first \
    --contexts gamememo,rag_all,full_all

# ShareMemory
python -m bench.commons_run run --data bench/data/commons1.json --split test --model qwen2.5:7b \
    --conditions pooled_raw,pooled_summary,quorum3,conf --out runs/commons1_7b.json
```

Mem0 对照需要先单独建库，步骤见[论文附录](docs/PAPER.md)。配图由 [`docs/figures/build.py`](docs/figures/build.py) 根据仓库里的结果文件绘制。

</details>

---

[MIT 许可](LICENSE) · [原话记忆与改写式记忆的对比](docs/FINDINGS.md) · [分支说明](docs/BRANCHING.md)
