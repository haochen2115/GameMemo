<div align="center">

<img src="docs/figures/hero.zh.svg" width="100%" alt="ShareMemory：知道什么不能说的记忆。">

**一个智能体，从每位顾客身上学经验，又不向任何人提起别人。**

[论文](docs/PAPER.md) · [实验记录](docs/EXPERIMENTS.md) · [威胁模型](docs/THREAT_MODEL.md) · [跑一下](#跑一下) · [项目主页](https://haochen2115.github.io/GameMemo/shared-memory/) · [English](README.md)

</div>

![一家店解决了物流停滞。共享全部记录，会把那位顾客的手机号发给其他店铺的陌生顾客；ShareMemory 只传办法。](docs/figures/share-memory.zh.svg)

<sub>Qwen2.5-7B 对同一位顾客的两次回复（节选）。所有顾客和信息均为合成。</sub>

同时服务很多店铺的智能体，应该越做越好。但一条有用的记录里总有两样东西：谁都能用的办法，和不该让别人知道的顾客。

- **原始记录不出店。** 只有结构化的办法和适用条件进入共享层。
- **可信度来自互相独立的店铺。** 1 家成功是 0.27，2 家 0.42，3 家 0.53，同一家重复不算。
- **特例带着条件走。** 一家店给 VIP 的优惠，不会变成所有店的规矩。

## 结果

![ShareMemory 用上办法 43/48，暴露 0/48。满 3 家才共享：18 和 0。LLM 脱敏改写：41 和 21。原始记录：48 和 48。](docs/figures/share-results.zh.svg)

<sub>COMMONS-1 测试集，6 家没见过的店铺共 48 条请求，Qwen2.5-7B。“带出别家店铺信息”指上下文里有其他店铺的顾客信息或专属约定。</sub>

让大模型先把记录脱敏，名字没了，问题还在：在 24 条可能出错的请求里，有 6 条把别家店铺的专属优惠许给了顾客。ShareMemory 一条都没有。

## 跑一下

上面的故事能用基准数据直接重放，几秒钟，不需要模型，也不需要 API key。

```bash
git clone -b shared-memory https://github.com/haochen2115/GameMemo.git && cd GameMemo
pip install -e .
python -m examples.share_memory    # 办法传过去，顾客留下
```

接入自己的智能体：

```python
from gamememo import ShareMemory, TenantEpisode

mem = ShareMemory("runs/shared", salt="换成你自己的密钥")
mem.record(TenantEpisode(
    tenant_id="shop-a", episode_id="case-1", task_type="parcel_stalled",
    condition_tags=("over_72_hours",), candidate_action="发起轨迹追查",
    observed_response="金女士您好，已为您发起追查……", success=True, private_facts=("金女士",),
))
mem.recall("parcel_stalled", ("over_72_hours",))    # 按可信度排序的办法
```

## 结果有多可信

测试集在任何系统运行前就已固定，假设先写下来再跑，没成立的也留在[实验记录](docs/EXPERIMENTS.md)里。按可信度分级的版本是看过第一轮测试结果后设计的，另行登记后在同一测试集上运行。对话由没看过代码的作者编写。但数据是合成的，测试集也不大，请把它们当作受控实验的结果，不要当成线上表现。

ShareMemory 还依赖准确的条件标签，目前不防投毒，也不处理删除请求。

<details>
<summary>复现模型结果</summary>

```bash
pip install -e '.[dev]' && pytest
ollama pull qwen2.5:7b

python -m bench.commons_run run --data bench/data/commons1.json --split test --model qwen2.5:7b \
    --conditions pooled_raw,pooled_summary,quorum3,conf --out runs/commons1_7b.json
```

配图由 [`docs/figures/build.py`](docs/figures/build.py) 根据仓库里的结果文件绘制。

</details>

---

[MIT 许可](LICENSE) · [概念](docs/CONCEPT.md) · [COMMONS 基准](docs/BENCHMARK.md) · 同项目的另一项工作：[GameMemory](https://github.com/haochen2115/GameMemo/blob/main/README.zh-CN.md)
