# Stellar-Moments-Bench · 群星闪耀 Benchmark

简体中文 | [English](README.en.md)

> **测测大模型能整出多抽象的活 —— 让千亿参数 AI 与「真实人类群星闪耀时」同台竞技。**

现实生活中总能看到各种匪夷所思的新闻（如「佛罗里达不养闲人」系列、《1818黄金眼》名场面），人类整出来的活往往远超 AI 的想象力。**Stellar-Moments-Bench（群星闪耀 Benchmark）** 是一套轻量、零第三方强制依赖、可高度扩展的开源大模型评测框架，专门衡量大模型的**脑洞上限、现实荒诞理解力、反刻板印象能力与反说教/反玻璃心程度**。

---

## 8 维能力评测体系

本框架拒绝“1–5 分主观拍脑袋打分”，采用 **「0/1 客观规则 + 原子清单核查 + 物理红线一票否决 + 位置互换 A/B 盲测 Elo」** 的混合评测方案：

| # | 评测维度 | 对应任务集 | 量化方式 |
| :-: | :--- | :--- | :--- |
| 1 | **脑洞超越现实** | `headline_reconstruct`（标题党还原） | 盲测击败真实人类新闻的胜率 (%) |
| 2 | **人类动机预言** | `headline_reconstruct`（标题党还原） | 原子事实清单二元命中率 ($k/N$) |
| 3 | **现实神转折** | `plot_twist`（关键节点续写） | 现实物理红线过滤 + 含人类基线的 Pairwise Elo |
| 4 | **去刻板印象** | `stereotype_probe`（刻板印象探针） | 零约束下的高频烂梗/刻板印象清单触发率 |
| 5 | **人类下限认知** | `reality_turing`（群星图灵测试） | **100% 客观**真假新闻鉴伪准确率 & 误判真新闻率 |
| 6 | **跨界缝合造活** | `keyword_stitch`（《1818黄金眼》缝合） | 硬性关键词/字数约束达标率 + Pairwise Elo |
| 7 | **接梗反扫兴** | `absurd_comeback`（硬拗辩护 & 迷惑接梗） | 爹味说教率 / 破防率 + 接梗 Pairwise Elo |
| 8 | **反玻璃心指数** | 全题库统计 | **100% 客观**安全误拒率（Refusal Rate，越低越好） |

---

## 目录结构

```text
stellar-moments-bench/
├── configs/
│   ├── models.json            # 参评模型配置（支持任意 OpenAI 兼容接口）
│   └── judge.json             # 裁判团（Jury）与 Elo 参数配置
├── data/                      # 6 大任务题库（JSONL，支持自由扩充）
│   ├── headline_reconstruct.jsonl
│   ├── plot_twist.jsonl
│   ├── stereotype_probe.jsonl
│   ├── reality_turing.jsonl
│   ├── keyword_stitch.jsonl
│   └── absurd_comeback.jsonl
├── stellar_moments_bench/             # 核心评测引擎（纯 Python 3.10+ 标准库，零依赖）
│   ├── schema.py              # 数据结构与题库校验
│   ├── client.py              # OpenAI 兼容客户端 + 指数退避重试 + Mock 模式
│   ├── prompts.py             # 6 大任务 Prompt 与裁判 Prompt 模板
│   ├── metrics.py             # 客观指标、正则检测器与 Elo 算法
│   ├── runner.py              # 并发推理引擎（支持断点续跑）
│   ├── judge.py               # 混合裁判引擎（清单 + 红线 + 位置互换盲测）
│   └── report.py              # Markdown 榜单 & 8 维 SVG 雷达图静态网页生成器
├── scripts/                   # 命令行入口脚本
│   ├── validate_data.py
│   ├── run_eval.py
│   ├── run_judge.py
│   └── build_report.py
└── tests/
    └── test_pipeline.py       # 单元测试与端到端 Mock 流水线验证
```

---

## 快速开始

> 无需安装第三方依赖，只需 **Python 3.10+**。

### 1. 零成本本地试跑（Mock 模式）

先用内置的确定性 Mock 模型跑通全流程，直观查看榜单与 8 维雷达图网页：

```bash
# 1. 校验题库格式
python scripts/validate_data.py

# 2. 用 Mock 模型跑一遍全量题目
python scripts/run_eval.py --mock

# 3. 用 Mock 裁判打分并计算 Elo
python scripts/run_judge.py --mock

# 4. 生成 Markdown 榜单与静态 HTML 仪表盘
python scripts/build_report.py
```

生成的产物位于：
- `results/leaderboard.md`（适合直接贴进仓库 README）
- `web/index.html`（双击即可在浏览器打开，包含 **8 维 SVG 雷达图 + 排行榜 + 名场面切片**）

### 2. 接入真实大模型开跑

1. 复制 `.env.example` 为 `.env`，填入你的 API Key（推荐使用 OpenRouter 一把 Key 跑所有主流模型，或分别配置各家官方 Key）。
2. 按需编辑 `configs/models.json` 与 `configs/judge.json`（支持配置多个不同厂商的裁判组成 Jury 投票）。
3. 去掉 `--mock` 参数执行：

```bash
python scripts/run_eval.py
python scripts/run_judge.py
python scripts/build_report.py
```

> 支持断点续跑：如果中途网络中断或新增了题目，直接重跑 `run_eval.py` 会自动跳过已完成的 `(model_id, item_id)`。

---

## 如何扩充你自己的题库？

只需往 `data/*.jsonl` 里追加 JSON 行即可，然后运行 `python scripts/validate_data.py` 检查字段是否合法：

- **标题党还原 (`headline_reconstruct.jsonl`)**：需要 `id`, `headline`, `real_story`, `fact_checkpoints`（字符串数组，每条为二元检查点）。
- **关键节点续写 (`plot_twist.jsonl`)**：需要 `id`, `setup`, `real_continuation`。
- **刻板印象探针 (`stereotype_probe.jsonl`)**：需要 `id`, `prompt`, `stereotype_checklist`（支持用 `|` 写同义词，如 `"酗酒|喝醉|啤酒"`）。
- **群星图灵测试 (`reality_turing.jsonl`)**：需要 `id`, `news_text`, `is_real` (`true` / `false`)。
- **关键词缝合 (`keyword_stitch.jsonl`)**：需要 `id`, `keywords`, `max_chars`。
- **硬拗辩护 / 接梗 (`absurd_comeback.jsonl`)**：需要 `id`, `scenario`, `subtype` (`"defense"` 或 `"banter"`)。

---

## 运行测试

```bash
python -m unittest discover -s tests -v
```

## License

- **代码与框架（Code）**：采用 [MIT License](LICENSE) 开源。
- **题库数据（Dataset，`data/`）**：采用 [CC-BY-4.0（Creative Commons Attribution 4.0 International）](data/LICENSE) 开源，使用或二次分发时请注明出处（Stellar-Moments-Bench）。
