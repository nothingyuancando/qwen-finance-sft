# 1.7B 正式金融交互实验

本版提供数据、执行环境、训练配置和实测报告程序。**数据准备已经完成；正式模型训练、400 条在线轨迹和提升指标尚未完成。** 不预填 42%→64%、32%→56% 或调用减少 16.9%。旧的 8 题 quick-03 实验保留为历史结果。

## 已准备的数据

2026-12-03 从本地 QuantPilot 市场服务实际采集 128 个响应：32 个证券的财报（Eastmoney）和三个行情窗口（Tencent，共 96 份）。保留原始响应、请求、采集时间、SHA-256、质量警告和来源收据。市场查询截止日为 2026-12-02，另外两个窗口向前移动 35、70 天，使用 20/30/40 个收盘价。财报使用采集时返回版本，**不声称历史 PIT 可得性**。

| 划分 | 完整任务 | 独立证券 | 含预置错误 | SFT 动作 |
|---|---:|---:|---:|---:|
| 训练 | 150 | 16 | 38 | 1,500 |
| 开发/验证 | 40 | 6 | 10 | 400 |
| 留出验收 | 100 | 10 | 25 | 不导出训练标签 |

证券集合互不重叠，同一完整任务的动作不跨集合。五类财务指标（净利率、毛利率、ROE、收入同比、净利同比）与四类行情指标（收益率、均价、回撤、末价）组合，使用 cards/table 两种页面布局。训练、开发和验收仍共享工具及编译器，不能称为“全新工具或任意页面结构迁移”。这些是规则生成的业务任务和程序参考动作，经工具执行验证；不是 150 位真实用户的请求，也不是人工专家逐条标注。

每项参考任务包含十次必要操作：两只证券分别取财报和行情（4 次）、分别分析（2 次）、比较、生成页面、验证、提交。150×10=1,500 条训练动作，没有用重复读取凑数。历史 760 条训练及 84 条验证页面动作保持独立，没有把 84 条验证改称训练数据。本版从原始 1.7B 底座重新训练。

参考轨迹 190 项全部经过真实 QuantPilot API 工具校验、独立公式及产物合约检查；参考数据导出阶段不逐项运行 Next。训练和模型评测阶段对候选执行真实 Next 构建，按相同候选内容和依赖锁缓存结果。已用无模型的环境集成测试验证 Next 构建。

1,900 条动作全部通过实际 1.7B tokenizer 长度及非思考模式前缀检查：训练最长 3,480 tokens、验证最长 3,527 tokens，无截断。数据、配置和源码继续变化时，旧协议会拒绝执行；应准备新版本，不能覆盖旧评测。

## 实际实现范围

同一 Qwen3-1.7B 选择接口、填写参数、处理工具反馈、指定比较和页面内容、验证及提交。使用 QuantPilot 生产 `quant_api_get` 和工具执行器，传输层回放捕获的真实响应；计算、比较和 HTML/Next 编译器为本仓库新增的受约束工具。

这是可执行的多轮金融工具环境，**不是已经部署到 QuantPilot Mission 的完整生产引擎，也不是模型任意编写 TSX/CSS 的评测**。金融数据只读是工具权限保证，破坏率为零不能单独证明模型学会了保护数据。没有额外 LLM 教师、评审或更大模型兜底。

## 固定训练与比较规则

- 底座固定 `mlx-community/Qwen3-1.7B-4bit`，revision `3b1b1768f8f8cf8351c712464f906e86c2b8269e`；本地权重、配置和下载来源均校验，不接受 8B 替换。
- SFT：最后 8 层、rank=8、scale=16、dropout=0.05、学习率 1e-5；batch=1、累积 4，有效 batch=4；1,500 次微批对应 **375 次优化器更新**。提示词屏蔽、梯度检查点，完整验证集记录 loss。序列上限 8,192 是保护上限，当前样本实际最长约 3,500，不等于全程训练 8,192 长度。
- 继续 SFT：从对应 seed 的同一 SFT 检查点出发，增加 100 次更新。使用与 RL 相同前 100 项训练任务的参考动作集合，但不声称 Token/FLOP 严格匹配。
- RL：每组同一任务 4 条轨迹；100 个原始组即 **每条件 400 条**，两组一批、策略复用两轮，最多 100 次更新。动态采样丢弃同分组后只能在相同 100 个原始组内继续采样，不补额外预算；不足一批的尾组按实际样本归一化。实际更新可以少于 100，零更新会标记回退到未变的 SFT 权重。
- LR=1e-6、KL=0.02、裁剪下界=0.2；Clip-Higher 上界=0.28。每轨迹最多 16 轮、32 次工具调用、累计生成 4,096 tokens、每轮最多生成 384 tokens；首个候选加最多三次修复。每轮提示词来自实际目录上下文，不重构一条不同的长历史。
- 原始 GRPO 对每条轨迹生成 Token 求平均再平均轨迹；Token-loss 对当前有效批全部生成 Token 求平均。用户输入、系统、工具 Schema 和工具观察不计算策略损失。`rollouts.jsonl` 保留所有采样；`policy-replay.jsonl` 保留参与更新的实际 prompt/completion IDs、mask、old/reference logprob、context hash 和策略版本。Old Policy 在整个采样批内冻结，Reference 固定为起始 SFT，Current 负责更新。
- 成功奖励 `1-alpha*min(E,3)`，安全但未完成为 0，受保护数据被改为 -1。E 是模型造成的无效调用/输出错误，预置错误不计入。采集/构建基础设施错误使运行中止并保留现场，不计模型失败。缺数据保留 null；不把合法缺失当作零值。该标量奖励不保证总体成功率数学上优先，应同时观察成功率及效率。
- 奖励系数对照 alpha=0/0.02/0.10；没有额外进度奖励。全成功组做奖励标准差归一化后，惩罚系数可能被抵消，出现相同效果也需如实报告。
- 方法：Base、SFT、继续 SFT、GRPO、四个单项改动、完整组合；完整组合是业务场景下的 DAPO 机制适配，保留 KL，不声称逐项复现原论文训练配方。
- 公平预算为**固定原始轨迹数**，不是假装实际生成 Token 相同。各条件报告实际 Token、更新次数和耗时。若要严格固定 Token，需要另开协议，不混用本版结论。
- RL 开始前门槛：对应 SFT 在开发集至少通过 8/40，覆盖至少三个指标组合族。未达标会中止，先查开发失败；不得用验收集调参。环境、mask、logprob 和梯度计算的单元测试须先通过。是否存在有效奖励方差及真实更新从采样日志检查，不预设已经满足。

## 执行命令

以下命令全部在 `finetune` 目录运行。训练和评测由使用者执行，准备阶段不会载入模型权重训练。

```bash
cd /Users/tsaiyuan/Desktop/projects/qwen-agent-project/finetune
```

本机正式数据已在 `outputs/finance-17-formal-01/data/`。换机器复现时先在另一个终端启动 QuantPilot 市场服务，再下载固定底座并准备：

```bash
# 另一个终端：cd /Users/tsaiyuan/Desktop/projects/QuantPilot && npm run dev:market
env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py download --model 1.7b
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py prepare \
  --run outputs/finance-17-formal-01 --end 2026-12-02
```

数据准备可保留成功捕获后重试，接口失败不造数据替代。`prepare` 在已有完整协议时只校验并打印统计。后续训练和评测使用本地快照，无需继续访问行情网络；QuantPilot 本地依赖必须保留。

**先测本机速度/内存（仅两个更新，不计正式成绩）：**

```bash
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py profile \
  --run outputs/finance-17-formal-01
```

`profile-*/summary.json` 记录耗时和 MLX 峰值分配。它只能估算 SFT；多轮 RL 还含在线生成、old/ref logprob、反向传播和构建，不能按 SFT 时间直接估算。

**完整预声明实验：主 seed 的五组对照、四项消融、三种奖励系数，以及关键四种训练条件的三个 seed：**

```bash
set -o pipefail
caffeinate -i env -u VIRTUAL_ENV uv run python -u scripts/finance_formal.py all \
  --run outputs/finance-17-formal-01 \
  --seeds 42 123 2026 --ablations --reward-grid \
  2>&1 | tee outputs/finance-17-formal-01/run.log
```

按顺序执行 Base 开发评测 → 各条件训练/开发评测 → 冻结检查点与验收集 → 100 项留出评测 → 报告。开发门槛不通过时停止，不自动降低门槛。训练不会在后台悄悄改成 8B。

完整命令包含 12 个 RL 条件运行、共 4,800 条训练采样轨迹，以及 19 组×100 项留出评测，**不是 15 分钟快版，可能需要多天**。不能保证某台机器的耗时或一定正提升。可以中断后执行同一命令：完成的阶段按权重身份跳过，已完成评测题目可恢复；中断的训练会归档，从对应初始检查点重跑该条件，**不声称恢复优化器状态**。`tee` 仅写日志，不用于进程恢复。

如果预算只允许主 seed 五组，第一次就选择下列命令：

```bash
caffeinate -i env -u VIRTUAL_ENV uv run python -u scripts/finance_formal.py all \
  --run outputs/finance-17-formal-01 --seeds 42
```

该模式每个 RL 条件仍为 400 条原始轨迹，但没有四项消融、奖励系数和多 seed 证据。**两种 `all` 命令二选一**；验收冻结后不能在同一运行里追加条件或换 seed 再挑结果。需扩展时新建数据/协议版本，不能把见过的验收题再当新留出题。

也可分阶段运行，暂时只看开发结果而不打开验收集：

```bash
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py evaluate --names base
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py train --names sft
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py evaluate --names sft
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py train --names continued grpo dapo
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py evaluate --names continued grpo dapo
```

这些开发步骤结束后仍可选择上述一种 `all` 命令，已完成条件不会重训。若独立运行 freeze/evaluate，请明确同一批候选：

```bash
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py freeze \
  --seeds 42 --names sft continued grpo dapo
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py evaluate \
  --split acceptance --names base sft continued grpo dapo
```

手动 freeze 与 `all` 的验收声明独立使用，不混用；任何冻结文件都应保留。

## 获取实测结果

```bash
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py report \
  --run outputs/finance-17-formal-01
```

输出 `report.md`、`report.json`：

- 完整任务成功数/100、成功率；预置故障恢复成功数/25、恢复率（25 是 100 的子集，不另加成 125）。
- 分项验收通过率、模型工具错误率、可解析输出率；后者只是输出可解析，不等于参数或业务正确。
- Base→SFT、SFT→GRPO、继续 SFT→GRPO、GRPO→各机制的逐题修复/回退数和百分点变化。
- 两边共同成功的相同题目上的调用次数变化；另报成功题均值、全题均值、包括失败成本的每个成功任务总调用。若共同成功为空，结果为 N/A，不写成本降低。
- 每条件实际轨迹、有效更新、同分组比例、熵/KL/梯度/裁剪轨迹、实际采样 Token、耗时和峰值内存；三个 seed 的成功率均值/样本标准差，不挑最佳 seed。

SFT 吞吐是原生 MLX 统计的监督 completion tokens/s；RL 吞吐是采样 tokens/含更新的总墙钟时间，两者定义不同。MLX 峰值仅是 MLX 分配，不是整个机器或 Next 子进程的峰值。构建缓存命中与冷构建会改变耗时，因此调用/Token 成本比单次墙钟更适合主比较。

小体积准备审计见 `experiments/finance-agent-17-v1/formal01-preparation.json`；原始源、参考轨迹、模型权重及大型产物只在忽略的 outputs 下保存。正式成绩只能填写实际完成报告中的数值。
