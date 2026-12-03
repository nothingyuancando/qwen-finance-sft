# QuantPilot 小模型后训练

面向 QuantPilot 金融需求解析的 **SFT、GRPO 与 DAPO 机制消融**。将中文请求转换为工具参数，重点区分具体证券与股票池、显式时间与无时间、分析类型与交付形式，并学习根据真实参数校验反馈修正调用。

在 Apple Silicon / 24GB 统一内存上，使用 **Qwen3-0.6B 做快速迭代，Qwen3-1.7B 做主实验**；4-bit 底座配合 LoRA。SFT 基于 MLX-LM，强化学习采样、优势、策略目标与诊断使用原生 MLX 实现。

**当前状态：代码、数据和接口检查已准备；小模型训练与效果实验尚未运行。** 不预填吞吐、耗时或提升分数。历史 8B 模型、工具执行实验及失败结果保留，和新主线分别统计。

## 实验设计

| 阶段 | 对照 | 回答的问题 |
|---|---|---|
| 容量检查 | 微批 1/2/4、完整上下文 2048 上限 | 本机能否承载，实际内存和吞吐如何 |
| SFT 层数 | 最后 4 层 / 最后 8 层 / 全 28 层，rank 8 | 增加可训练层是否改善业务表现 |
| SFT rank | 最后 8 层，rank 8 / 16 | 增加适配容量的收益与成本 |
| RL 消融 | GRPO / 单项 Clip-Higher、Dynamic Sampling、Token-level Loss、Overlong / 组合 | 各机制是否改善采样效率、长度偏差及任务正确率 |
| 最终对照 | 底座 / SFT / 继续 SFT / 选定 RL 候选 | 收益是否来自奖励优化；是否出现回退 |

固定模型版本、数据、提示词与运行预算。先跑 0.6B 的 SFT、GRPO 和组合条件；确认实现与奖励有效后，再开展 1.7B 的完整消融。各 RL 条件保留相同 KL 约束，属于 DAPO 机制的业务适配，非原论文大规模训练配方的原样复现。

## 数据与验证

现有合成金融需求整理为 **1776 条训练动作、408 条验证动作**，其中包含 64/16 条参数错误恢复上下文；64 题开发子集用于快速迭代，另编 50 题验收。恢复样本是原请求的变体，不是新增用户请求。原模板 family 按训练/验证隔离，数据清单保留来源、去重统计、提示词和文件 SHA。

每个标签经过 QuantPilot 当前真实纯解析函数校验，错误恢复反馈也来自该函数。SFT 只监督正确动作，RL 只对模型生成 token 优化；输入与工具反馈不计算损失。训练和推理统一关闭 thinking，并检查前缀与长度，超长直接报错。

评测报告完整语义正确率、字段准确率、标的 micro-F1、分析类型 macro-F1、格式、错误放行、恢复和截断情况；随机采样另报 pass@k。训练记录熵、KL、组内零方差、裁剪比例、梯度、输出长度、实际更新数、时间及 MLX 峰值内存。最终验收须先冻结候选权重和采样预算。

这里衡量的是需求解析，尚不覆盖证券身份解析、行情获取及完整研究交付。新验收由同一作者编写且包含成对题，不作为独立生产基准。RL 使用规则与执行奖励，未使用人工偏好或奖励模型，不称为 RLHF。

## 开始运行

完整分阶段命令见 **[实验指南](docs/parser-lab.md)**。训练不会由准备或生成配置命令自动启动。

金融页面多步工具执行另有[统一评测入口](docs/agentic-benchmark.md)，统计50项任务的通过率、预置错误恢复率和工具调用成本。该入口与需求解析分开；小模型工具执行的四组训练检查点尚未生成，不能把解析适配器的成绩当作页面编辑能力。

```bash
cd finetune
uv sync --frozen
env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py download --model 0.6b
```

本机数据已经准备好；新克隆按指南重建数据。然后先执行两次更新的容量检查，再启动 SFT：

```bash
env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py profile \
  --model 0.6b --batch-size 2 --max-seq-length 2048 \
  --output outputs/parser-lab/profiles/06-b2-01

env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py plan \
  --model 0.6b --batch-size 2 --updates 32 \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --output outputs/parser-lab/06-plan-01

env -u VIRTUAL_ENV uv run python -u scripts/parser_lab_cli.py sft \
  --config outputs/parser-lab/06-plan-01/sft-l8-r8.yaml
```

模型版本位于 [models.json](experiments/parser-lab-v1/models.json)，准备检查位于 [experiments/parser-lab-v1](experiments/parser-lab-v1)。权重、完整生成数据、凭据与原始运行日志不纳入 Git。

## 历史实验

- [原 8B 项目概览](docs/historical-project-overview.md)：历史解析与工具执行结果。
- [8B 修正版 SFT 报告](docs/execution-v3p1-evaluation.md)：12 题同类任务 0/12 → 9/12，16 题开发回归 5/16 → 11/16；属于开发成绩。
- [工具执行 GRPO 原型](docs/quantpilot-grpo.md)：早期真实执行奖励与局部更新记录，尚无提升结论。
- [工具执行演示](demo/execution/index.html)及[复现指南](docs/reproduce-execution.md)。

旧分数使用不同任务或提示词，不能用于宣称小模型与 8B 的同条件优劣。历史权重与评测摘要均不覆盖。
