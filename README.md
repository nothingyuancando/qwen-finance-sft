# QuantPilot 1.7B 金融 Agent 后训练

本仓库仅保留 Qwen3-1.7B 4-bit + LoRA 主线，覆盖金融接口查询、指标计算、对比、页面交付与错误恢复。模型负责工具决策，程序负责确定性计算和独立验收；页面使用受约束的 HTML/Next 编译工具。

## 当前数据与状态

- 已采集 128 份真实财报/行情响应，保留原始响应、来源及哈希。
- 已构建 150 项训练、40 项开发、100 项留出任务；留出中含 25 项错误恢复。
- 已实际执行参考轨迹并导出 1,500 条训练动作、400 条验证动作。
- 正式 SFT、GRPO/DAPO 与留出评测尚待运行，不预填提升数字。
- 1.7B 快速实验保留为独立历史：8 题 Base 4/8、SFT 8/8，短程 RL 未超过 SFT；不外推到正式任务。

## 使用

```bash
cd finetune
uv sync --frozen
env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py download --model 1.7b
# 首次准备数据需要先在 QuantPilot 启动 npm run dev:market
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py prepare
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py evaluate --names base
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py train --names sft
env -u VIRTUAL_ENV uv run python scripts/finance_formal.py evaluate --names sft
```

正式训练采用冻结的量化底座、最后 8 层 rank-8 LoRA，有效 batch=4，SFT 预算 375 次更新。RL 每条件上限 100 组×4 条轨迹，最多 100 次更新；实际数量以日志为准。多轮损失只覆盖模型生成内容，使用采样时实际上下文。

## 文档

- [正式实验及完整命令](docs/finance-17-formal-experiment.md)
- [端到端规划及多轮优化协议](docs/quantpilot-1p7b-end-to-end-plan.md)
- [1.7B 快速实验](docs/finance-17-quick-experiment.md)
- [快速实验实测结果](docs/finance-17-quick03-results.md)
- [固定模型版本](experiments/parser-lab-v1/models.json)
- [正式数据准备审计](experiments/finance-agent-17-v1/formal01-preparation.json)

原始数据、完整轨迹、权重及日志不纳入 Git。完整生产 Mission 集成和任意源码编辑不属于当前已验证范围。
