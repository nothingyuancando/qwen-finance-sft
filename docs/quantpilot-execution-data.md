# QuantPilot 执行轨迹种子数据（2026-12-02）

本轮完成了生产 PI 引擎和 typed tools 的隔离执行采集，获得可直接交给 MLX 的 SFT 数据。尚未训练执行能力 adapter，也没有证据证明这些数据能降低完整研究任务的失败率。

## 实际运行范围

采集器直接导入本地 QuantPilot 的 `PiAgentRunEngine`、`buildQuantPilotSystemPrompt`、`apply_dashboard_spec`、`query_text_file`、`semantic_edit`、`submit_result`。没有复制工具实现，也没有用预制成功回包替代执行。每个任务有独立目录；使用本地提交回调，共享只读用途的 node_modules 软链接。这是文件目录隔离，不是安全沙箱。

金融输入来自 QuantPilot 单元测试中的纯 fixture 构造函数，为合成数据；不是接口采集的真实行情。正确动作由确定性专家策略编写，然后实际执行，不是另一个大模型采样出的回答，也不是线上用户日志。专家的 SHA 来自真实工具读取结果。

| 场景 | 实际流程 | 标签 |
|---|---|---|
| 标准交付 | 冻结股票筛选合同 → 编译真实 Next 页面 → 提交候选 | 编译、候选提交 |
| 编辑恢复 | 注入过期 SHA → 生产工具拒绝 → 读取真实 SHA → CSS 修改 → 提交 | 读取、成功修改、候选提交 |
| Schema 修复 | 注入非法 kind 枚举 → 引擎 Schema 拒绝 → 修正参数并执行 → 提交 | 读取、成功修改、候选提交 |
| 正常提交 | 读取 → 修改指定背景色 → 提交候选 | 读取、成功修改、候选提交 |

Schema 场景目前只覆盖工具参数枚举约束，不涵盖金融结论、数据 Schema 或报表内容修复。恢复任务的首个错误由测试器注入，不是模型自然犯错；两种被测模型在相同错误上下文中恢复。

通过条件：引擎完成、真实终止工具成功、目标修改生效、金融 JSON 哈希不变、源码和 CSS 语法通过，以及实际 `next build --webpack`（含 TypeScript 检查）成功。编辑任务还检查原页面内容不变。`submit_result` 只提交候选，不表示产品验收通过。

没有覆盖 Mission 完整验收、生产鉴权/网络/市场数据、浏览器视觉验证、ModelPort 联调或完整研究任务。这里的“完整任务”指表中有终点验证的有限任务。

## 数据与证据

- 数据：`datasets/processed/quantpilot-execution-v1-executed/{train,valid}.jsonl`。
- 人工审核：同目录 `审核清单.md`，逐条列出正确动作、原因、真实调用 ID。
- 原始证据：`finetune/outputs/execution-teacher-03/<episode>/`，包含完整 `boundaries.jsonl`、`result.json`、`validation.json`、`sft.jsonl`、工作区和 `workspace/build.log`。
- 模型留出任务：`finetune/outputs/execution-base-02/` 和 `execution-adapter-02/`。
- 可入 Git 的小体积摘要：[experiments/quantpilot-execution-v1](../experiments/quantpilot-execution-v1)。原始消息、训练文件和权重仍在忽略目录。

12/12 专家任务通过，8 个训练任务导出 22 条动作，4 个验证任务导出 11 条动作。每条 858–2157 token，无截断、无拒收。33 条均经过 MLX `ChatDataset(mask_prompt=True)` 检查，最后监督部分为 22–116 token。

每条包含完整系统/用户输入、完整工具 Schema、历史工具调用及回包。导出器重新匹配原始请求、模型动作事件、真实工具调用 ID 和成功回包，并验证标签 Schema。注入错误不作为目标；失败动作仅留在恢复上下文，必须使用 `mask_prompt: true`，否则会误训练历史错误。

训练/验证无完全相同的输入记录，按任务实例分割。但它们共享同一脚手架、四种工具流程和高度相似的任务表达，差别主要是实例编号及颜色。这是一批执行链路种子，不能视为独立业务分布测试；不宜重复大量训练。

## 完整任务对比

底座与既有 **parser v2 short64** adapter 使用相同四个留出实例、相同输入/工具 Schema，温度为 0。每次均实际调用模型、执行工具并检查产物；这些任务没有加入本轮 SFT。

| 模型 | 通过任务 | 任务失败率 |
|---|---:|---:|
| Qwen3-8B-4bit 底座 | 4/4 | 0% |
| 既有 parser v2 short64 LoRA | 4/4 | 0% |

两者均通过，当前测试存在明显天花板，不能得出 parser LoRA 提升执行能力的结论，也不能把结果归功于尚未训练的新执行数据。只有 4 题，无法估计生产失败率。这四题之后可用于开发回归；下一版正式验收应另建未查看、未调参的新任务。

试运行曾因 CSS 字符串匹配误判等价排版，现已采用 CSS AST 检查最终 body 背景声明；另发现数字 replacement 会被引擎转成字符串，不能代表 Schema 拒绝，因此改为非法枚举并重新采集。本文只采用 teacher-03 / base-02 / adapter-02，不使用前期试运行数据。真实 Schema 错误由下一轮完整请求中的工具回包证明：`Validation failed for tool "semantic_edit"` / `kind: must be equal to one of the allowed values`。这些是采集器与评分修正，不是模型进步。

## 复现采集与导出

从 QuantPilot 目录执行，输出目录必须尚不存在：

```bash
cd /Users/tsaiyuan/Desktop/projects/QuantPilot
node --import tsx ../qwen-agent-project/finetune/scripts/collect_execution_episodes.mts \
  "$PWD" ../qwen-agent-project/finetune/outputs/execution-teacher-04 teacher 12

cd ../qwen-agent-project/finetune
uv run python scripts/export_execution_sft.py \
  --episodes outputs/execution-teacher-04 \
  --output data/processed/quantpilot-execution-v1-executed-04 \
  --max-tokens 3072
```

上述复采数据应有自己的报告和哈希，不覆盖本次已审核证据。

## 检查后短程训练

当前未执行以下训练。配置使用新 adapter 路径，从底座开始，不续训解析 adapter。16 个微批、累计 4 个微批更新一次，即 **4 次参数更新**，仅用于验证执行 SFT 的训练链路。

```bash
cd /Users/tsaiyuan/Desktop/projects/qwen-agent-project/finetune
mkdir -p outputs/logs
set -o pipefail
uv run mlx_lm.lora --config configs/quantpilot-execution-v1-smoke.yaml \
  2>&1 | tee outputs/logs/quantpilot-execution-v1-smoke.log
```

要评测某个执行 adapter，先启动对应本地服务，再从另一个终端调用采集器的 `adapter` 模式。输出目录换成新目录：

```bash
# 终端一，finetune 目录
uv run mlx_lm.server --model models/Qwen3-8B-4bit \
  --adapter-path outputs/adapters/qwen3-8b-quantpilot-execution-v1-smoke \
  --host 127.0.0.1 --port 18089 \
  --chat-template-args '{"enable_thinking":false}'

# 终端二
cd /Users/tsaiyuan/Desktop/projects/QuantPilot
node --import tsx ../qwen-agent-project/finetune/scripts/collect_execution_episodes.mts \
  "$PWD" ../qwen-agent-project/finetune/outputs/execution-smoke-regression-01 adapter 4
```

`adapter` 模式向 MLX 请求 `default_model`，保留服务启动时的 adapter；`base` 模式请求裸底座路径。运行后读取 `summary.json` 的任务失败率和每题证据，不用工具调用文本相似度代替完成率。上述四题已公开，只作为回归测试。

下一步应先审核这些种子，再扩充自然发生的失败：多文件编辑、不同页面结构、工具返回空值、数据不足时停止、合同约束冲突和构建失败恢复；每类都需要实际执行和独立验收。扩大这种覆盖比复制背景色模板更重要。
