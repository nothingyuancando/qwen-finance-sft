# 金融页面任务统一对照评测

> 页面局部评测入口。当前全程1.7B的金融任务设计见[端到端规划](quantpilot-1p7b-end-to-end-plan.md)。本页已有8B命令仅作历史参考，不是当前主线推荐步骤；50题页面成绩不能替代完整金融任务验收。

## 当前能运行到哪一步

`agentic_benchmark.py` 是评测入口，不训练模型。当前有历史8B工具SFT和一次更新的GRPO权重；0.6B/1.7B的工具执行SFT、继续SFT、GRPO、DAPO四组权重尚不存在。`parser_lab` 训练的需求解析适配器不能冒充页面工具执行适配器，RL配置也不能直接拿来生成工具DAPO检查点。

现在可以准备任务，或评测已有8B两组；四组命令须等同一小模型的真实工具执行检查点生成后执行。历史一次更新的GRPO无效果改善结论，不推荐优先重跑昂贵的8B验收。

## 任务和口径

- 50项合成产物任务，沿用 `make_posttraining_v4` 的验收结构模板，覆盖表格、列表、details、figure等结构，含CSS、标题、媒体查询、跨组件编辑、只读提交。不是全新的模板族，也不是独立人工基准。
- 25项普通任务从用户请求开始，不预置正确读取；25项恢复任务先真实读取CSS，并执行一次不含目标答案的错误编辑，得到实际错误反馈。包括缺selector、选择器不存在及版本摘要不一致。最后一种使用错误摘要，不模拟真实并发编辑。
- 以真实工具执行器运行自定义有界模型循环，最终检查源码/CSS合约、要求的读取、财务JSON、文件保护、提交、Next构建和静态HTML。不是完整 `PiAgentRunEngine`、金融研究或视觉验收。
- 任务成功率 = 全部交付检查通过数 / 50；预置错误恢复成功率 = 恢复任务最终通过数 / 25。它不等于“模型自己制造错误后修好的比例”。
- 工具调用含模型实际尝试的读取、编辑、失败调用和提交；不含环境预置调用。不产生调用的无效文本另记终止原因。成功任务无一通过时，平均调用为null，不伪填0。
- `mean_calls_success` 按各模型各自成功任务统计；`mean_calls_common_success` 只统计所有候选均通过的共同任务。效率改善优先采用后者，避免任务难度不同造成假改善。
- 财务破坏率单独统计冻结财务JSON的变化；源码中的财务内容另外受完整AST合约保护，不能把该单项指标说成全部金融数据安全能力。
- 各组冻结相同的贪心解码、回合、输出Token、调用数和上下文上限。实际Token可以不同。评测相同上限不证明RL训练采样预算相同；训练预算需由训练日志单独核对。

每个候选固定权重SHA、基座SHA、任务、工具源代码和预算。完成验收写一次性收据，不按验收结果继续选择检查点；需要调参时将这套题降级为开发集，另做最终验收。

## 先准备，不加载模型

从 `finetune/` 运行，各目录要求不存在：

```bash
cd /Users/tsaiyuan/Desktop/projects/qwen-agent-project/finetune

env -u VIRTUAL_ENV uv run python scripts/agentic_benchmark.py prepare \
  --output data/processed/agentic-benchmark-v2
```

## 小模型四组命令（检查点就绪后）

以下四个变量必须指向真实的**同一基座、工具执行任务**适配器目录，目录均须有 `adapter_config.json` 和 `adapters.safetensors`。不是现在已经存在的路径，不能直接原样复制占位值：

```bash
EXEC_SFT='/实际的工具执行SFT检查点目录'
EXEC_CONTINUED='/实际的继续SFT检查点目录'
EXEC_GRPO='/实际的工具执行GRPO检查点目录'
EXEC_DAPO='/实际的完整组合检查点目录'

env -u VIRTUAL_ENV uv run python scripts/agentic_benchmark.py freeze \
  --model models/Qwen3-1.7B-4bit \
  --tasks data/processed/agentic-benchmark-v2/acceptance.json \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --candidate "sft=$EXEC_SFT" \
  --candidate "continued_sft=$EXEC_CONTINUED" \
  --candidate "grpo=$EXEC_GRPO" \
  --candidate "dapo=$EXEC_DAPO" \
  --max-turns 8 --max-new-tokens 512 --max-output-tokens 4096 \
  --max-calls 16 --max-seq-length 8192 \
  --output outputs/agentic-benchmark/17-final-freeze-01.json

# 顺序执行，一次只加载一个模型。任一组失败即停止。
for candidate in sft continued_sft grpo dapo; do
  env -u VIRTUAL_ENV uv run python -u scripts/agentic_benchmark.py evaluate \
    --freeze outputs/agentic-benchmark/17-final-freeze-01.json \
    --name "$candidate" \
    --output "outputs/agentic-benchmark/17-${candidate}-01" || break
done

env -u VIRTUAL_ENV uv run python scripts/agentic_benchmark.py compare \
  --runs outputs/agentic-benchmark/17-sft-01 \
         outputs/agentic-benchmark/17-continued_sft-01 \
         outputs/agentic-benchmark/17-grpo-01 \
         outputs/agentic-benchmark/17-dapo-01 \
  --output outputs/agentic-benchmark/17-comparison-01
```

8192是评测上下文上限，不是已验证的本机训练容量。该循环最多200个episode；未做耗时实测。0.6B应建立自己的冻结文件和同基座四组权重，不与1.7B混为算法受控对照。

## 已有8B的两组对照（可选）

这组路径已存在，能评测同一套任务，但不是小模型四组消融，也不代表已有RL提升。不建议因路径齐全就启动大批8B实验。

```bash
env -u VIRTUAL_ENV uv run python scripts/agentic_benchmark.py freeze \
  --model models/Qwen3-8B-4bit \
  --tasks data/processed/agentic-benchmark-v2/acceptance.json \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --candidate sft=outputs/adapters/qwen3-8b-execution-v3p1-grounded256 \
  --candidate grpo=outputs/grpo/quantpilot-v1-smoke-02/step-0001 \
  --output outputs/agentic-benchmark/8b-final-freeze-01.json

env -u VIRTUAL_ENV uv run python -u scripts/agentic_benchmark.py evaluate \
  --freeze outputs/agentic-benchmark/8b-final-freeze-01.json --name sft \
  --output outputs/agentic-benchmark/8b-sft-01

env -u VIRTUAL_ENV uv run python -u scripts/agentic_benchmark.py evaluate \
  --freeze outputs/agentic-benchmark/8b-final-freeze-01.json --name grpo \
  --output outputs/agentic-benchmark/8b-grpo-01

env -u VIRTUAL_ENV uv run python scripts/agentic_benchmark.py compare \
  --runs outputs/agentic-benchmark/8b-sft-01 outputs/agentic-benchmark/8b-grpo-01 \
  --output outputs/agentic-benchmark/8b-comparison-01
```

## 结果文件与指标

每组 `summary.json` 保留资源与全部任务结果；`episodes/` 保留工作区、工具记录、模型输出及验收。最终 `metrics.csv` 和 `comparison.json` 包含：

| 业务指标 | 字段 |
|---|---|
| Y项任务 | `tasks`，固定50 |
| 完整任务成功率 | `task_success_rate` ×100% |
| 预置错误恢复成功率 | `recovery_success_rate` ×100%，分母25 |
| 各自成功任务平均调用 | `mean_calls_success` |
| 同一批共同成功任务平均调用 | `mean_calls_common_success`，同时报告共同任务数 |
| 相对SFT新增通过 / 回退 | `fixed` / `regressed` |
| 成功率提升百分点 | `task_success_change_pp` / `recovery_success_change_pp` |

比较中的参考组是 `--runs` 第一组。若要强调完整组合相对GRPO的变化，可以另导出一份以GRPO为第一组的比较，不重新运行验收。只有实测支持时才写“提升”“减少”。
