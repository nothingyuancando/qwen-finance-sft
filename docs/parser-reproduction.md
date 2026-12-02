> 历史解析实验复现说明。执行后训练、迁移评测及当前状态以根目录 README 为准。

# Qwen 研究需求解析微调

面向 [QuantPilot](https://github.com/nothingyuancando/QuantPilot) 的中文研究需求解析实验。在 Apple Silicon 上使用 **MLX、4-bit Qwen3-8B 与 LoRA**，完成业务数据构建、短程训练、adapter 推理及同底座对比评测。

模型将中文需求转为 `emit_query_rewrite_semantics` 工具调用，抽取标的原文、时间范围、研究方向、输出意图和股票池范围。证券代码解析、行情取数和交付验收由业务平台完成。

## 实验结果

2026-12-01，Qwen3-8B 4-bit 底座与同底座 LoRA 的结果如下。生成参数固定为 temperature=0、关闭 thinking、max_tokens=1000。

| 数据划分 | 题数 | 底座严格匹配 | 微调后严格匹配 | 差值 |
|---|---:|---:|---:|---:|
| 合成验证集 | 320 | 139/320，43.44% | 283/320，88.44% | +45.00 个百分点 |
| 单独编写的合成留出题 | 24 | 6/24，25.00% | 15/24，62.50% | +37.50 个百分点 |

短程训练为64次微批、梯度累积4，即16次优化器更新，batch1时约使用训练集5%的样本量，并非64个epoch。可训练参数约485万，占模型约0.059%。

这些结果来自合成需求解析任务，不代表真实用户、完整Agent执行或金融分析能力。24题仍与训练共享工具Schema和部分标的；报告后已用于错误分析，后续调参应将其作为开发回归集。未验证8B优于4B；不同版本数据与提示不能直接横向归因。

见[实验报告](quantpilot-v2-short64-report.md)、[机器可读指标](../experiments/quantpilot-v2-short64/metrics.json)和[成功与失败样例](../experiments/quantpilot-v2-short64/examples.json)。

后续已增加[兼容性诊断、v3数据与本地解析链路验证](quantpilot-v3-preparation.md)：严格分数不变，标点及别名诊断为16/24；v3训练1712条，旧24题转回归，新编24题留出。当前adapter经真实MLX服务进入QuantPilot解析函数，6题均被应用，但仍有语义错误；这不是完整产品或端到端成功率。v3模型尚未正式训练。

下一轮按[预先制定的A/B对照计划](quantpilot-v3-trial-plan.md)执行：固定数据与学习率，比较64和256微批；提供分开运行的训练/评测脚本及逐题对照报告，不自动启动后续实验或读取新留出题。

## 环境

- Apple M4 Pro，24GB统一内存；Python 3.12，uv，MLX/Metal。
- 底座：[mlx-community/Qwen3-8B-4bit](https://huggingface.co/mlx-community/Qwen3-8B-4bit)，精确revision保存在[模型来源](../experiments/quantpilot-v2-short64/model-source.json)。
- 用 `uv sync --frozen` 安装锁定依赖，版本以 `finetune/uv.lock` 为准。
- 最长样本4微批容量检查：MLX峰值约7.38GB；完整验证集adapter推理峰值约6.16GB。前者不是64微批训练全程峰值，也不是系统总内存。

## 数据

v2包含训练1280、验证320、开发测试320、单独编写留出题24条。训练数据按表达族划分，独立组合标的、时间和输出要求，包含股票池与具体标的对照。数据为规则合成，不使用用户凭据或真实请求。

`messages + tools` 使用实际QuantPilot合同。生成器检查JSON Schema、原文证据、标的原文、重复问题和token长度。8B tokenizer测得2394–2546 tokens，训练上限3072。

仓库内提供[固定合同快照](../datasets/contracts/quantpilot-query-rewrite-v2.json)，可以不安装QuantPilot或Node.js重建原实验数据；快照源代码SHA与四个划分SHA见[数据清单](../experiments/quantpilot-v2-short64/data-manifest.json)。完整数据不提交Git，由脚本生成。

## 复现实验

以下命令均在 `finetune/` 执行。需要Apple Silicon Mac，下载模型约数GB；训练与评测不调用付费模型API。输出目录应为空，重跑使用新名称，避免混淆实验。

```bash
git clone https://github.com/nothingyuancando/qwen-finance-sft.git
cd qwen-finance-sft/finetune
uv sync --frozen
```

下载与原实验相同的底座版本：

```bash
uv run python - <<'PYMODEL'
import json
from huggingface_hub import snapshot_download
from pathlib import Path
source = json.loads(Path('../experiments/quantpilot-v2-short64/model-source.json').read_text())
snapshot_download(source['repository'], revision=source['revision'], local_dir='models/Qwen3-8B-4bit')
PYMODEL
```

使用固定业务快照生成v2数据：

```bash
uv run python scripts/prepare_quantpilot_business.py \
  --version v2 --tokenizer models/Qwen3-8B-4bit
```

先跑底座验证集：

```bash
uv run python scripts/evaluate_research.py \
  --model models/Qwen3-8B-4bit \
  --data data/processed/quantpilot-parser-v2/valid.jsonl \
  --max-tokens 1000 --output outputs/evals/v2-8b-base-01
```

复现64微批训练，从原始底座开始，不续训旧adapter：

```bash
mkdir -p outputs/logs
set -o pipefail
uv run mlx_lm.lora --config configs/quantpilot-parser-v2-8b.yaml \
  --iters 64 --val-batches 8 --steps-per-eval 32 --save-every 32 \
  --adapter-path outputs/adapters/qwen3-8b-quantpilot-v2-short64 \
  2>&1 | tee outputs/logs/quantpilot-v2-8b-short64.log
```

配置文件本身是192次迭代预算；上面的CLI覆盖为本报告的64次。完整实际参数保存在[训练配置](../experiments/quantpilot-v2-short64/training-config.json)。

比较底座与adapter，分别在子进程运行，避免两个模型同时驻留：

```bash
uv run python scripts/evaluate_research.py \
  --model models/Qwen3-8B-4bit \
  --data data/processed/quantpilot-parser-v2/valid.jsonl \
  --compare-adapter outputs/adapters/qwen3-8b-quantpilot-v2-short64 \
  --max-tokens 1000 --output outputs/evals/v2-8b-valid-compare-01
```

冻结方案后可将 `--data` 改为 `data/processed/quantpilot-parser-v2/holdout.jsonl`，并换一个输出目录。验证集compare共640次生成，留出题compare共48次生成。`--limit-per-source 2`只能检查链路，不能作为完整分数。

每轮输出 `summary.json`、逐题 `predictions.jsonl`；对比模式另写 `comparison.json`。评分要求恰好一次指定工具调用及完整Schema，除confidence外逐字段严格匹配。标点、证据边界与标的名称变体也可能判错，需结合逐题记录解释。

## 验证

```bash
uv run pytest tests -q
uv run ruff check scripts tests
```

可选的真实合同源码检查需要本机QuantPilot和其Node依赖：

```bash
node scripts/check_quantpilot_parser_contract.cjs /path/to/QuantPilot \
  data/processed/quantpilot-parser-v2/holdout.jsonl outputs/evals/contract-check-01.json
```

该检查执行源码提取的生产适配器与fixture provider事件，不是线上HTTP、证券解析服务或真实模型端到端测试。

## 目录与发布范围

| 路径 | 内容 |
|---|---|
| `finetune/scripts/` | 数据构建、下载、推理、评分与容量检查 |
| `finetune/configs/` | 4B/8B与历史实验配置 |
| `finetune/tests/` | 数据与评分逻辑测试 |
| `datasets/contracts/` | 可公开、固定版本的业务合同快照 |
| `experiments/` | 小体积指标、配置、数据哈希与案例 |
| `docs/` | 实验报告、环境与历史试验说明 |
| `workbench/` | 早期金融任务展示界面，独立于需求解析评测 |

模型权重、adapter、完整生成数据、原始语料、完整运行输出与凭据均不提交。`finetune/data`和`finetune/models`是指向根目录共享资源的相对软链接。

此前的ToolACE/ConvFinQA试验与金融数据准备保留为历史实验，见[数据说明](../datasets/README.md)、[首轮研究SFT](research-sft.md)和[退化恢复记录](recovery-v2.md)。旧文档中的当时进度不代表本轮状态。原模型与各公开数据遵循各自许可和访问条件。

新增[QuantPilot 执行轨迹采集与评测](quantpilot-execution-data.md)：生产 PI 引擎和工具在独立目录实际执行，12 条专家轨迹通过工具结果与 Next 构建检查，生成 22 条训练动作和 11 条验证动作。财务数据是合成 fixture，动作由确定性专家策略提供。底座与既有解析 LoRA 在 4 个有限留出任务上均通过，尚无执行微调收益证据。

ModelPort实际网关联调、生产 Mission 完整验收与真实研究任务失败率评测仍待完成。

[执行数据 v2](quantpilot-execution-v2.md)进一步采集条件化样式、多文件编辑和工具错误恢复。已完成执行 LoRA step256 的模型实测：开发任务从 1/6 提升至 5/6，固定的12个合成留出任务从0/12提升至8/12；不将专家轨迹通过率计为模型收益。见[实验报告与剩余失败](quantpilot-execution-step256-report.md)。

[扩充版数据](quantpilot-execution-v2-expansion.md)新增 96 个真实工具执行并构建验证通过的合成训练任务。训练动作由 72 条扩为 408 条，覆盖更多结构、选择器、断点与请求表达；原 18 条验证动作和封存任务保留不变。扩充版使用独立数据目录和训练配置。
