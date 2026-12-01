# QuantPilot 兼容性诊断与第三轮数据准备

日期：2026年12月1日。本轮保留第二轮模型和原始严格分数，增加诊断、补充数据并验证真实本地推理到QuantPilot解析函数的链路。没有启动第三轮正式训练，也没有更改QuantPilot默认模型。

## 原始评分与兼容性诊断

第二轮24题的严格分数保持底座6/24、adapter15/24。新脚本只读取原始逐题预测并写入独立报告，不改预测、summary或comparison。

| 口径 | 底座 | adapter |
|---|---:|---:|
| 原始严格匹配 | 6/24 | 15/24 |
| 证据边缘标点和显式别名兼容诊断 | 6/24 | 16/24 |

恢复的1题是“不做可视化”与“不做可视化。”的差异。日期起点缺失、股票池误提取父指数、研究方向错误等不放宽。“A股范围里”与“A股”的证据边界仍列为待审查，不能靠包含关系直接判对。

名称诊断只使用明确的别名表，区分指数与ETF。候选名称必须来自问题原文；无法解析或不在表内的名称保持原值。别名表是离线诊断fixture，不代表实时证券解析服务已验证。名称单字段兼容也不会掩盖同一题的其他错误。

结果见[adapter诊断](../experiments/quantpilot-v2-short64/compatibility-adapter.json)、[底座诊断](../experiments/quantpilot-v2-short64/compatibility-base.json)和[别名表](../datasets/contracts/diagnostic-aliases.json)。例如在finetune目录运行：

```bash
uv run python scripts/diagnose_parser_compatibility.py \
  --predictions outputs/evals/quantpilot-v2-8b-holdout-short64-01/adapter/predictions.jsonl \
  --aliases ../datasets/contracts/diagnostic-aliases.json \
  --output outputs/evals/compatibility-adapter-01.json
```

## 第三轮数据

| 划分 | 数量 | 用途 |
|---|---:|---|
| train | 1712 | 保留v2训练数据，新增216条日期边界和216条成分股筛选样本 |
| valid | 392 | 模型选型和调参 |
| test | 392 | 开发测试 |
| regression | 24 | 原v2留出题，已用于错误分析，明确转为回归集 |
| holdout | 24 | 另行编写的新题，冻结下一版模型后再评测 |

日期增加“从…到…”、“开始日期…结束日期…”、“至”、“~”等表达，以及不同年份、月份和非全年区间。筛选增加成分股范围、排名、数量和口语表达，依然独立组合看板与纯回答要求。同一表达族与变体不跨划分。

新留出题没有从训练模板展开；旧24题不进入训练或新留出。各集仍共享工具Schema，部分语义模式或标的可以重叠；新题由同一开发流程编写，不是外部独立标注，也不是生产用户样本。本轮没有运行新留出题的模型预测。

生成命令不依赖本机QuantPilot目录：

```bash
uv run python scripts/prepare_quantpilot_business.py \
  --version v3 --tokenizer models/Qwen3-8B-4bit
```

输出为data/processed/quantpilot-parser-v3，目录已存在时拒绝覆盖。数据清单见[manifest](../experiments/quantpilot-v3-preparation/data-manifest.json)，样本2392–2546 tokens。下一轮可用[64微批配置](../finetune/configs/quantpilot-parser-v3-8b.yaml)，从原始底座开始比较，避免把持续训练与新数据效果混为一谈。

## QuantPilot 真实本地推理验证

实际调用链为：本地MLX adapter服务 → QuantPilot的OpenAI-compatible provider → 生产语义适配器 → rewriteQuantQuery的原文证据、时间和标的防护。使用已见过的回归题，不接触新留出题。

证券解析使用明确fixture，未访问行情服务、网关或带鉴权的应用HTTP API；没有创建项目、生成报告或改写默认模型。候选ID尚未注册到正式模型目录，本轮仅在隔离脚本中覆盖请求的wire model，报告记录该限制。

6个请求均被语义适配器接受，并被解析链路应用，状态ready。但只比较实际业务字段时，3题在补齐可选空字段后与预期一致，1题只有证据标点差异，另2题仍有实质错误：成分股误抽父指数和时间遗漏，以及明确区间漏起点。ready是合同和防护状态，不是语义正确率。

单次耗时约2.0–10.4秒，首请求含冷启动和预填充，不作性能提升结论。见[小规模联调摘要](../experiments/quantpilot-v3-preparation/shadow-summary.json)。完整本地记录保存在finetune/outputs/evals/quantpilot-v3-shadow，不提交Git。

联调发现两个接入细节：

- MLX server将启动时的adapter绑定在default_model。请求使用原始底座目录会重新加载无adapter底座；隔离脚本已改为default_model。
- QuantPilot允许500–15000毫秒的解析超时。超出范围会退回4000毫秒；本轮使用15000毫秒，未修改生产默认值。

首次排查运行因上述原因作废，不计入adapter结果；修正后的6题联调重新执行。临时服务已停止。

重现时先在finetune目录启动：

```bash
uv run mlx_lm.server --model models/Qwen3-8B-4bit \
  --adapter-path outputs/adapters/qwen3-8b-quantpilot-v2-short64 \
  --host 127.0.0.1 --port 18089 \
  --chat-template-args '{"enable_thinking":false}'
```

然后从QuantPilot目录调用其tsx环境，路径按实际位置调整：

```bash
node --import tsx ../qwen-agent-project/finetune/scripts/check_quantpilot_shadow.mts \
  "$PWD" \
  ../qwen-agent-project/datasets/processed/quantpilot-parser-v3/regression.jsonl \
  ../qwen-agent-project/finetune/outputs/evals/shadow-repeat-01.json
```

验证后在服务终端Ctrl+C停止。脚本只连接127.0.0.1:18089；运行前确认该端口服务加载了指定adapter。

## 下一步

先用v3验证集建立底座基线，再按64微批配置训练，比较验证和旧回归题。冻结方案后只对新holdout进行验收；若根据新题调参，需要继续建立新的最终留出题。进入产品前还需正式模型ID、网关路由、真实证券解析与应用鉴权验证；本轮不扩大到完整研究任务。
