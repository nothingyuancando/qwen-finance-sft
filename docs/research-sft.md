# 研究任务公开数据首轮微调

2026-11-30 已完成 `datasets/processed/research-v1/`。这是通用工具调用与英文金融计算的公开数据试验，不是 QuantPilot 业务定制模型。

| 划分 | ToolACE | ConvFinQA | 总数 |
|---|---:|---:|---:|
| train | 1500 | 500 | 2000 |
| valid | 100 | 50 | 150 |
| test | 100 | 50 | 150 |

## 处理约定

- ToolACE 只保留首个用户问题和首个 assistant 决策；不声称覆盖完整工具返回、多轮恢复。保留全量候选工具，转为 OpenAI `tools` 结构。
- 函数名确定性规范化，调用同步改名；只接受可安全解析的关键字参数调用，使用 AST / literal_eval，不执行原始字符串。检查参数必填项、类型、枚举、对象字段。无法保守转换的格式与不支持的 Schema 会剔除；这不是完整 JSON Schema 验证，也没有执行上游 API。
- ToolACE 按首问题 hash 分组划分；ConvFinQA 按财报文档分组，官方 dev 保留作本地 test，训练中与 dev 重复的文档排除，从官方 train 中划出 valid。
- ConvFinQA 保留完整表格、前后文及历史标准答案，目标输出原始数字，比例使用小数。该数据使用标准历史答案，不等于模型自主多轮执行成功率。
- 用实际底座 tokenizer 的 chat template 计算长度，超过 2048 tokens 的样本直接排除，不截断答案。去除重复提示词，记录来源、分组、原始索引和 token 数。
- BFCL、xLAM、无标签 test_private 均未用于训练。此集合未做与外部 BFCL 的近重复审计，之后声称 BFCL 泛化效果前仍需检查污染。
- 划分后按固定 seed=42 抽样；`report.json` 记录筛选原因和数量。当前只是精确分组/去重，并非完整的语义近重复检测。

## 重建

```bash
cd finetune
make prepare-research
```

已有输出目录时会拒绝覆盖；需要新版本时修改脚本输出目录，保留旧试验。可追溯信息在每条记录 `_meta`，训练器忽略此字段。

## 训练

本机数据已生成，直接执行：

```bash
cd /Users/tsaiyuan/Desktop/projects/qwen-agent-project/finetune
make train-research
```

使用 `configs/research.yaml`：Qwen3-4B 4-bit、LoRA rank16、8层、batch1、梯度累积4、2048 tokens、学习率1e-4、300步，输出 `outputs/adapters/qwen3-4b-research-v1/`。300步约为1200次样本抽取，不是完整遍历2000条数据，先观察验证结果再决定增加训练步数。

已用该数据完成两步训练读取、反向传播及 adapter 保存验证，可训练参数约734万；检查产物单独保存在 `outputs/adapters/research-check/`。两步检查不能证明金融能力提升，也不代表已遍历全部最长样本。

验证 adapter 推理：

```bash
uv run python scripts/infer.py --adapter outputs/adapters/qwen3-4b-research-v1 --prompt 'Explain what operating cash flow means.' --output outputs/research-inference.json
```

## 评测边界

训练前后必须使用固定 test.jsonl、相同工具/提示词和生成设置。ToolACE 对比工具选择及参数；ConvFinQA 比较数字（约定容差）并与任务类别分开报告。单句推理只能验证加载，不是效果评测。

批量组件评测脚本见下节；目前未构建 QuantPilot 专属训练/隐藏评测集。后续应加入真实 quant_api_get 工具定义、研究需求结构化、中文追问和错误恢复轨迹，再评测业务成功率。不能将该公开数据集测试成绩直接写作 QuantPilot 端到端提升。

## 批量对比脚本（已实现）

在 `finetune/` 执行完整150题对比（两组共300次生成）：

```bash
uv run python scripts/evaluate_research.py --compare-adapter outputs/adapters/qwen3-4b-research-v1 --output outputs/evals/research-full-01
```

输出目录不能已存在；重跑使用新名称。底座和 adapter 分别在独立子进程中运行，避免同时驻留两个模型。输出 `base/summary.json`、`adapter/summary.json`、两份逐题 `predictions.jsonl` 和总表 `comparison.json`。差值以百分点表示；不是相对增长率。

小样本链路检查可加 `--limit-per-source 2`，但这种报告标记 `smoke_subset: true`，不能充当完整测试分数。固定 temperature=0、关闭 thinking，默认 max_tokens=256；可以用 `--max-tokens` 同时调整两组上限。测试文件与实际选中记录均保存 SHA-256，adapter 也保存权重 SHA-256。

评分口径：

- `toolace_call`：`format_valid` 要求标准 `<tool_call>` JSON；`tool_names_correct` 按函数名多重集合比较；`correct` 对函数名和完整参数做规范化 JSON 多重集合比较，不要求并行调用顺序一致，不忽略多余调用。不执行工具，所以不能称为可执行成功率。
- `toolace_no_call`：仅报告不调用工具比例和文本精确匹配；无法自动判断自由文本是否完成澄清，不纳入统一正确率。
- `convfinqa_numeric`：只接受独立数值或 yes/no，支持千位分隔与百分数换算，默认相对容差1e-4、绝对容差1e-6。历史回答是标准答案，不代表自主多轮表现。
- 单题异常保留为失败，不从分母剔除。逐题保存回答和耗时；耗时包含 prompt prefill，不含加载，首个请求可能冷启动，暂不据此声明性能提升。

该脚本完成的是公开测试集的组件级评测；不取代 QuantPilot 的真实工具执行、中文业务测试及端到端交付验收。

测试脚本：`uv run pytest tests/test_evaluate_research.py -q`。
