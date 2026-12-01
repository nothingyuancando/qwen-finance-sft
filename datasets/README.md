# 中文金融微调数据下载记录

## 第二轮业务数据与 8B 候选模型

`processed/quantpilot-parser-v2/` 已生成 train 1280、valid 320、开发 test 320、单独编写的 holdout 24。
v1 与其权重不变。v2 将标的、时间和四种输出要求独立组合；股票池与具体标的成组对照；
报告期只用于财务场景，不再生成报告期成交额或银行毛利率等组合。
训练/验证/开发测试按表达族隔离，但仍是模板合成开发数据；24题是单独编写的新场景，
并非独立标注团队或真实用户测试，题量较小，且与训练仍共享Schema、部分标的和时间模式。
方案冻结前不读取holdout模型结果调参；用于诊断后应改称开发回归题，并另建最终留出题。

QuantPilot 提示现已修正筛选示例的strategy/comparison冲突，并明确股票池不属于具体标的。
v2从修正后的实际提示重建，合同SHA在report.json；旧v1成绩不能与新提示成绩直接归因比较。
初始旧合同v2生成产物保存在 `quantpilot-parser-v2-draft/`，不用于正式训练。
模型级比较使用同一份v2数据与提示，分别记录4B/8B底座和各自adapter结果。

已下载 `mlx-community/Qwen3-8B-4bit` 到 `models/Qwen3-8B-4bit/`。
8B与4B adapter不兼容，正式训练从各自原始量化底座开始。
新数据用8B tokenizer检查为2394–2546 tokens，起始配置保持3072。
本机 `outputs/profiles/quantpilot-8b-02/report.json` 已记录4次最长样本微批、1次参数更新、
验证与adapter保存成功，耗时约56.5秒，MLX峰值约7.38GB。这只是容量检查，不代表全程稳定或质量提升。
提供 `configs/quantpilot-parser-v2-8b.yaml` 和同设置的4B对照配置；192次微批迭代、累积4，
对应48次优化器更新，batch1时并未遍历1280条训练样本。此配置是预算受限的起点。

在 `finetune/` 跑8B底座的开发验证集：

```bash
uv run python scripts/evaluate_research.py \
  --model models/Qwen3-8B-4bit \
  --data data/processed/quantpilot-parser-v2/valid.jsonl \
  --max-tokens 1000 --output outputs/evals/quantpilot-v2-8b-valid-base-01
```

容量检查通过后训练并保留日志：

```bash
mkdir -p outputs/logs
set -o pipefail
uv run mlx_lm.lora --config configs/quantpilot-parser-v2-8b.yaml \
  2>&1 | tee outputs/logs/quantpilot-parser-v2-8b.log
```

验证集对比：

```bash
uv run python scripts/evaluate_research.py \
  --model models/Qwen3-8B-4bit \
  --data data/processed/quantpilot-parser-v2/valid.jsonl \
  --compare-adapter outputs/adapters/qwen3-8b-quantpilot-parser-v2 \
  --max-tokens 1000 --output outputs/evals/quantpilot-v2-8b-valid-compare-01
```

上述valid是320题，compare会生成640次，运行时间较长；只检查链路可加`--limit-per-source 2`，
但结果只代表前2题，不能作模型选型。最终冻结模型后将data替换为holdout.jsonl并使用新的输出目录。
4B对照替换model和adapter路径，训练使用对应4B配置。

`check_quantpilot_parser_contract.cjs` 提取并执行当前生产适配器函数，使用fixture provider事件，
可检查留出标签能否被真实解析函数接受及缺字段是否拒绝；不加载应用或凭据。
这是当前源代码的合同检查，未覆盖真实HTTP鉴权、证券解析服务或线上模型推理。
QuantPilot的query-rewrite-llm、query-rewrite与API route回归也需在提示变更后执行。

## QuantPilot 业务合成种子集（2026-12-01）

已生成 `processed/quantpilot-parser-v1/`：train 288、valid 72、test 72，共432条。
这是程序模板合成的需求解析开发集，54个表达模板族，并非432个独立用户需求。
覆盖综合研究、技术、基本面、公告、比较、策略、回测、组合风险、股票池筛选。
每类四个模板族用于训练，一个用于验证，一个用于开发测试；同模板的标的和时间变体不跨集。
标的、时间模式在各集仍有重叠，不代表未见标的或独立业务泛化。

构建器从 QuantPilot TypeScript AST 提取实际 `emit_query_rewrite_semantics` 工具 Schema
与 `semanticPrompt`，不加载应用、数据库或凭据。保留运行时提示中的公共示例。
每条包含 `messages`、`tools` 与来源、模板族、查询、token数、合同哈希等 `_meta`。
生成时校验完整 JSON Schema、原文证据、标的原文、重复问题和token长度。
confidence固定为0.9，只是标签约定，不是校准概率，评测不比较它。
v1生成时运行时示例存在筛选任务标为strategy、规则要求comparison的冲突；v1标签遵循明确规则。
该冲突已在第二轮修正，v1保留旧提示快照以复现实验，v2使用修正后的新合同。

使用实际Qwen tokenizer测得2320–2462 tokens，不能套用原2048长度配置。
提供 `finetune/configs/quantpilot-parser-v1.yaml`：3072长度、rank8、8层、batch1、累积4、学习率1e-5、72步。
这是尚未训练或验证内存峰值的起始配置，不会自动启动训练。

在项目根目录重建（输出必须是不存在的新目录）：

```bash
finetune/.venv/bin/python finetune/scripts/prepare_quantpilot_business.py \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --output datasets/processed/quantpilot-parser-v2
```

在 `finetune/` 先跑底座开发集评测：

```bash
uv run python scripts/evaluate_research.py \
  --data data/processed/quantpilot-parser-v1/test.jsonl \
  --max-tokens 1000 --output outputs/evals/quantpilot-parser-base-01
```

仅链路检查可加 `--limit-per-source 1`。评分要求恰好一次指定工具调用、完整Schema，
并分项比较标的、时间对象、研究方向、输出意图、股票池；全字段严格匹配排除confidence。
时间标签/原文证据采用严格匹配，语义等价但表达不同也可能被判错，需要逐题解释。
这不是线上 `tool_choice` 强制调用的等价评测，更不是工具执行或端到端成功率。

本批不含真实用户记录、金融事实、完整执行轨迹、隐含日历、歧义澄清、注入或拒绝样本。
尚未人工审核或完成底座成绩；隐藏测试应另行独立编写。本目录默认不入Git，生成脚本与配置可复现。

来源：https://github.com/supersymmetry-technologies/BBT-FinCUGE-Applications
固定版本：`3b686ca79e2184b36498ba15fd1e9609d9eda3cb`。下载日期：2026-11-29（北京时间）。

原始文件位置：`datasets/raw/bbt-fincuge/`；27 个 JSON 文件及上游 README，共 67,149,024 bytes（约 64.0 MiB）。所有文件已对照上游 Git blob SHA 校验，另在 `manifest.json` 保存 SHA-256、来源及条数。

| 上游目录 | train_list（有标签） | eval_list（有标签） | problem_list（无标签） |
|---|---:|---:|---:|
| fincqa | 21,965 | 2,741 | 2,745 |
| finese | 14,252 | 1,781 | 1,782 |
| finfe | 16,157 | 2,020 | 2,020 |
| finna | 28,800 | 3,600 | 3,600 |
| finne | 4,000 | 500 | 501 |
| finnl | 7,071 | 884 | 884 |
| finnsp | 4,000 | 500 | 500 |
| finqa | 19,906 | 2,469 | 2,480 |
| finre | 13,486 | 1,489 | 3,727 |

## 首版任务

- `finfe`：金融情绪分类；训练项结构为 `[文本, 数字标签]`。标签含义需要结合上游定义确认，不能凭样例猜测。
- `finre`：给定头尾实体的关系分类；训练项结构为 `[头实体, 尾实体, 关系, 文本]`。这不是从文本中自由抽取全部三元组，评测应对应关系分类。
- `finna`：金融新闻摘要；训练项结构为 `[摘要, 原文]`，注意输出在前，输入在后。

以上三项合计训练记录 58,443 条，带标签验证记录 7,109 条，无标签问题记录 9,347 条。

## 划分与后续准备

原始数据未清洗、未改名、未混合，尚未转换为 MLX 指令数据，也未启动正式训练。
保留官方划分；problem_list 没有参考答案，不能直接计算本地测试分数。后续可在训练数据内部划分调参验证集，将有标签的官方 eval 保留为最终本地评测集，并标明这一约定。拆分前后应检查重复文本和跨集泄漏。
仓库目录含旧版 FinCUGE 任务；不应将九个目录统称为新版六任务 CFLEB。数量以本次 JSON 实测为准，不沿用上游 README 的描述值。

## 重现下载

在项目根目录运行：

```bash
python3 finetune/scripts/download_finance_data.py
```

已存在的文件会先校验，校验失败会报错，不覆盖本地修改。仅依赖 Python 标准库。

上游该固定版本未包含 LICENSE 文件；这里只记录下载来源，不将公开可下载等同于已获得商业使用或再分发授权。

## QuantPilot 研究执行方向的数据

下载脚本（固定上游版本，使用已有训练环境）：

```bash
finetune/.venv/bin/python finetune/scripts/download_research_data.py
```

| 数据 | 本地目录（均不入 Git） | 用途 |
|---|---|---|
| [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | `raw/tool-use/toolace/` | 工具调用、多轮交互与澄清的训练候选 |
| [xLAM 60K](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | `raw/tool-use/xlam/` | 工具选择与参数生成的训练候选；官方访问受限 |
| [ConvFinQA](https://github.com/czyssrs/ConvFinQA) | `raw/finance/convfinqa/` | 财报多轮数值推理；保留官方划分 |
| [BFCL 官方 HF 发布版](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) | `raw/evaluation/bfcl-v3/` | 仅供评测，禁止混入训练集 |

ToolACE 实测 11,300 条。ConvFinQA 已解压到 `extracted/data/`，对话级 train/dev/test_private 分别为 3,037 / 421 / 434 条，逐轮 train/dev/test_turn_private 分别为 11,104 / 1,490 / 1,521 条。对话版和逐轮版来自同一批数据，不能当作互不重叠的两套语料；测试参考答案未公开。

BFCL 下载的是官方 Hugging Face 的固定 **V3** 文件快照，包含问题、可用参考答案和多轮函数说明，不应称为最新 V4。文件下载不等同于已安装或跑通 BFCL evaluator。

xLAM 官方 JSON 下载返回 HTTP 401；当前仅有 README，`manifest.json` 标记 `complete: false`。访问官方数据页面接受条件后，在终端登录并重试：

```bash
cd finetune
uv run hf auth login
uv run python scripts/download_research_data.py
```

无需将 token 发到聊天或写入仓库。脚本只向 Hugging Face 官方地址使用本机已有登录凭据。

每个数据目录生成 `manifest.json`，记录固定 revision、来源 URL、文件字节数与 SHA-256；JSON 文件会解析验证，ConvFinQA ZIP 会检查 CRC。原始文件不改写成训练样本，不启动训练。后续需转换工具定义/调用格式、检查长度、去重并对齐 QuantPilot 的真实工具。
