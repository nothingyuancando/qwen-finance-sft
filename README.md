# Qwen Finance SFT

基于 **Qwen3-4B + MLX + LoRA** 的中文金融领域指令微调实验，面向 Apple Silicon。首版计划覆盖金融情绪分类、给定实体对的关系分类和新闻摘要。

项目重点是数据处理、参数高效微调、独立评测和实验对照。当前已完成环境验证及原始数据下载，**尚未完成金融数据转换、正式金融训练及效果评测**。

## 当前进度

| 内容 | 状态 |
|---|---|
| Apple Silicon / Metal 训练环境 | 已验证 |
| Qwen3-4B 4-bit 加载 | 已验证 |
| 2 步 LoRA 冒烟训练、adapter 保存及推理 | 已通过，仅验证链路 |
| BBT-FinCUGE 原始数据下载与校验 | 已完成，提供固定版本脚本 |
| 金融数据清洗、标签映射与指令转换 | 待完成 |
| 正式 SFT、基线与消融实验 | 待完成 |

历史设备为 Apple M4 Pro / 24GB、Python 3.12，详见[环境记录](docs/environment-validation.md)。冒烟数据不能用于声明泛化提升。

## 仓库结构

```text
qwen-finance-sft/
├── README.md
├── datasets/
│   ├── README.md              # 数据来源、数量和划分
│   ├── raw/                   # 原始文件，本地生成
│   └── processed/             # 指令数据，本地生成
├── docs/
│   └── environment-validation.md
└── finetune/
    ├── configs/
    │   ├── smoke.yaml         # 两步环境验证
    │   └── sft.yaml           # 金融 SFT 起始配置
    ├── scripts/               # 下载、环境检查、冒烟数据和推理
    ├── Makefile
    ├── pyproject.toml
    ├── uv.lock
    ├── data -> ../datasets
    └── models -> ../models
```

模型位于根目录 `models/`，训练产物位于 `finetune/outputs/`，均不上传。原有 `agent-service-toolkit/` 工作台保留在本机，未纳入本微调仓库。

## 快速开始

需要 Apple Silicon Mac、Python 3.12 和 [uv](https://docs.astral.sh/uv/)。此训练路线使用 Metal。

```bash
git clone https://github.com/nothingyuancando/qwen-finance-sft.git
cd qwen-finance-sft/finetune
make setup
make doctor
make download
make infer
make smoke
```

`make download` 下载 `mlx-community/Qwen3-4B-4bit` 模型，不下载训练集。`make smoke` 使用少量合成工具调用数据检查链路，不是金融训练。

加载冒烟 adapter 验证推理：

```bash
uv run python scripts/infer.py --adapter outputs/adapters/smoke \
  --output outputs/inference-adapter-smoke.json
```

## 下载金融数据

来源：[BBT-FinCUGE-Applications](https://github.com/supersymmetry-technologies/BBT-FinCUGE-Applications)。固定版本：`3b686ca79e2184b36498ba15fd1e9609d9eda3cb`。数据原文件不上传本仓库。

在项目根目录运行，仅依赖 Python 标准库：

```bash
python3 finetune/scripts/download_finance_data.py
```

下载 27 个 JSON 及上游 README，约 64 MiB。脚本校验 Git blob SHA，并在 `datasets/raw/bbt-fincuge/manifest.json` 记录 SHA-256、下载地址和实际条数。重复执行会校验已有文件。

| 首版任务 | 训练记录 | 有标签验证记录 | 无标签问题记录 |
|---|---:|---:|---:|
| FinFE：情绪分类 | 16,157 | 2,020 | 2,020 |
| FinRE：给定实体对的关系分类 | 13,486 | 1,489 | 3,727 |
| FinNA：新闻摘要 | 28,800 | 3,600 | 3,600 |

以上为清洗前条数。FinRE 不是自由三元组抽取；FinNA 原始结构为 `[摘要, 原文]`。无标签问题不能直接计算本地测试指标。完整任务和划分说明见 [datasets/README.md](datasets/README.md)。上游固定版本无 LICENSE 文件，不据此推断商业使用或再分发权限。

## 正式微调

`finetune/configs/sft.yaml` 起始配置：4-bit 底座、LoRA rank 16、8 层、2048 tokens、batch 1、梯度累积 4、学习率 `1e-4`、300 步。2048 tokens 正式训练峰值尚未验证，参数需按数据和验证结果调整。

正式训练前，需自行完成金融数据转换并保存到：

```text
datasets/processed/finance/train.jsonl
datasets/processed/finance/valid.jsonl
datasets/processed/finance/test.jsonl
```

每行使用 `messages` 格式，例如（仅说明格式，不是真实标注）：

```json
{"messages":[{"role":"user","content":"判断以下文本情绪，只输出积极、中性或消极：公司本季度盈利持续增长。"},{"role":"assistant","content":"积极"}]}
```

文本任务无需 `tools`。配置启用 `mask_prompt: true`，多轮轨迹需根据最后一条 assistant 的监督方式拆分样本。

准备好数据后，在 `finetune/` 执行：

```bash
make train
```

## 评测计划

保留上游划分并检查跨集重复。可从训练数据划分调参验证集，将有标签的官方 `eval_list` 留作最终本地评测，并记录该约定。

- 对照：原模型、few-shot、单任务 SFT、多任务 SFT，固定提示词及生成参数。
- 指标：情绪 Accuracy / Macro-F1、关系分类 F1、摘要 ROUGE-L 与事实核查。
- 资源：训练峰值内存及推理延迟；保留通用中文任务检查能力变化。
- 结果：完成独立评测后再记录提升幅度，当前无正式效果分数。

## 参考

- [Qwen3](https://github.com/QwenLM/Qwen3)
- [MLX LM / LoRA](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
- [量化底座](https://huggingface.co/mlx-community/Qwen3-4B-4bit)
- [BBT-FinCUGE / CFLEB](https://github.com/supersymmetry-technologies/BBT-FinCUGE-Applications)
