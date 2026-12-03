# QuantPilot 小模型需求解析后训练

> 历史独立子任务指南。当前主线已确定为全程1.7B的金融任务与页面交付，见[端到端规划](quantpilot-1p7b-end-to-end-plan.md)。下文0.6B对照与解析训练命令不属于当前主线执行步骤。

## 任务与当前状态

主任务：把中文金融研究需求转换为 `emit_query_rewrite_semantics` 参数，处理标的/股票池、显式时间/无时间、分析类型和交付形式；遇到参数校验错误，在有限回合内修正。0.6B 用于低成本调试和对照，1.7B 是主实验，历史 8B 权重保持不变。

这是 SFT + 基于可验证奖励的强化学习（RLVR）。没有人工偏好或学习型奖励模型，不称为 RLHF。SFT 使用 MLX-LM；RL 的分组采样、目标函数、参考策略与诊断由原生 MLX 代码实现。未使用 TRL/verl 的 RL Trainer。

**当前完成的是代码、数据与数学/接口验证；没有运行新模型训练或新模型验收。** 历史 8B 分数不能归到 0.6B/1.7B。硬件按现有 M4 Pro、24GB 统一内存准备，batch、吞吐及耗时仍需用户实测。

## 模块

| 模块 | 路径 |
|---|---|
| 固定模型版本 | `experiments/parser-lab-v1/models.json` |
| 紧凑提示词与算法开关 | `finetune/scripts/parser_lab/protocol.py` |
| 数据、实际拒绝反馈、掩码和长度检查 | `finetune/scripts/parser_lab/data.py` |
| 原生产解析器桥接 | `finetune/scripts/parser_contract_bridge.cjs` |
| SFT 与原生回调测量 | `finetune/scripts/parser_lab/sft.py` |
| GRPO/DAPO 数学机制 | `finetune/scripts/parser_lab/algorithms.py` |
| 有界在线采样与 LoRA 更新 | `finetune/scripts/parser_lab/trainer.py` |
| 字段、F1、错误放行、pass@k 评测 | `finetune/scripts/parser_lab/evaluation.py` |
| 成对改进、回退及质量/资源表 | `finetune/scripts/parser_lab_compare.py` |
| 分阶段命令 | `finetune/scripts/parser_lab_cli.py` |
| CSV 与诊断曲线 | `finetune/scripts/parser_lab_report.py` |

## 数据与业务边界

准备器使用现有 v3 合成需求的训练/验证部分，保留标签，去掉原长提示词里的共享 few-shot 示例，改用同一紧凑提示词。训练与评测、后续本地 HTTP 接入必须使用相同转换，不能把提示词变化全部算成微调收益。

- 训练：1712 条单轮标注 + 64 条错误恢复上下文，共 1776 条动作样本。
- 验证：392 条原验证请求 + 16 条恢复上下文，共 408 条动作样本。恢复变体不是新的独立用户请求。
- 快速开发：48 条分层普通验证样本 + 16 条恢复样本，共 64 条；是验证集子集。
- 验收：50 条另行编写的请求，包括标的/范围对照、日期/无时间、相对时间、复合约束、参数恢复和提示注入。由同一作者编写，不能称为独立人工基准。成对题也并非统计独立。

按原表达 family 隔离训练与验证，记录确切及数字归一化查询重合数。证券名称、任务概念和时间单位仍存在同域重叠，因此不能仅凭去重声称跨领域泛化。

恢复上下文先构造中性的错误参数，再调用当前 QuantPilot 真实纯解析器取得拒绝结果。故障包含缺必填字段、错误时间类型、错误枚举及错误标的类型；不从 gold 复制其他正确字段给模型。错误动作只在前缀出现，SFT 仅监督最后正确动作。

所有保留标签经过 Schema、字面证据和实际解析函数检查。解析器结构或源文件 SHA 变化时停止，要求重新检查合同。不会自动把拒绝标签当作模型错误，也不会悄悄修写预测结果。

训练/推理统一 `enable_thinking=False`，并校验 SFT token 前缀与推理前缀一致；基础模型文件不修改。完整工具上下文超过配置长度时直接报错，不截断。旧数据的 token 元数据只保留为 `source_verbose_tokens`，新长度以实际 tokenizer 检查为准。

当前两个固定版本的 tokenizer 均已检查 2234 条训练/验证/验收动作，长度为 1411–1711 token，前缀一致；没有加载模型权重。这只能确认样本可容纳，不能确认 batch2/4 的训练容量。文件 SHA 与分项长度见 `experiments/parser-lab-v1/tokenization.json`。

该环境覆盖纯需求解析器与参数规则。证券身份解析、真实行情、完整 Mission、页面构建与人工复核不属于这里的完成指标。历史页面编辑项目单独保留，不混合计分。

## SFT 受控实验

两模型都使用 4-bit 量化底座，版本固定。主模型 1.7B 做以下四组；0.6B 首先只跑最后8层/rank8基准。

| 配置名 | LoRA 注入层 | rank |
|---|---:|---:|
| l4-r8 | 最后4层 | 8 |
| l8-r8 | 最后8层 | 8 |
| all-r8 | 全部28层 | 8 |
| l8-r16 | 最后8层 | 16 |

固定 seed42、学习率1e-5、有效 batch4、训练样本预算、提示词及评测条件。微批1/2/4对应梯度累积4/2/1；同一更新数处理相同样本数。默认32次更新是短程试验，不是完整epoch。确认趋势后可增加预算并对关键结论补多 seed。

默认只验证8个 batch 的 loss，属于长度排序前段的快速诊断，**不能标成全验证集 loss**。用 `--validation-batches -1` 配置完整验证，并对选中模型运行全部 `valid` 的业务生成评测。选择依据以开发集语义正确率、回退与资源为主，不能只按 loss 排名。

预先记录的假设如下，均需实测，可以被否定：

| 改动 | 预期观察 | 不支持该解释的情形 |
|---|---|---|
| 注入更多层 / rank16 | 时间、范围及恢复正确率改善 | 只有训练/验证 loss 下降，业务未改善或回退增加 |
| Clip-Higher | 正优势轨迹受上界裁剪减少，候选多样性保留 | 裁剪始终未触发，或错误率上升 |
| Dynamic Sampling | 混合组比例与每有效更新的质量改善 | 全错组太多，额外采样成本抵消收益 |
| Token-level Loss | 减少短输出对梯度权重的偏置 | 长度变化但同长度分层正确率未改善 |
| Overlong | 截断减少且语义正确率不下降 | 本来几乎无超长，或模型省略字段换取短输出 |

先检查 SFT 是否获得非零语义收益，以及组采样是否能产生混合正确/错误候选。若全错占绝大多数，先检查数据和任务难度；若全对占绝大多数，扩展开发难题。不要为了出现漂亮曲线而假定已经发生熵坍缩。0.6B/1.7B 共享协议做对照，但参数量与效果的关系由结果决定。

## GRPO 与 DAPO 适配

固定一个 SFT 初始检查点后创建六个 RL 条件：vanilla、单独 Clip-Higher、单独 Dynamic Sampling、单独 Token-level Loss、单独 Overlong Shaping，以及完整组合。加上已有 SFT 对照共七个条件。0.6B 先比较 SFT/vanilla/组合三个点，控制工作量。

- 每组4条轨迹，最多2次模型尝试；结构化输出失败直接判失败，参数错误可接收真实验证反馈。反馈不含 gold 答案。
- 主奖励为最终语义全对且通过解析/字面约束，confidence 不计分。格式合法但语义错误没有成功奖励。单独的 `reward_mode: format_only` 仅用于 reward-hacking 对照，不能与语义奖励混报。
- Vanilla 在同一批中保留同分组的零策略优势与 KL；动态采样筛选全对/全错组，补足混合组。保留相同批次中的分母差异，避免两个算法实际相同。
- 每批固定旧策略 likelihood，默认重用2个 policy epochs，因此第一次更新后策略 ratio 会变化，裁剪才可能实际生效。记录裁剪比例；若比例始终为0，不能声称 Clip-Higher 起了作用。
- Sample-level loss：每轨迹按自身生成长度平均，再对轨迹求均值。Token-level loss：对批内参与优化的全部生成 token 平均。环境反馈和输入 token 均不计算策略损失。
- Overlong：每轮最大384 token，最后64 token 设软惩罚区间；组合条件同时过滤截断轨迹的梯度。该设置是待验证假设，短输出上可能没有收益。
- 参考策略固定为初始 SFT；各条件固定 KL 系数0.02以控制变量。因此这是四项机制的业务适配，**不是原始大规模数学 DAPO 配方的逐项同配置复现**。
- 缓存采样/整段 likelihood 差异单独记录并设置门禁；旧策略在优化前整段计算冻结，避免把核差异算成策略变化。

主对照使用 `--budget-mode samples --groups 16 --group-size 4`，即64条采样轨迹，记录实际梯度更新数与 token 消耗。动态采样最后不足一个批次的轨迹可能丢弃，必须报告。后续可用 `--budget-mode batches` 做固定名义训练批次的辅助对照；其采样上限和额外成本必须一起报告，不称为相同 FLOPs。

提供已存在的初始 SFT 检查点且 group_size=4 时，`plan` 还生成 `sft-continued.yaml`：使用同一初始权重、相同待采样查询状态与最大更新预算继续 SFT。它不能自动保证相同生成 token 或计算量；比较时报告实际资源。

诊断包括熵、KL、梯度范数、裁剪比例、长度/截断、语义候选多样性、全对/全错/零方差组、采样数和实际更新数。**低熵或高零方差本身不等于训练坍缩**，需结合错误率和候选质量。默认短程实验不足以证明长期稳定性。

## 评测与验收纪律

主指标为贪心完整语义正确率。另报格式、字面安全、字段准确率、标的 micro-F1、分析类别 macro-F1、解析器接受率和经过额外证据检查后的错误放行率。按难度分层；随机采样 pass@1/4/8 使用组合估计，与贪心指标分开。

`freeze` 固定模型版本、候选权重 SHA、验收文件 SHA 和采样预算；`acceptance` 必须携带冻结文件。同一候选的成功验收写入一次性收据。若根据验收继续改模型，该套题只能降级为开发数据，应另写新验收题。

实际耗时含 prefill、decode 与本地校验；热延迟排除首题。SFT callback 的 tokens/s 是**参与监督的输出 token/s**，不是包含提示词的全部处理吞吐。峰值内存是 MLX 分配，不是系统总内存。不能预填“15–40分钟”或“batch4可用”。

## 从头准备

以下均从 `finetune/` 执行，各实验使用新输出目录。只在用户执行对应命令时才训练或推理。

需要本机 QuantPilot 源码及已安装的 Node 依赖（TypeScript、Zod）。新环境先克隆 QuantPilot 并在其目录执行 `npm ci`；桥接器检查解析源文件 SHA，源版本不一致时应重新生成数据，不能复用旧数据宣称同条件复现。本机源文件 SHA 已记录于数据清单。

```bash
uv sync --frozen
env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py download --model 0.6b

# 本机已有源数据时跳过；新克隆需要先生成。
env -u VIRTUAL_ENV uv run python scripts/prepare_quantpilot_business.py \
  --version v3 --tokenizer models/Qwen3-0.6B-4bit \
  --output data/processed/quantpilot-parser-v3

# 本机已准备好；重做请换数据版本目录，并据此重新生成计划。
env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py prepare \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot

# 最长实际样本、全层rank16，先检查batch2；仅2次更新，不评模型质量。
env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py profile \
  --model 0.6b --batch-size 2 --max-seq-length 2048 \
  --output outputs/parser-lab/profiles/06-b2-01
```

## 小规模 SFT 与业务对照

```bash
env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py plan \
  --model 0.6b --batch-size 2 --updates 32 \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --output outputs/parser-lab/06-plan-01

env -u VIRTUAL_ENV uv run python -u scripts/parser_lab_cli.py sft \
  --config outputs/parser-lab/06-plan-01/sft-l8-r8.yaml

# 底座与SFT采用同一紧凑提示词、预算及开发题。
env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py evaluate \
  --model 0.6b --split dev64 \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --output outputs/parser-lab/06-base-dev-01

env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py evaluate \
  --model 0.6b --adapter outputs/parser-lab/06-plan-01/sft-l8-r8/adapter \
  --split dev64 --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --output outputs/parser-lab/06-sft-dev-01

# 导出多指标对照表，并列出相对第一组新增通过和回退的请求。
env -u VIRTUAL_ENV uv run python scripts/parser_lab_compare.py \
  --runs outputs/parser-lab/06-base-dev-01 outputs/parser-lab/06-sft-dev-01 \
  --output outputs/parser-lab/06-business-comparison-01
```

1.7B 使用 `download --model 1.7b`，单独 profile 后再 plan；四个 SFT YAML 一次只运行一个。不要把0.6B适配器加载到1.7B。

## RL 与算法消融

```bash
# 在开发集选择SFT后，显式固定初始适配器并创建独立RL计划。
env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py plan \
  --model 0.6b --batch-size 2 --groups 16 --group-size 4 \
  --budget-mode samples \
  --initial-adapter outputs/parser-lab/06-plan-01/sft-l8-r8/adapter \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --output outputs/parser-lab/06-rl-plan-01

env -u VIRTUAL_ENV uv run python -u scripts/parser_lab_cli.py rl \
  --config outputs/parser-lab/06-rl-plan-01/rl-grpo.yaml

# 替换为 rl-clip_higher/dynamic/token_loss/overlong/dapo.yaml，输出互不覆盖。
# 0.6B先做vanilla与组合，1.7B再做完整单项消融。
env -u VIRTUAL_ENV uv run python -u scripts/parser_lab_cli.py rl \
  --config outputs/parser-lab/06-rl-plan-01/rl-dapo.yaml

# 已生成的同查询状态继续SFT控制组。
env -u VIRTUAL_ENV uv run python -u scripts/parser_lab_cli.py sft \
  --config outputs/parser-lab/06-rl-plan-01/sft-continued.yaml
```

实际 `step-XXXX` 由有效更新数决定，同分或采样上限可能导致没有新权重。不要把组数写成更新数。短调试可将 plan 的 groups 降到4，但不得作为最终机制结论。

## 冻结与最终验收

```bash
# 替换真实选定的检查点；不能根据验收结果选择检查点。
env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py freeze \
  --model 0.6b --adapter outputs/parser-lab/06-plan-01/sft-l8-r8/adapter \
  --samples 0 --output outputs/parser-lab/06-final-freeze.json

env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py evaluate \
  --model 0.6b --adapter outputs/parser-lab/06-plan-01/sft-l8-r8/adapter \
  --split acceptance --freeze-file outputs/parser-lab/06-final-freeze.json \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --output outputs/parser-lab/06-sft-acceptance-01
```

同一 freeze 可重复 `--adapter` 登记 SFT、GRPO、DAPO；底座自动包含，用不带 adapter 的 evaluate 单独运行。若要随机 pass@k，冻结时选 `--samples 4` 或8，所有候选保持相同预算。

## 真实本地 HTTP 接入

先在独立终端启动实际模型服务；这一步尚未在新模型上验证：

```bash
env -u VIRTUAL_ENV uv run mlx_lm.server \
  --model models/Qwen3-0.6B-4bit \
  --adapter-path outputs/parser-lab/06-plan-01/sft-l8-r8/adapter \
  --host 127.0.0.1 --port 18089 --chat-template-args '{"enable_thinking":false}'

env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py live-check \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --output outputs/parser-lab/06-live-dev-01
```

`default_model` 使用服务配置的适配器。该入口让生产纯解析函数真实发起请求，经紧凑提示词 adapter 调用本地 MLX HTTP，再执行其结果校验。每题只有一次模型尝试，可带预置错误上下文；不等同于离线最多两次尝试的指标，也不覆盖应用鉴权、真实证券解析和完整金融任务。

## 导出诊断

```bash
env -u VIRTUAL_ENV uv run --with matplotlib python scripts/parser_lab_report.py \
  --runs outputs/parser-lab/06-rl-plan-01/rl-grpo outputs/parser-lab/06-rl-plan-01/rl-dapo \
  --output outputs/parser-lab/06-diagnostics-01 --plot
```

只接受实际完成的运行。比较算法时检查模型、SFT初始权重、数据、seed及预算相同。输出 CSV、汇总 JSON 和熵/KL/零方差/长度曲线；没有数据时不生成虚构结果。
