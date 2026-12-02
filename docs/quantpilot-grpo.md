# QuantPilot 执行奖励 GRPO

本阶段在已经完成的 SFT 后，增加基于可验证执行奖励的 GRPO（RLVR），不使用人工偏好或奖励模型，不称作 RLHF。训练后端是项目内的小规模原生 MLX 实现，不是 TRL，也没有迁移或覆盖 SFT 权重。

## 范围与环境

第一版只训练读后编辑和错误恢复的局部轨迹：先由环境真实执行读取及一个可复现错误，模型观察源码与错误后继续编辑、查询和提交。同组成员的可见起点完全相同；这些环境前缀不计算策略损失。

Python 训练器负责在线生成与 GRPO 更新；JSONL 桥接服务为每个 rollout 建立独立工作区，使用 QuantPilot 生产代码中的 `query_text_file`、`semantic_edit`、`submit_result` 和 `core/tool-executor`。工具内的解析、版本检查、路径策略及工作区提交机制真实执行。

本版由自定义训练驱动器管理回合，**没有运行完整 `PiAgentRunEngine`、线上持久化或业务审批链路**。它是接入真实工具的局部恢复训练，不能与原 12/16 题完整引擎成绩直接混为一个指标。后续效果仍需回到完整任务评测。

## 数据与防泄漏

- 生成独立合成金融任务：12 条训练、4 条开发、8 条待验收，各自独立 ID、文件与请求。每条任务可在线采样多条轨迹，不是 12 条固定 SFT 答案。
- 当前只覆盖 CSS 原位参数恢复、声明身份恢复两类；分割共享生成模板，不作为广泛迁移能力证明。
- 原 12/16 道回归题没有导入训练；训练器强制仅接受 `grpo-train-*`。
- 最终源码只保留在环境验收侧；模型只能看到请求、工具定义和实际工具反馈，不能看到 `expectedFiles`、参考修改计划或奖励答案。
- 采样输出保持原样，不由专家补齐截断 JSON 或替换失败动作。错误继续由真实工具返回；工具观察不计入策略梯度。

## 奖励与防取巧

| 情况 | 奖励 |
|---|---:|
| 财务/脚手架/无关文件保护、要求修改、提交、Next 构建、静态 HTML 全部通过 | 1 |
| 仅对原本未满足的源码/CSS 合约产生可验证进展，但未完成交付 | 最高 0.2 |
| 没有进展、直接提交 | 0 |
| 策略工具调用失败 | 每次减 0.02，累计最多减 0.2 |
| 破坏财务数据、脚手架、无关文件或语法保护 | -1 |

奖励函数不奖励“读了文件”“输出 JSON 合法”或模型声称完成。工具内部 `.pi-mutation-journal` 是提交机制的产物，不作为额外业务文件误罚。构建超时、环境退出等基础设施问题使运行失效，不伪装成负样本奖励。

脚本化环境验收要求三种确定结果：正确执行为 1、空提交为 0、破坏财务数据为 -1；这些脚本动作使用验收答案，仅用于验证环境，**不算策略 rollout 或强化学习效果**。

该奖励仍是初始方案。需要关注只读不做、部分完成不提交等取巧方式；奖励均值提升不能代替完整任务成功率。

## 优化实现

同一任务采样 G 条轨迹，组内奖励减均值并按总体标准差归一化；使用 token 级 clipped ratio、固定 SFT 参考策略的 sampled k3 KL，按每条轨迹的生成 token 数归一化后对组求均值。轨迹中每轮只计算本轮模型新生成 token 的 likelihood，前缀、请求和工具返回均不参与损失。

每组最多一次 Adam 更新；组内零奖励方差跳过更新并记录，不声称完成了参数优化。参考策略固定为初始 SFT 适配器；通过在同一个量化底座上切换 LoRA 参数计算参考 likelihood，避免同时驻留两份 8B 底座。LoRA dropout 关闭，使采样与策略重算一致。

旧策略 likelihood 在组采样结束、任何优化之前用整段前向冻结。缓存逐 token 生成与整段前向可能有数值差异，单独记录均值/最大值并设置门禁；优化前再次校验冻结旧策略 likelihood，避免把数值偏差当成策略变化。当前限制 temperature=1、无 top-p 截断，不引入额外采样分布变化。

初次烟测曾因缓存生成与整段前向最大 logp 差约 0.225 被门禁中止，没有产生权重更新；修正为固定整段旧策略重算后另开输出目录，原失败记录保留。数值近似与小规模参考实现是实验限制，不声称与其他后端逐位一致。

算法参考：[TRL GRPO 文档](https://huggingface.co/docs/trl/main/grpo_trainer)。本地实现独立维护，不能直接套用 TRL 的全部配置与功能。

## 命令

在 `finetune/` 执行。生成目录和实验输出目录均要求不存在；已有数据可直接复用，重跑实验需改配置中的输出后缀。

```bash
# 只需生成一次；已有目录时不要重复执行。
env -u VIRTUAL_ENV uv run python scripts/make_grpo_tasks.py \
  --output data/processed/quantpilot-grpo-v1

# 验证真实工具、奖励和同组初始状态，不做模型训练。
env -u VIRTUAL_ENV uv run python scripts/check_grpo_environment.py \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --tasks data/processed/quantpilot-grpo-v1/train.json \
  --output outputs/grpo/environment-check-03

# 烟测：2 组，每组 2 条在线轨迹，最多 2 次更新；同分组跳过。
mkdir -p outputs/logs
set -o pipefail
env -u VIRTUAL_ENV uv run python -u scripts/train_quantpilot_grpo.py \
  --config configs/quantpilot-grpo-smoke.yaml \
  2>&1 | tee outputs/logs/quantpilot-grpo-smoke-02.log

# 后续小规模 pilot：4 组 × 4 条轨迹，从同一 SFT 重新开始。
env -u VIRTUAL_ENV uv run python -u scripts/train_quantpilot_grpo.py \
  --config configs/quantpilot-grpo-pilot.yaml \
  2>&1 | tee outputs/logs/quantpilot-grpo-pilot-01.log
```

检查 `groups.json` 中的奖励方差、实际更新数、梯度范数、数值偏差和权重 SHA。`summary.json` 记录运行耗时与 MLX 峰值内存；它们是流水线资源测量，不是效果提升。仅完成采样或同分跳过时，不会生成新适配器检查点。

权重写入各运行目录的 `step-0001/` 等独立子目录，包含兼容原 MLX 加载方式的适配器配置和权重。训练任务的通过比例属于采样统计，不是独立测试分数。后续应比较 SFT、等预算继续 SFT、SFT+GRPO，再冻结方案并使用新的独立完整任务验收；验收前不读取新留出题成绩来调参。

## 已完成的真实烟测

`quantpilot-v1-smoke-02` 完成 2 组、4 条在线策略轨迹：首组奖励为 `[-0.06, 1]`，产生一次非零梯度更新，梯度范数约 0.786；第二组为 `[-0.06, -0.06]`，零方差而跳过。因此实际更新数是 **1**，不能把 4 条轨迹写成 4 次参数更新。

运行耗时 216.72 秒，MLX 报告峰值内存 7,111,927,748 字节（约 7.11 GB，6.62 GiB），不等于系统总内存占用。冻结旧策略与更新前重算的最大 logp 偏差为 0；缓存采样与整段前向偏差的均值约 0.00190、最大约 0.22482，已保留数值记录。

新权重位于 `finetune/outputs/grpo/quantpilot-v1-smoke-02/step-0001/`，SHA256 为 `3ac1da26929a73c026e4e8a3ed6816a91892ffb7c161c3043387c2e4c7e544a6`。原 SFT 权重哈希仍为 `4543f01bed64ce853ebe7041ae179a03c7a27476730bf96a4ec042307c4ac902`。首步损失接近零是初始 ratio=1、组内优势相互抵消的结果；是否更新应检查非零梯度和权重变化，不能只看损失数值。

训练与奖励验证摘要见 [GRPO 记录](../experiments/quantpilot-grpo-v1)。本次仅证明真实采样、奖励、梯度和权重保存链路跑通，未证明 GRPO 提升了泛化能力。

4 条新局部开发题的配对贪心对照已完成：**SFT 0/4，烟测 GRPO 0/4**。两道 CSS 题完成了合约修改，但在提交摘要中反复生成“提交”，达到每轮 256 token 上限而未完成交付，奖励为 0.2；两道声明恢复题未保留默认导出修饰符，重复错误，奖励为 -0.08。这是固定 4 轮、每轮 256 token、4096 上下文上限的局部开发对照；不能将生成循环简单归因于训练数据数量或模型大小。未观察到效果收益，也没有把训练采样中成功的那一条当成验收成绩。8 条待验收任务未运行。完整摘要见 [局部开发对照](../experiments/quantpilot-grpo-v1/smoke-dev-comparison.json)。

局部开发题对照命令如下，固定贪心解码和相同可见前缀，不调用原 12/16 题验收器：

```bash
env -u VIRTUAL_ENV uv run python -u scripts/evaluate_quantpilot_grpo.py \
  --sft outputs/adapters/qwen3-8b-execution-v3p1-grounded256 \
  --grpo outputs/grpo/quantpilot-v1-smoke-02/step-0001 \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --output outputs/grpo/quantpilot-v1-smoke-dev-02
```
