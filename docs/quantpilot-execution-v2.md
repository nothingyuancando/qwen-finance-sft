# 执行数据 v2：响应式约束与编辑恢复

本轮目的是收集能够纠正已观察错误的执行监督数据。重点问题是：工具调用成功、模型提交了候选，但产物仍违反用户约束。是否能够通过微调改善，必须等实际训练和独立任务对比后确定。

## 已观察到的问题

Qwen3-8B-4bit 在预先固定的 6 个开发任务上通过 1 个、失败 5 个。原有源码、金融内容和布局均保留，但：

| 开发任务 | 结果 | 实际产物问题 |
|---|---|---|
| 桌面端局部样式 | 失败 | 全局追加 gap 和圆角，移动端也被覆盖 |
| 标题与样式的多文件修改 | 失败 | 标题正确；同时保留全局覆盖与桌面媒体规则，全局覆盖仍影响移动端 |
| 重复选择器恢复 | 失败 | 工具错误后恢复了执行，但仍用全局规则覆盖移动端 |
| 默认导出与异步签名恢复 | 通过 | 修正声明身份并保留其余源码 |
| 读取后文件并发变更 | 失败 | 重新读取后写入成功，仍违反移动端约束 |
| 不存在的选择器恢复 | 失败 | 生成了当前 DOM 匹配不到的后代选择器，桌面修改未生效 |

失败率 83.33% 是**小规模开发诊断**，不是生产失败率，也不是微调提升数据。多个失败共享同一个响应式错误，同类任务高度相关，不能当作五种独立能力缺陷。原先已通过的导出恢复也保留在训练/评测中，用于检查回归。

## 采样与质量约束

固定 48 个任务实例：24 训练、6 验证、6 开发诊断、12 封存验收。任务源码、校验器和生产依赖哈希保存在 `finetune/outputs/execution-v2-frozen-03/provenance.json`。验收题目前没有模型执行记录，也不会进入 SFT。

六类场景：局部样式、多文件编辑、重复选择器、声明身份保护、过期 SHA、缺失选择器。多种函数名、选择器、标题和样式参数独立变化。部分场景有意复用相同初始请求，施加不同环境/工具故障；48 个实例并不等于 48 种独立用户表达。训练导出会去除完整记录的精确重复，不靠改实例编号扩大样本量。

生产工具与引擎直接导入 QuantPilot。财务内容、页面和样式均为人工构造的合成 fixture，正确动作来自确定性专家策略，经过实际执行，不是线上用户数据或采样教师模型。故障由测试器注入，记录其来源；错误回合只保留在输入上下文中，不作为监督目标。

每个可导出任务必须满足：

1. 真实工具执行成功，恢复场景有对应的真实错误回包。
2. 页面 AST 保留原有结构、函数签名和金融内容，仅变更指定标题；原样式规则保留。
3. 1280px 下指定 gap/圆角正确，480px 下移动端样式不变，body 与风险提示样式不变。
4. 金融 JSON 哈希和布局文件不变，引擎完成并提交候选。
5. 实际 Next.js webpack 构建和 TypeScript 检查成功，静态 HTML 包含目标标题及原始示例数值。

CSS 检查采用当前任务限定的选择器、px 媒体查询和属性级联解释器，有正负测试；不是通用浏览器 CSS 引擎。页面约束采用忽略排版的 AST 比较。失败开发样本已经逐条检查实际 CSS，确认存在全局覆盖或匹配不到的选择器；没有把空白排版差异当失败。产物约束不通过时跳过构建，`buildPassed: false` 不代表发生编译错误。

没有真实行情、浏览器视觉验收、ModelPort 联调或产品 Mission 完整验收。本轮针对 QuantPilot 页面交付与恢复工具链，不声称覆盖整个金融研究流程。

## 可检查的产物

30/30 专家轨迹完成真实工具执行、约束检查、Next 构建与静态 HTML 检查。原始 105 条动作去除 15 条精确重复后，得到 **72 条训练动作、18 条验证动作**；长度 1300–2737 token，无截断、无拒收。去重不删除工具历史，只移除整条重复的监督记录。

- 原始专家轨迹：`finetune/outputs/execution-v2-teacher-03/`。
- 底座开发轨迹：`finetune/outputs/execution-v2-base-dev-02/`。
- SFT：`datasets/processed/quantpilot-execution-v2/{train,valid}.jsonl`。
- 逐条审核：同目录 `审核清单.md`。
- 小体积摘要及数据哈希：`experiments/quantpilot-execution-v2/`。

每个任务目录含 `task.json`、完整 `boundaries.jsonl`、`validation.json`、真实工作区及构建日志。导出再次核对完整模型请求、工具 Schema、实际动作事件、调用 ID 与成功回包，并检查 token 长度及跨划分输入重复。只使用最终规范版本；前期错误参数和歧义措辞的试跑均排除。

## 预期与下一轮实验

- **H1**：条件化编辑示范能减少“只改桌面却覆盖移动端”的错误。
- **H2**：恢复错误后仍需满足原始需求，不能只以工具成功或终止工具成功判完成。
- **H3**：原本通过的导出/异步签名恢复保持通过。

先查看人工审核清单。训练配置 `finetune/configs/quantpilot-execution-v2-short128.yaml` 是从底座新建 LoRA：128 个微批、累积 4 次、32 次参数更新，学习率 1e-5、rank 8，尚未运行。与既有 parser adapter 分开保存。

```bash
cd /Users/tsaiyuan/Desktop/projects/qwen-agent-project/finetune
mkdir -p outputs/logs
set -o pipefail
uv run mlx_lm.lora --config configs/quantpilot-execution-v2-short128.yaml \
  2>&1 | tee outputs/logs/quantpilot-execution-v2-short128.log
```

训练后先检查验证损失，再重跑同一开发任务；用预期约束通过率、任务通过率、错误恢复与原本正确任务的回归解释结果。指标变化必须来自相同提示、工具、验收标准和预算下的两次实际模型执行。专家示范通过率不能充当微调后的模型分数。

```bash
# finetune 目录启动新 adapter 服务
uv run mlx_lm.server --model models/Qwen3-8B-4bit \
  --adapter-path outputs/adapters/qwen3-8b-quantpilot-execution-v2-short128 \
  --host 127.0.0.1 --port 18089 --chat-template-args '{"enable_thinking":false}'

# 另一个终端：开发回归
cd /Users/tsaiyuan/Desktop/projects/QuantPilot
node --import tsx ../qwen-agent-project/finetune/scripts/collect_execution_v2.mts \
  "$PWD" ../qwen-agent-project/finetune/outputs/execution-v2-adapter-dev-01 adapter dev
```

完成开发诊断后冻结数据、训练参数、checkpoint 和验收器，再将选择参数改为 `holdout`，分别执行裸底座 `base holdout` 和新模型 `adapter holdout`，使用不同输出目录。封存验收目标预定为至少多完成 2/12 题，并且金融内容/签名保护没有回退；这是工程目标，不是收益保证，12 题仍不足以估计生产效果。

如果只有开发题改善、封存题没有改善，应记录为过拟合或模板迁移不足；如果两者都没有改善，先区分监督不足与训练强度不足，再调整。不得把看过的开发题换名算作新留出题，也不因微调得分不好而删改验收题。
