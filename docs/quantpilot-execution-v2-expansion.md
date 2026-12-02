# 执行数据 v2 扩充与标注

原训练集只有 72 条动作，来自 24 个任务。此次扩充另建训练任务，不改原验证集、开发任务和封存验收实例，也不覆盖旧数据或旧训练配置。

本次已完成：**96/96 新任务通过验证，新增 336 条动作，合并后训练集 408 条、验证集 18 条**，训练动作约为原来的 5.67 倍。408 条动作来自 120 个训练任务。长度 1300–2859 token，3072 上限无需截断。新增导出无拒收、无精确重复；合并未发现标签冲突或验证请求泄漏。原验证集 SHA-256 保持不变。

## 扩充方式

新增 96 个训练任务，六类各 16 个：局部样式、多文件编辑、重复选择器、默认导出与异步签名保护、读取后的并发变更、缺失选择器。

独立组合以下维度：

- 4 种页面结构：卡片、表格、定义列表、列表与摘要。
- 8 个业务选择器、7 个页面函数名及多种标题、指令表达。
- 5 个响应式断点：601、641、769、901、1025px。
- 多种目标 gap、圆角、初始样式、移动端间距、grid/flex 布局。

任务输入和源码整体均不同，不通过附加编号制造重复样本。随机组合使用固定种子与 SHA-256 派生抽样，便于复现。训练内容仍限于六类既有页面执行任务；增加这些实例不会自动增加真实业务类型或证明生产效果。

## 标签与验证

沿用 `messages + tools + _meta` 格式，仅最后一个 assistant 动作为监督目标。

新增 `_meta.task_annotation` 描述场景维度及任务理由，`_meta.action_reason` 说明读取、限定范围修改或候选提交的用途。`executed_tool_call_id`、轨迹哈希、验证哈希可追溯真实执行。标注为确定性专家策略，财务内容为合成 fixture，不是线上用户行为或大模型自然成功轨迹。

每个任务实际调用 QuantPilot 生产工具；通过页面 AST、金融 JSON 哈希、原样式与非目标样式保护、真实 Next.js 构建和静态 HTML 检查后才能导出。新增断点题还检查断点前 1px 和断点处的效果，避免只在 480/1280px 看起来正确。CSS 检查是适用于当前任务的受限解释器，不代替浏览器视觉验收。

注入错误只作上下文，失败动作不作标签。训练必须保留 `mask_prompt: true`。合并时检查精确重复、相同完整输入的冲突标签、验证输入与开发/封存请求泄漏。原验证 JSONL 按原始字节复制，便于与旧实验比较。

## 文件与复现

- 新任务及标注：`finetune/outputs/execution-v2-expansion-tasks-01.json`。
- 新执行证据：`finetune/outputs/execution-v2-expansion-01/`。
- 新增部分导出：`datasets/processed/quantpilot-execution-v2-extra/`。
- 合并训练入口：`datasets/processed/quantpilot-execution-v2-expanded/`。
- 旧训练入口：`datasets/processed/quantpilot-execution-v2/`，保留不变。
- 数量、长度、分布、SHA-256：合并目录 `report.json`；逐条检查见 `审核清单.md`。

原 12 个封存题仍未运行，不能在本轮扩充中用其分数选数据。

重新生成时使用新文件和新输出目录，避免覆盖本次证据：

```bash
cd /Users/tsaiyuan/Desktop/projects/QuantPilot
node --import tsx ../qwen-agent-project/finetune/scripts/expand_execution_tasks.mts \
  ../qwen-agent-project/finetune/outputs/execution-v2-expansion-tasks-02.json 16
node --import tsx ../qwen-agent-project/finetune/scripts/collect_execution_v2.mts \
  "$PWD" ../qwen-agent-project/finetune/outputs/execution-v2-expansion-02 teacher train \
  ../qwen-agent-project/finetune/outputs/execution-v2-expansion-tasks-02.json

cd ../qwen-agent-project/finetune
uv run python scripts/export_execution_sft.py \
  --episodes outputs/execution-v2-expansion-02 \
  --output data/processed/quantpilot-execution-v2-extra-02 --max-tokens 4096
uv run python scripts/merge_execution_sft.py \
  --base data/processed/quantpilot-execution-v2 \
  --extra data/processed/quantpilot-execution-v2-extra-02 \
  --frozen-manifest outputs/execution-v2-frozen-03/task-manifest.json \
  --output data/processed/quantpilot-execution-v2-expanded-02 --max-tokens 4096
```

准备数据不启动微调。下一轮从底座新建执行 LoRA，使用扩充版训练配置；旧 `short128` 配置仍指向旧数据。训练后先比较固定开发任务与原验证集，再按已冻结的方案验收。

## step256 开发评测实测（2026-12-02）

扩充版训练在约316个微批处主动中断，评测使用单独保留的第256微批检查点（64次参数更新，验证损失0.005），不包含后续未保存更新。

同输入、工具、实现和验收规则下，底座通过1/6、失败率83.33%；微调后通过5/6、失败率16.67%，修复4题、回退0题，通过率增加66.67个百分点。证据见 [step256-dev](../experiments/quantpilot-execution-v2-expansion/step256-dev)。这是六个合成开发任务的诊断结果，不能换算成生产收益或封存验收结果。

唯一失败是多文件任务完成不全：模型读取了page.tsx与globals.css，正确追加桌面媒体规则，然后只提交globals.css；主标题仍为“冻结研究摘要”，没有改成用户要求的“估值对比 · 研究面板 21”。响应式约束、财务内容和布局保持正确，当前严格失败不是CSS排版误判。

后续已冻结step256并完成12个封存任务的底座/微调对比，结果为0/12到8/12，详见[step256实验报告](quantpilot-execution-step256-report.md)。若之后继续训练，可补“先改CSS再改标题”“先读两文件再逐一写入”“提交前核对全部请求项”的实际成功轨迹；新增内容应来自独立训练实例，开发失败题继续保留为回归，不直接复制进训练。

扩充版入口为 `finetune/configs/quantpilot-execution-v2-expanded-512.yaml`：512 个微批、128 次参数更新，batch size 1、学习率 1e-5、rank 8、梯度检查点及 mask_prompt。输出使用独立 adapter 目录。训练量增加是为了覆盖新数据，不代表已有收益证据；数据和更新预算都变化时，不能把差异单独归因为数据数量。

```bash
cd /Users/tsaiyuan/Desktop/projects/qwen-agent-project/finetune
mkdir -p outputs/logs
set -o pipefail
env -u VIRTUAL_ENV uv run mlx_lm.lora \
  --config configs/quantpilot-execution-v2-expanded-512.yaml \
  2>&1 | tee outputs/logs/quantpilot-execution-v2-expanded-512.log
```
