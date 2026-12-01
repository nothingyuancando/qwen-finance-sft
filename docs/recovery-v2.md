# 首轮退化后的工具调用短程实验

2026-11-30：首轮公开测试中，财务数值题由16/50降为2/50，完整工具调用由48/81降为37/81。逐题记录显示数值输出重复、函数名拼写错误和参数重复生成；另有严格字符串评分导致语义等价参数可能被判错的案例，因此必须结合逐题结果解释。根因尚未确定，不把学习率或混合数据直接认定为原因。

审计文件在本机 `finetune/outputs/evals/research-full-01/audit.json`，包含成对退化样例和正误转换计数。第一版权重、数据与报告均保留。

## 第二版准备

已从 research-v1 提取 ToolACE：训练1500、验证100、测试100，保持原划分和来源记录。正式 QuantPilot 中文业务数据仍未构建。

配置 `finetune/configs/tool-pilot-v2.yaml`：学习率由1e-4降至1e-5，50步，每10步验证与保存；其余主要 LoRA 设置保持rank16、8层、batch1、梯度累积4、2048 tokens。此方案同时改变数据混合与学习率/步数，属于恢复试验，不能用其结果归因到单一因素。

从原始底座开始，不加载或续训第一版 adapter：

```bash
cd finetune
uv run mlx_lm.lora --config configs/tool-pilot-v2.yaml
```

不要使用 `--resume-adapter-file`。新输出 `outputs/adapters/qwen3-4b-tool-pilot-v2/`，不会覆盖第一版。

根据验证集表现观察是否继续训练，选择checkpoint也只使用验证集。训练loss降低不代表任务改善。可先在验证集跑组件评测：

```bash
uv run python scripts/evaluate_research.py --data data/processed/research-v1/valid.jsonl --compare-adapter outputs/adapters/qwen3-4b-tool-pilot-v2 --output outputs/evals/tool-v2-valid-01
```

确认方案后，在原始完整150题上检查工具任务与财务计算回归：

```bash
uv run python scripts/evaluate_research.py --compare-adapter outputs/adapters/qwen3-4b-tool-pilot-v2 --output outputs/evals/tool-v2-test-01
```

原测试集已经用于诊断；反复根据它调参后，只能作为开发回归集。最终泛化声明需要新建独立QuantPilot业务测试集。

## 尚待排查

核对模板监督区间、完整训练日志与验证趋势、数值答案口径及公开数据标注噪声。当前Qwen模板在训练目标中插入空think块，评测前缀也插入空think块，不能仅因训练API未显式传enable_thinking就认定模板不一致。应先比较实际token序列和监督边界，再修改训练实现。
