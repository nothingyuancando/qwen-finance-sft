# 金融执行微调数据 v3

本文保留首版v3数据准备记录。该版已训练，随后发现部分首读标注缺少观测依据；新训练应使用[修正版v3.1](execution-v3-evaluation.md)，不要继续追加原v3数据。旧16题已用于方案设计，只能继续作开发回归，不能再称为下一版未见验收。

## 已完成数据

- 新建122个合成专家任务实例，104训练、18验证，全部真实执行工具并通过源码/财务内容、Next构建与静态HTML检查。
- 新增384条训练动作、66条验证动作；成对任务共享的10条首次读取记录去重。
- 保留旧408条训练、18条验证，最终 **792训练/84验证**，覆盖15类任务。训练/验证按任务实例分开，无完全相同输入重叠。
- 最长3510 token，配置3584，无截断。`mask_prompt: true`只监督最后正确动作，注入错误只留在上下文。

新增内容包括：移动端/桌面范围、双文案、跨组件及三文件完整交付、常量绑定、原位CSS、带类型的声明、错误后的完整修饰符恢复、无需修改与需要修复的条件判断。

编辑顺序包含逐文件读写、逆序编辑、先读所有文件再逐项写入。只读/修复对照使用相同请求但不同当前源码，明确“未满足则修复，已满足则不改”，首次读取保持一致，后续动作由实际观察区分。

标签来自确定性专家策略和真实生产工具，不是线上用户或教师模型采样。财务输入仍是合成fixture。没有把原16个测试实例复制成训练记录；但其失败参与了方案设计，因此没有独立验收意义。下一版应另编验收。

## 最终入口

`datasets/processed/quantpilot-execution-v3-final/{train,valid}.jsonl`，数量、类别及长度见同目录`report.json`。

有效证据：`finetune/outputs/execution-v3-combined-final-01/`。其目录链接指向实际执行的主体轨迹和重新明确条件后的决策轨迹，不修改旧请求或回包。

训练从同一底座新建LoRA，不续训step256：保持rank8、最后8层、学习率1e-5、累积4、梯度检查点。先做256微批/64次更新，对照旧版的更新预算；约遍历792条动作的0.32遍，不是完整训练或256轮。未据此承诺显著提升。

MLX验证批次会随机排列，不能靠文件前16条保证任务覆盖。因此配置在开始和结束时各跑完整84条验证；验证阶段会比原18条耗时。不同验证集的loss不能直接横比，业务判断仍用固定任务对比。

```bash
cd /Users/tsaiyuan/Desktop/projects/qwen-agent-project/finetune
mkdir -p outputs/logs
set -o pipefail
env -u VIRTUAL_ENV uv run mlx_lm.lora \
  --config configs/quantpilot-execution-v3-pilot256.yaml \
  2>&1 | tee outputs/logs/quantpilot-execution-v3-pilot256.log
```

adapter独立保存到`outputs/adapters/qwen3-8b-execution-v3-pilot256`，旧检查点不变。跑完先比较固定开发/历史回归的通过、漏项、错误重复和原能力退化，再决定训练量或数据混合比例。
