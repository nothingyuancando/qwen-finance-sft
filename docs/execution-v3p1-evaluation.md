# 修正版 v3.1：同预算训练与完整任务评测

修正版已完成训练和两组完整任务评测。结论：修正后的数据在当前开发回归中有效，尚需新的独立任务验收泛化。评测对象是 QuantPilot 金融页面生成、编辑与恢复链路中的工具执行能力，不代表金融研究准确率。

## 训练与数据身份

- 底座：Qwen3-8B-4bit；MLX-LM LoRA，最后 8 层，rank 8，scale 16，dropout 0.05。
- 数据：760 条训练、84 条验证；与已发布修正版数据哈希完全一致。
- 学习率 `1e-5`，batch 1，累积 4，256 微批，即 64 次参数更新；最大序列 3584，屏蔽提示词损失，开启梯度检查点。
- 从底座新建适配器，未续训旧 v3。可训练参数约 485 万，占模型参数 0.059%。
- 同一修正验证集的 loss 从 1.022 降至 0.025，最后一次报告训练 loss 为 0.017。不同版本验证集有变化，不据此横比新旧能力。
- `adapters.safetensors` 与第 256 步文件一致，SHA256 为 `4543f01bed64ce853ebe7041ae179a03c7a27476730bf96a4ec042307c4ac902`。
- 原始日志没有可靠记录完整训练耗时或峰值内存，不补造资源指标。

配置、数据哈希、检查点哈希及结果摘要见 [实验记录](../experiments/quantpilot-execution-v3p1-grounded256)。权重与原始运行轨迹保留在本地，不纳入 Git。

## 完整任务结果

| 固定测试集 | 本轮底座 | 上版 v3 历史记录 | 本轮 v3.1 | 相对底座通过率变化 |
|---|---:|---:|---:|---:|
| 原同类 12 题 | 0/12（0%） | 8/12（66.67%） | **9/12（75%）** | +75 个百分点 |
| 迁移开发回归 16 题 | 5/16（31.25%） | 6/16（37.5%） | **11/16（68.75%）** | +37.5 个百分点 |

12 题相对上版新增通过 1 题，16 题新增通过 5 题，合计修复 6 题、回退 0 题。相对底座，16 题修复 7 题、回退 1 题；该回退在上版 v3 已经存在。不能混淆“相对底座”和“相对上版”的回退口径。

本轮重新运行了两组的底座和 v3.1，完整配对均通过基础设施错误检查。上版 v3 复用历史执行结果；复用前校验初始模型消息、工具定义、任务清单、源码哈希及运行设置一致，并确认本轮底座逐题通过结果与历史一致。

通过条件包括真实工具执行、正确提交、限定源码/CSS 合约及财务数据保护；满足前置检查后执行 Next 构建和静态 HTML 验证。不是仅检查 JSON 或模型自述，也未包含浏览器视觉验收或完整生产研究任务。16 题已用于数据设计，属于开发回归，不能表述为未见任务泛化成绩。

## 改善与剩余失败

新增通过的 6 题：

- 跨组件修改 2 题。
- 三文件交付 1 题。
- 带类型声明修改 2 题。
- 原同类中的声明恢复 1 题。

典型成功：`transfer-component_boundary-0` 用 5 轮完成，三文件任务 `transfer-three_file_delivery-0` 用 7 轮完成，均通过构建和产物验收。原同类过期读取与选择器恢复能力保留。

迁移回归还剩 5 题失败，记录见 [失败摘要](../experiments/quantpilot-execution-v3p1-grounded256/transfer-failure-cases.json)：

1. 两道标题/副标题任务：已用通用锚点读到真实源码，却将 `export` 当成声明名，以 `symbol="export"`、`replacement="export"` 反复编辑，遇到目标不存在也未修正。
2. 两道原位 CSS 任务：`kind="css_rule"` 使用 `symbol` 字段，缺少工具要求的 `selector`，在执行前被参数校验拦截；模型反复提交相同错误参数。
3. 第二道三文件任务：组件与样式修改有成功，但页面替换未保留原声明身份，反复出现 `SEMANTIC_REPLACEMENT_IDENTITY_MISMATCH`，未完整交付。

原 12 题还剩两道多文件修改与一道声明恢复失败。新增三文件成功不代表全部多文件任务都已解决。

16 题执行阶段中位耗时：底座约 17.13 秒，v3.1 约 14.12 秒；输出 token 合计分别为 14792、13459。该耗时不含 Next 构建，包含工具开销与失败重试，不能当成纯推理加速比。性能原始摘要已保留。

## 判断与下一步

同预算下，修正数据后完整任务通过数增加，支持优先改善监督数据；但同时发生了目标过滤、重新采集及训练样本数变化，单次试验不能证明某一修正独立贡献了全部收益。仍未做多随机种子或学习率/rank 的系统消融。

保留当前检查点为后续比较基准，不直接追加训练。下一轮应先针对已读源码后的正确符号定位、`css_rule.selector` 参数和错误反馈恢复、声明身份保留补充真实执行对照；冻结方案后，再用新的独立完整任务验收。不要将当前开发题改写成训练样本后继续称其为独立验收。

## 本轮评测命令

在 `finetune/` 下执行；输出目录必须不存在，重跑请换新后缀：

```bash
env -u VIRTUAL_ENV uv run python scripts/run_execution_eval.py \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --adapter outputs/adapters/qwen3-8b-execution-v3p1-grounded256 \
  --suite transfer --output outputs/evals/execution-v3p1-grounded256-transfer-01

env -u VIRTUAL_ENV uv run python scripts/run_execution_eval.py \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --adapter outputs/adapters/qwen3-8b-execution-v3p1-grounded256 \
  --suite regression --output outputs/evals/execution-v3p1-grounded256-regression-01
```

运行器独占启动本地模型服务，依次测试底座与适配器并自动关闭自身服务；两组须串行运行。
