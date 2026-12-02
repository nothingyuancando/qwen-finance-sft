# v3 pilot256 实测与标注修正

本文保留当时的 v3 结果和修正记录。修正版现已训练并完成评测，见 [v3.1 实测报告](execution-v3p1-evaluation.md)。

2026-12-02，v3完成256微批/64次更新，最终84条验证loss为0.034，初始1.043。检查点SHA见[训练记录](../experiments/quantpilot-execution-v3-pilot256/training-summary.json)。训练数据和权重均按实际使用版本保留，未改写原实验。

| 固定任务 | 底座本轮复测 | v2历史检查点 | v3本轮 |
|---|---:|---:|---:|
| 原同类12题 | 0/12 | 8/12 | 8/12 |
| 迁移回归16题 | 5/16 | 2/16 | 6/16 |

底座逐题通过结果复现，输入、任务和运行时源码与历史一致。旧adapter成绩复用历史记录，未伪称重新运行旧模型。v3相对v2修复4题、完整任务回退0题：两题移动端、两题无需编辑后的正确提交。常量绑定保留通过；双文案、跨组件、三文件、原位CSS和带类型声明仍失败。迁移回归上仅比底座多1题，不能描述为广泛能力大幅提升。

16题已经用于v3课程设计，本轮属于开发/历史回归，不是未见泛化验收。不同验证集的loss不能直接与v2的0.005横比。完整结果见[机器可读对比](../experiments/quantpilot-execution-v3-pilot256)。

## 确认的标注问题

原采集器在首次查询时用了`referencePlan.symbol`。某些用户请求并未提供函数名，也没有先读取源码，标注器却给出`CashflowReport0`这样的锚点。真实工具确实能执行成功，但模型当时没有获取这个标识符的依据。

本轮失败中，模型反复查询`CashflowStatement`或`SolvencyObservation`等猜测的函数名，直到轮次耗尽。这与上述标注缺陷相符，但尚未证明它是全部失败的原因。原门禁只验证动作成功和任务结果，缺少“监督目标的信息在当前输入中是否可观察”检查，这是数据构造需要修正的问题。

审计v3发现88条训练、10条验证目标有此类问题，其中32条训练来自继承的旧数据。逐token平均loss低并不能保证少量关键标识符正确。

## 已完成修正，尚未训练

1. 读取TSX先使用通用`export/const`锚点，CSS先通用读取，看到真实源码后再使用具体符号。
2. 导出器增加可观察性门禁：查询锚点和编辑符号需在用户请求/工具观察中有依据，通用语法锚点例外；不把参考计划或元数据当作模型已知信息。
3. 重新执行122条新增轨迹，全部通过真实工具、源码/财务保护、Next构建和静态HTML检查。
4. 继承旧数据时移除32条不可观察目标，保留有效后续动作；历史错误上下文仍被mask，不作为监督目标。

修正版为`datasets/processed/quantpilot-execution-v3p1-grounded/`，**760训练/84验证**，最长3518 token，上限3584，无截断。全部保留目标通过新增门禁。原v3数据和当前模型不变，修正版未训练，不宣称已改善。

不建议在有缺陷的原v3数据上继续追加。下一次应从同一底座用修正版做相同64次更新对照：

```bash
cd /Users/tsaiyuan/Desktop/projects/qwen-agent-project/finetune
mkdir -p outputs/logs
set -o pipefail
env -u VIRTUAL_ENV uv run mlx_lm.lora \
  --config configs/quantpilot-execution-v3p1-grounded256.yaml \
  2>&1 | tee outputs/logs/quantpilot-execution-v3p1-grounded256.log
```

同预算修正对照后，再决定训练量或数据混合，不先把问题归因于模型大小或简单增加样本。需要另编新的独立验收任务评估泛化。
