# QuantPilot 迁移验收 v1

16个合成任务，8类各2题，训练前未使用；已于2026-12-02冻结并执行。原同类12题保留为历史回归。该新集同样只有16题，不代表生产流量分布。

| 类别 | 检查内容 |
|---|---|
| mobile_scope | 只改小屏，桌面保持原样 |
| title_and_subtitle | 同时完成两项文案修改 |
| component_boundary | 标题在子组件、备注在页面 |
| three_file_delivery | 页面、组件和移动端样式三文件组合 |
| constant_binding | 修改绑定常量，保留const和JSX引用 |
| in_place_css | 原位修改重复选择器中的顶层规则，不新增覆盖 |
| typed_signature | 保留命名导出、async、参数解构和类型 |
| already_satisfied | 已满足要求，仅只读核对后提交，不制造编辑 |

`task-manifest.json`含初始文件、用户请求、目标合同和参考动作。参考动作只做可完成性检查，**不传给模型、不进入SFT**。只读任务明确允许不写入，生产引擎关闭该类任务的“提交前必须写入”约束；两个模型使用相同设置和系统说明。

参考策略16/16实际执行和构建通过后冻结协议，再运行底座/step256，固定温度0、关闭thinking、16轮、每轮1400 token、总生成预算24000、引擎超时240秒。不同套件的预算不同，不将本套与旧12题直接横向归因。

严格合同采用源码AST与限定CSS规范化比较、财务JSON/配置保护、真实构建与静态HTML；不是浏览器等价证明。整题通过要求所有条件满足，基础设施失败使整组比较无效。

## 已执行结果

底座 **5/16**，step256 **2/16**，修复0题、回退3题。详见[迁移报告](../../docs/transfer-v1-report.md)和[机器可读证据](../../experiments/quantpilot-transfer-v1)。没有因负面结果修改合同或分数。

本套已用于分析，后续可作为历史迁移回归；不能改训练后再次称为未见验收集。下一轮应另建独立验收合同。

```bash
# finetune目录，脚本自管模型服务；需要空闲18089端口
uv run python scripts/run_execution_eval.py \
  --quantpilot "$QP_RUNTIME" --suite transfer \
  --adapter outputs/adapters/qwen3-8b-quantpilot-execution-v2-expanded-step256 \
  --output outputs/evals/transfer-replay-02
```
