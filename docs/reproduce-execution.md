# 复现执行 LoRA 与验收

## 版本与环境

原实验：M4 Pro、24GB、macOS15.5、Python3.12.15、Node22.23.3；MLX0.32.5、mlx-lm0.32.2。Python版本以`finetune/uv.lock`锁定，实际记录见[environment.json](../experiments/release-step256/environment.json)。训练及模型推理需要Apple Silicon/Metal，离线演示不需要。

- 基座`mlx-community/Qwen3-8B-4bit`，revision `545dc4251c05440727734bcd94334791f6ab0192`。
- QuantPilot revision `8efd03c5de2a9fd741be9a14699529d5416f3576`，60个可达运行时源文件及npm锁文件SHA见[quantpilot-lock.json](../experiments/release-step256/quantpilot-lock.json)。
- 执行step256的权重SHA、64次参数更新及验证损失见[检查点记录](../experiments/quantpilot-execution-v2-expansion/step256-heldout/checkpoint.json)。
- 训练408条动作/验证18条。实际训练内容与顺序指纹见[training-content.json](../experiments/release-step256/training-content.json)。

这些版本对应本轮已执行的记录；不是“安装最新版”。主项目其他未提交改动不属于60个运行时文件，未发布它们。

## 冷启动

以下在全新的工作目录执行，两个仓库为同级目录。不要在已有未提交改动的QuantPilot上切换提交。

```bash
git clone https://github.com/nothingyuancando/qwen-finance-sft.git
git -C qwen-finance-sft checkout --detach execution-step256-repro-v1.1
git clone https://github.com/nothingyuancando/QuantPilot.git QuantPilot-runtime
git -C QuantPilot-runtime checkout --detach 8efd03c5de2a9fd741be9a14699529d5416f3576
(cd QuantPilot-runtime && npm ci)

cd qwen-finance-sft
mkdir -p models datasets/processed finetune/outputs
cd finetune
uv sync --frozen
env -u VIRTUAL_ENV uv run python scripts/download_pinned_model.py
QP_RUNTIME="$(cd ../../QuantPilot-runtime && pwd)"
env -u VIRTUAL_ENV uv run python scripts/release_doctor.py --quantpilot "$QP_RUNTIME"
```

`finetune/models`和`finetune/data`是到根目录的相对软链接，所以先建立根目录资源目录。基座下载需要网络与数GB磁盘；不会调用付费模型API。工具fixture路径不要求启动QuantPilot完整Web服务、市场数据服务或数据库。

doctor检查60个运行时文件、npm锁和本地模型配置；它不更改QuantPilot源代码，也不杀掉用户的服务。此检查覆盖静态运行时import/export闭包及fixture源，未宣称覆盖所有动态外部服务。

## 重建数据

```bash
env -u VIRTUAL_ENV uv run python scripts/prepare_execution_release.py \
  --quantpilot "$QP_RUNTIME" --output outputs/reproduce-01
```

该命令依次执行：原30条专家轨迹 → 新96条训练轨迹 → 成功动作过滤及去重 → 合并408/18 → 真实tokenizer和mask检查 → 内容指纹校验。每个任务均实际调用生产工具并做产物/Next构建检查，因此会花时间。它不开始训练，也不读取新验收参考动作。

后续审计发现原实验存在部分不可观察的首读锚点。历史重建工具显式使用`--historical-unobserved-ok`还原原记录，不应把历史数据当作新训练建议；新导出默认拦截该问题，见[v3修正](execution-v3-evaluation.md)。

原始轨迹为人工编写策略执行的合成业务任务，不是线上用户日志或教师模型采样。财务数字为fixture。参考策略先通过工具读取真实SHA，失败动作只作后续恢复的上下文。

`reproduction-check.json`必须是`content_matches: true`。内容指纹计算`messages + tools`及行顺序，不含`_meta`的轨迹时间戳。完整证据文件SHA会变化，这是预期；训练输入必须相同。已有一次完整重建126条轨迹、408/18内容匹配的[实测记录](../experiments/release-step256/data-reproduction.json)。这不等于声称在全新机器上重训权重逐位相同。

## 重训检查点

确认输出adapter目录尚未使用：

```bash
mkdir -p outputs/logs
set -o pipefail
env -u VIRTUAL_ENV uv run mlx_lm.lora \
  --config configs/quantpilot-execution-v2-reproduce-step256.yaml \
  --data outputs/reproduce-01/data \
  2>&1 | tee outputs/logs/execution-reproduce-step256.log
```

256微批、累积4，即64次参数更新，约0.63遍408条动作；不是256个epoch。从同一底座新建LoRA，不加载parser adapter，也不从中断状态恢复优化器。原训练计划512微批，在约316处中断，评测选择已保存的256检查点。常数学习率使这里复现相同训练前缀；Metal重训数值和权重不保证逐位相同。

`mask_prompt: true`不能关闭，否则会把历史错误动作也纳入监督。最长样本2859，上限3072，不采用截断。不要用低验证损失替代业务验收。

## 成对评测

关闭你手工启动的18089端口模型服务，再运行：

```bash
env -u VIRTUAL_ENV uv run python scripts/run_execution_eval.py \
  --quantpilot "$QP_RUNTIME" \
  --adapter outputs/adapters/qwen3-8b-execution-reproduce-step256 \
  --suite regression --output outputs/evals/reproduce-regression-01

env -u VIRTUAL_ENV uv run python scripts/run_execution_eval.py \
  --quantpilot "$QP_RUNTIME" \
  --adapter outputs/adapters/qwen3-8b-execution-reproduce-step256 \
  --suite transfer --output outputs/evals/reproduce-transfer-01
```

`regression`为已报告的历史12题；`transfer`为新8类16题。脚本拥有自己的MLX服务进程组，保留服务日志，结束后关闭；端口已有服务时拒绝开始，不关闭其他进程。底座请求裸模型路径，adapter请求`default_model`，防止指定裸路径意外绕过adapter。

主指标是完整任务通过/失败、修复和回退，输出`comparison.json`。同时保留每题请求/工具轨迹、校验和构建证据。`performance.json`记录执行阶段时间和token；不是纯GPU吞吐基准，早失败可能更快，后台构建也影响时延。

`PROVIDER_ERROR`或harness异常使整个比较无效，不把断连算成模型能力差异，不只重试失败题。输出目录须为新目录，避免历史结果混淆。

## 离线演示与检查

```bash
# 根目录执行，不需要MLX或权重
python3 -m http.server 18764 --bind 127.0.0.1
# 打开 http://127.0.0.1:18764/demo/execution/
```

静态证据可重建HTML：

```bash
python3 finetune/scripts/build_execution_demo.py \
  --from-bundle demo/execution/evidence.json \
  --output demo/execution/index.html --overwrite
```

前端HTML/JS语法、证据与CSS断点可检查；本次浏览器访问宿主不可用，原生应用未授予控制权限，未完成自动截图/视觉验收，不声称已有浏览器QA通过记录。

```bash
cd finetune
make release-check QP_RUNTIME="$QP_RUNTIME"
uv run python scripts/check_public_assets.py
```

原权重、完整训练数据与轨迹未入Git。没有公开可直接下载的adapter权重；其他机器需按配方重训，或由权重所有者另行提供并核对SHA。模型与上游依赖遵循其各自使用条件。
