# 1.7B 金融任务快速实验

这是可运行的短程工程试验，不是完整规划v1.1的正式验收：冻结行情快照 → 指标计算 → 模板HTML页面 → 验收／修复。模型固定为Qwen3-1.7B 4-bit，不接受8B配置。

## 能得到的结果

- Base、SFT、继续SFT、GRPO、DAPO组合五组的任务成功率。
- 预置参数错误的恢复成功率。
- 各自成功任务和共同成功任务的工具调用成本、模型失败数、生成Token。
- SFT监督输出token/s、实际更新、训练耗时、MLX峰值内存。
- RL原始采样组、生成Token、实际更新与是否仍为原SFT权重。
- 可选四个DAPO单项消融；只有组合对照不能称为完成逐项消融。

该环境使用QuantPilot真实 `quant_api_get` 与核心工具执行器的参数、时点和质量检查，传输层回放真实采集响应。计算和HTML编译工具为本仓库新增的有限工具，不是全部QuantPilot金融工具。

页面由固定HTML/CSS/折线图编译器生成，验证数值、来源、布局、数据表和产物哈希；不执行Next构建、真实Mission、完整阶段Context Engine或视觉验收，也不宣称模型自由编写了全部页面源码。

## 快版规模

默认从本地市场服务采集6个证券的日线，固定daily、无复权、指定结束日及limit=6，保存原始响应。数据不可用时直接报错，不自动替换合成行情。

| 分区 | 任务数 | 说明 |
|---|---:|---|
| 训练 | 16 | 2个证券×4种指标×普通/预置错误 |
| SFT验证 | 4 | 第3个证券×4种指标 |
| 开发 | 8 | 验证证券的普通/恢复变体；不独立于验证来源 |
| 留出候选 | 12 | 另外3个证券×4种指标，半数带预置Schema错误 |

指标为区间涨跌幅、平均收盘价、正数形式的最大回撤幅度、末日收盘价。计算使用Decimal，验收用独立浮点公式与固定容差复算。

参考轨迹经真实API校验及HTML验收后导出64条SFT训练动作、16条验证动作。它们是新采集快照上的脚本参考操作，不是实际用户日志，也不是原有760条页面训练数据的替代统计。

默认正式SFT16次更新、有效batch4，对64条动作约一个epoch；profile另做2次更新只查资源，不作为主SFT初始化。GRPO及组合各2个原始组×4条轨迹，最多2次有效参数更新；继续SFT额外2次更新。原始采样数相同，实际Token和更新数可能不同，不能称为等FLOPs。

8题快版用前两个留出证券，每种指标各两题，其中4题恢复；证券不与训练重合，但指标、表达和页面模板高度共享，只有同域小规模诊断意义。结果可能不升反降。零更新必须记录，不能称为RL已经改善。

工具观察采用显式 `close_only_v1` 投影，保留全部6条日期／收盘价、单位、来源收据、数据质量及嵌套警告；明确列出省略的OHLC、供应商调试等字段。完整生产响应另存工具轨迹，原始快照不变。SFT与在线推理使用同一投影，不能训练时压缩、推理时又传全量元数据。长度检查仍保留，不静默截断。

## 一次运行

先保证QuantPilot市场服务可用。若它尚未运行，在单独终端执行：

```bash
cd /Users/tsaiyuan/Desktop/projects/QuantPilot
npm run dev:market
```

保持该终端运行。另一个终端执行 `curl -fsS http://127.0.0.1:8000/health`，确认返回 `{"status":"ok","service":"quantpilot-market-data"}` 后再启动实验。脚本会在创建新结果目录前检查此服务，且本地采集不经过环境代理。端口拒绝连接时训练尚未开始；已产生的旧失败目录保留，重试换新目录即可，不必重新下载模型。

在实验终端执行：

```bash
cd /Users/tsaiyuan/Desktop/projects/qwen-agent-project/finetune
uv sync --frozen

env -u VIRTUAL_ENV uv run python scripts/parser_lab_cli.py download --model 1.7b

# 必须使用不存在的新目录。只有用户执行这条命令才会开始训练。
env -u VIRTUAL_ENV uv run python -u scripts/finance_quick.py suite \
  --run outputs/finance-17-quick-01 \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --updates 16 --groups 2 --limit 8
```

顺序执行：真实采集与参考验证 → 两次更新profile → Base开发评测 → SFT → SFT开发评测 → 继续SFT → GRPO → 组合 → 冻结候选 → 五组8题留出评测 → 汇总。

如果SFT开发为0/4，停止在RL之前，保留错误和预算；先检查轨迹，再用新目录修改SFT更新预算，不能通过放宽留出要求“修复分数”。该0/4停止规则只是工程保护，不代表通过了完整规划的正式门槛。

所有阶段是独立进程，一次仅驻留一个模型。模型版本、数据、配置和实现SHA都会检查；准备后改文件需要新建实验。冻结后同一候选不覆盖已完成的验收目录。

## 单项消融

若需要四项单独效果，使用新目录并加 `--ablations`，候选从5个增加到9个：

```bash
env -u VIRTUAL_ENV uv run python -u scripts/finance_quick.py suite \
  --run outputs/finance-17-ablation-01 \
  --quantpilot /Users/tsaiyuan/Desktop/projects/QuantPilot \
  --updates 16 --groups 2 --limit 8 --ablations
```

会额外训练和评测 `clip_higher / dynamic / token_loss / overlong`，每条件仍只用8条原始轨迹。如此短的预算只适合发现实现问题和初步趋势，不证明长期稳定性或机制普遍有效。三个错误惩罚系数的正式实验不包含在这个命令中。

需要更多预算时，另建目录使用 `--updates 32 --groups 8 --limit 12`；不要根据已经看过的8题反复调参后，再把同一套题包装为全新验收。

## 已采集数据后的长度修复

旧版在profile遇到 `4143 tokens exceeds 4096` 时还未启动模型训练。保留旧目录，用新版本复用原始快照重新导出参考动作，无需重新取数或下载权重：

```bash
env -u VIRTUAL_ENV uv run python -u scripts/finance_quick.py suite \
  --run outputs/finance-17-quick-03 \
  --reuse-data outputs/finance-17-quick-02 \
  --updates 16 --groups 2 --limit 8
```

`--reuse-data` 接受原运行目录，校验原plan中快照／原始响应SHA并记录继承来源；不要求实时市场服务在线。若原运行已冻结或使用最终验收，则拒绝把同一套题重新包装为新留出。需要逐步运行时，也可先用 `prepare --reuse-data ...`，后续按下节执行。

## 分阶段命令

准备成功后可逐条执行；不要重复已完成的阶段或覆盖结果目录。

```bash
RUN=outputs/finance-17-manual-01

env -u VIRTUAL_ENV uv run python scripts/finance_quick.py prepare --run "$RUN" --updates 16 --groups 2
env -u VIRTUAL_ENV uv run python scripts/finance_quick.py profile --run "$RUN"
env -u VIRTUAL_ENV uv run python scripts/finance_quick.py evaluate --run "$RUN" --name base --split dev --limit 4
env -u VIRTUAL_ENV uv run python scripts/finance_quick.py sft --run "$RUN"
env -u VIRTUAL_ENV uv run python scripts/finance_quick.py evaluate --run "$RUN" --name sft --split dev --limit 4
# 确认SFT开发并非0/4后再继续。
env -u VIRTUAL_ENV uv run python scripts/finance_quick.py continued --run "$RUN"
env -u VIRTUAL_ENV uv run python scripts/finance_quick.py rl --run "$RUN" --variant grpo
env -u VIRTUAL_ENV uv run python scripts/finance_quick.py rl --run "$RUN" --variant dapo
env -u VIRTUAL_ENV uv run python scripts/finance_quick.py freeze --run "$RUN" --limit 8
for candidate in base sft continued grpo dapo; do
  env -u VIRTUAL_ENV uv run python scripts/finance_quick.py evaluate \
    --run "$RUN" --name "$candidate" --split acceptance --limit 8 || break
done
env -u VIRTUAL_ENV uv run python scripts/finance_quick.py report --run "$RUN"
```

## 输出

`comparison/metrics.csv` 和 `comparison/comparison.json` 提供各组的：

| 内容 | 字段 |
|---|---|
| N与完整成功率 | `tasks` / `task_success_rate` |
| 恢复题数与恢复成功率 | `recovery_tasks` / `recovery_success_rate` |
| 相对Base/SFT的百分点变化 | `success_change_vs_base_pp` / `success_change_vs_sft_pp` |
| 相对SFT的恢复变化、新增通过和回退 | `recovery_change_vs_sft_pp` / `fixed_vs_sft` / `regressed_vs_sft` |
| 自身／共同成功任务的调用 | `mean_calls_success` / `mean_calls_common_success`，同时看共同任务数 |
| 训练时间与MLX峰值字节 | `training_seconds` / `training_mlx_peak_memory_bytes` |
| SFT监督输出吞吐 | `supervised_output_tokens_per_second`，不是全部输入Token吞吐 |
| 实际参数更新 | `actual_updates` |
| RL无更新 | `checkpoint_is_unchanged_sft` |

若没有成功任务，成功任务平均成本为null。不要将其写成0次调用。完整轨迹、工具返回和HTML都在每个评测目录的 `episodes/`，可直接打开通过任务的 `report.html` 查看。

未做真实1.7B耗时实测，不承诺完成分钟数；先看profile和开发评测日志。此入口本身不自动下载或调用其他参数规模的模型。
