# QuantPilot 第三轮训练对照计划

制定日期：2026年12月1日。实验尚未运行，本页先固定预期、变量与判断规则；用户查看验证结果后再决定后续参数。所有训练从原始8B量化底座开始，保留v2权重，不自动续训或启动下一组。

## 预期与变量

| 对照 | 唯一计划变化 | 预期 | 不能据此声称什么 |
|---|---|---|---|
| v2 short64与A | 训练数据由v2改为v3；训练预算同为64微批 | 日期区间、成分股筛选改善，其他能力不明显退化 | 数据组成与抽样序列同时改变，不能把收益全归因于某种表达 |
| A与B | 64增至256微批，学习率都为1e-5 | 更充分学习v3，严格正确、日期和股票池相关指标改善 | 单seed结果不代表所有随机种子稳定改善 |
| 可选C | 在B预算下将学习率减为5e-6 | 仅当B退化或不稳定时检验更小学习率 | 本轮不自动安排，也不预先判定它更好 |

固定8B底座、v3训练/验证文件、seed42、rank8、8层、batch1、累积4、3072长度、gradient checkpointing、每32微批验证8batch并保存。A为16次参数更新，B为64次；两者都不是完整epoch。推理固定temperature0、关闭thinking、max_tokens1000。

主指标为验证集整条严格匹配。次指标为明确日期区间子集、股票池筛选子集的整条匹配和各字段正确，以及由对变错的逐题清单。兼容性得分只是附加诊断，不能替代严格主指标。

## 先执行A

所有命令在finetune目录执行。输出按实验分目录，已有目录拒绝覆盖。首次训练前会保存protocol.json，记录数据SHA、完整配置和预期；训练日志和adapter一起保存。

```bash
cd /Users/tsaiyuan/Desktop/projects/qwen-agent-project/finetune
uv run python scripts/run_parser_trial.py --trial a --stage train
uv run python scripts/run_parser_trial.py --trial a --stage evaluate
```

A验证共392次生成。为比较数据改进，再把原v2 adapter放到同一份v3验证集评测一次：

```bash
uv run python scripts/evaluate_research.py \
  --model models/Qwen3-8B-4bit \
  --data data/processed/quantpilot-parser-v3/valid.jsonl \
  --adapter outputs/adapters/qwen3-8b-quantpilot-v2-short64 \
  --max-tokens 1000 --output outputs/evals/v3-valid-reference-v2-short64
```

如果该目录已经存在且是同条件的完整评测，可直接复用；分析器检查测试哈希、模型、生成参数和逐题顺序。不要拿旧320题分数直接与新392题分数比较。

生成A与旧版的分析：

```bash
uv run python scripts/compare_parser_trials.py \
  --before outputs/evals/v3-valid-reference-v2-short64 \
  --after outputs/trials/v3-a-64/validation \
  --output outputs/trials/v3-a-64/data-effect.json
```

## 看完A再决定是否运行B

不自动连续启动B。运行前先审阅A报告中的日期、股票池和回归案例；若存在标签问题，先修数据并另开实验版本。

```bash
uv run python scripts/run_parser_trial.py --trial b --stage train
uv run python scripts/run_parser_trial.py --trial b --stage evaluate
uv run python scripts/compare_parser_trials.py \
  --before outputs/trials/v3-a-64/validation \
  --after outputs/trials/v3-b-256/validation \
  --output outputs/trials/v3-b-256/training-length-effect.json
```

对照报告会给出总体、日期区间、股票池和各场景的正确数、百分点差值、对错转换、兼容性正确数，以及相对训练集的精确问题/模板族重叠。无精确重叠不等于没有语义相似或模板相关，多个槽位变体不是独立证据。

## 如何解释结果

| 观察 | 解释与下一步 |
|---|---|
| 严格与兼容分同时改善，日期/股票池实质错误减少 | 有业务语义改善迹象；再检查新增错误，候选模型可保留 |
| 格式分提高但实质字段不变 | 主要是输出合同学习，不能称为理解能力整体提升 |
| 严格分变化但兼容分接近 | 检查标点、证据或名称边界，不急着继续训练 |
| B较A改善且关键子集不退化 | 训练量可能仍有收益；先保留B，不自动增加epoch |
| B loss下降而生成正确率停滞或退化 | 可能模板记忆、过拟合或抽样影响；先保留A并检查逐题错误，再考虑C |
| A与B都在同类日期/股票池上失败 | 优先检查合同、标签、数据覆盖与实际抽样，不能直接归咎于学习率 |
| 出现精确问题或模板族跨集 | 当前验收失效，修划分并重新建立基线 |

不同字段可能一升一降。不能只看平均数：显式日期被丢弃、把股票池当单证券等错误应逐题审阅。单seed、小型合成集无法给出稳定的因果或显著性结论。

## 结果表与留出题

运行后保留以下字段，不提前填写效果：实验名、数据SHA、学习率、微批数、参数更新数、验证严格正确数、日期子集正确数、股票池子集正确数、新增错误数、兼容正确数、loss趋势和结论。

新holdout.jsonl不被上述任何命令读取。旧24题regression只用于辅助错误回归，不参与最终泛化声明。方案和checkpoint通过验证集确定后，才使用新留出题一次验收；若据其继续调参，另建最终留出题。
