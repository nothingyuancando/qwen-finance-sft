> 历史记录：以下为重构前的 8B 项目概览。当前小模型主线见 [README](../README.md)。

# QuantPilot 金融模型微调

面向 [QuantPilot](https://github.com/nothingyuancando/QuantPilot) 的业务模型适配与验收工程。在 Apple M4 Pro / 24GB 上使用 **MLX、Qwen3-8B 4-bit、LoRA**，分别训练需求解析和工具执行 adapter，建立数据、训练、真实工具与产物验收的可追溯流程。

## 直接查看

- **[交互演示](../demo/execution/index.html)**：手机/桌面视口、真实工具回放、最终源码与未修复案例。无需模型即可查看。
- **[step256实验报告](quantpilot-execution-step256-report.md)**：完整任务指标、失败分类和局部回退。
- **[完整复现指南](reproduce-execution.md)**：固定环境、数据重建、训练及成对评测。
- [架构与工程边界](architecture.md)。

```bash
python3 -m http.server 18764 --bind 127.0.0.1
# 打开 http://127.0.0.1:18764/demo/execution/
```

演示嵌入已完成实验的真实证据。失败产物在独立目录补做预览构建，不改变评分；没有在线生成或把专家通过率当作模型成绩。

## 已验证结果

| 任务 | 题数 | 底座 | 微调后 |
|---|---:|---:|---:|
| 中文需求解析，合成验证集 | 320 | 43.44% | 88.44% |
| 中文需求解析，历史合成留出 | 24 | 25.00% | 62.50% |
| 工具执行，开发任务 | 6 | 1/6 | 5/6 |
| 工具执行，历史同类留出 | 12 | 0/12 | 8/12 |
| 工具执行，新结构/组合迁移 | 16 | 5/16 | 2/16 |

两个任务使用**独立adapter**。解析24题与执行12题现均作历史回归，不再视为新留出题。结果是合成场景成绩，不是生产成功率或金融分析能力。下一版新增[8类16题迁移验收](../benchmarks/quantpilot-transfer-v1/README.md)，检验新结构、新操作和任务组合。

**迁移验收出现回退**：修复0题、回退3题，说明原场景收益没有迁移成通用能力。step256权重保持不变，未因新分数继续训练或调整验收；见[新验收报告](transfer-v1-report.md)。

已据此补充[v3混合训练数据](execution-v3-data.md)：792条训练动作、84条验证，保留旧能力并增加多文件、移动端、原位编辑、声明恢复及只读/修复对照。122条新专家轨迹均验证通过；该版已完成试验，结果与标注缺陷见下段。

后续[v3实测与修正](execution-v3-evaluation.md)：原12题保持8/12，迁移回归由旧版2/16提升到6/16（底座5/16）。同时确认部分读取标签使用了模型尚未观察到的函数名；已重采并增加门禁，修正版v3.1为760/84。原v3配方保留作历史记录，不建议继续用其数据追加训练。

最新[v3.1同预算实测](execution-v3p1-evaluation.md)：修正版完成256微批/64次更新，原12题由v3的8/12提升至9/12，迁移开发回归由6/16提升至11/16（本轮底座5/16），相对v3合计新增通过6题、回退0题。迁移集相对底座提高37.5个百分点，仍有1题相对底座回退；这些是开发回归成绩，不是新的独立泛化验收。

新增[QuantPilot 执行奖励 GRPO](quantpilot-grpo.md)：原生 MLX 在线采样，连接真实工具执行器，在隔离工作区训练读后编辑与错误恢复。已完成4条轨迹、1次真实梯度更新的烟测，另1个同分组跳过；不是完整生产 Agent 强化学习或 RLHF，尚无效果提升结论。SFT 检查点保持不变，GRPO 权重单独保存。

## 工程内容

1. **完整轨迹与质量门禁**：记录请求、工具Schema、动作、回包，按真实调用ID匹配；仅完整任务验证通过的动作可导出SFT。
2. **训练数据控制**：441条原始成功动作去重15条，保留408训练/18验证。错误动作仅作上下文，loss只监督最后一个正确assistant；样本1300–2859 token，无截断。
3. **量化训练**：4-bit底座、8层LoRA、rank 8、梯度累积4及梯度检查点，约485万可训练参数。评测step256对应256微批/64次更新。
4. **任务级评测**：实际QuantPilot PI引擎、SHA冲突保护、声明身份保护、财务/源码约束、Next构建与静态HTML检查；区分协议、工具、漏项和基础设施失败。
5. **本地推理编排**：自管OpenAI兼容MLX服务，固定输入、源码及预算；基础设施失败整组作废，记录执行耗时、token和缓存用量。
6. **已执行的复现验证**：锁定基座revision、Python依赖、QuantPilot提交及60个运行时源文件；重新执行126条专家轨迹后，408/18数据的训练内容及顺序哈希与原实验一致。

## 快速使用

训练需要 Apple Silicon / Metal。冷启动、固定QuantPilot提交和模型下载见[复现指南](reproduce-execution.md)。以下从 `finetune/` 执行，`QP_RUNTIME` 为固定版本QuantPilot的绝对路径：

```bash
uv sync --frozen
uv run python scripts/download_pinned_model.py
uv run python scripts/release_doctor.py --quantpilot "$QP_RUNTIME"

# 真实工具及构建重建，不会自动训练；使用新输出目录
uv run python scripts/prepare_execution_release.py \
  --quantpilot "$QP_RUNTIME" --output outputs/reproduce-01

# 从底座重训原检查点的256微批前缀，不续训旧adapter
uv run mlx_lm.lora --config configs/quantpilot-execution-v2-reproduce-step256.yaml \
  --data outputs/reproduce-01/data

# 自动启动/关闭服务，成对运行历史12题
uv run python scripts/run_execution_eval.py \
  --quantpilot "$QP_RUNTIME" \
  --adapter outputs/adapters/qwen3-8b-execution-reproduce-step256 \
  --suite regression --output outputs/evals/reproduce-regression-01
```

`--suite transfer`运行新16题。已有其他虚拟环境时可用`env -u VIRTUAL_ENV uv run ...`。重跑须使用新数据/adapter/评测输出路径。训练内容可精确重建；Metal重训权重不承诺逐位一致。原权重仅保留SHA与本地检查点，不纳入Git。

## 验证与发布

```bash
cd finetune
uv run pytest tests -q
uv run ruff check scripts tests
uv run python scripts/check_public_assets.py
```

另有运行于QuantPilot Node环境的合同正负例测试，命令见复现指南。发布检查只扫描已暂存文件，不保证替代完整秘密审查。

| 路径 | 内容 |
|---|---|
| `finetune/scripts/` | 数据、推理服务编排、评测、演示生成及发布检查 |
| `finetune/configs/` | 训练参数和step256复现配方 |
| `finetune/tests/` | 掩码、泄漏、协议、数据与验收负例 |
| `benchmarks/` | 固定验收合同；参考动作不进入SFT |
| `experiments/` | 指标、环境、哈希及失败证据摘要 |
| `demo/execution/` | 无需模型的交互证据回放 |
| `docs/` | 复现、架构、数据与实验报告 |

模型/adapter权重、完整训练数据、原始轨迹、工作区、凭据均排除Git。ModelPort网关联调、生产Mission完整验收和真实研究任务成功率仍未完成。

历史解析复现见[原解析实验](parser-reproduction.md)，早期ToolACE/ConvFinQA准备见[数据说明](../datasets/README.md)，不计入本轮执行SFT成绩。
