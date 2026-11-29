# 环境验证记录

验证日期：2026-11-29。设备：Apple M4 Pro / 24GB。

## 已验证范围

- Python 3.12.15、mlx 0.32.5、mlx-lm 0.32.2，Metal GPU 计算通过。
- Qwen3-4B 的 MLX 4-bit 底座已在本机下载，约 2.1 GiB。
- `configs/smoke.yaml` 的 2 步训练及验证通过，保存约 183.5 万可训练参数的 adapter。
- 底座和 smoke adapter 均成功生成中文，记录在本机 `finetune/outputs/`。
- 一次短文本底座推理约 85 tokens/s、峰值约 2.45 GB，仅代表该次短句测试。
- 本地 Chat Completions API 测试返回成功，测试服务随后停止。

## 结论边界

记录证明模型加载、训练、adapter 保存和推理链路可用。尚未完成正式金融训练、金融任务效果评测，2048 tokens 长样本训练峰值也尚未测试。

冒烟数据只是同一 SQL 模板的不同产品名，不能用其 loss 或命中率宣称泛化提升。正式金融实验的数据、adapter 和评测结果应另行保存。

## 复现

在 `finetune/` 执行：

```bash
make setup
make doctor
make download
make infer
make smoke
uv run python scripts/infer.py --adapter outputs/adapters/smoke \
  --output outputs/inference-adapter-smoke.json
```

`make serve` 启动底座的本地 OpenAI 兼容 API，监听 `127.0.0.1:8080`。该命令默认不加载 adapter，不应将输出当作微调效果。

原实验目录 `local-agent-lab/` 已更名为 `finetune/`，整理时通过 `uv sync --frozen --python 3.12 --reinstall` 修复虚拟环境启动器路径。模型、数据软链接指向根目录共享资源。
