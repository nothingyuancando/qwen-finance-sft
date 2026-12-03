# 小模型主线准备记录

- `models.json`：0.6B / 1.7B 的固定模型仓库、revision 和本机目标路径。
- `data-manifest.json`：生成数据的条数、来源边界、family 划分、去重、真实解析函数校验及 SHA。
- `tokenization.json`：两个固定 tokenizer 对 2234 条动作的长度与 SFT/推理前缀检查；没有加载模型权重。
- `status.json`：阶段状态。当前没有小模型训练、质量评测或吞吐结果。

完整生成数据和运行产物在忽略目录中；从新克隆重建的命令见 [实验指南](../../docs/parser-lab.md)。
