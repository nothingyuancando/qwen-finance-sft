# 配置生成

新主线使用 `scripts/parser_lab_cli.py plan` 生成本机运行配置，不把本地权重路径和未执行配置误当作实验结果。

- SFT：最后4层、最后8层、全28层/rank8，以及最后8层/rank16；有效batch固定4。
- RL：`grpo / clip_higher / dynamic / token_loss / overlong / dapo` 六个独立条件。
- 主对照：固定采样组数；辅助对照：固定训练批次并报告额外采样成本。
- 已选定SFT、group_size=4时，还生成同查询状态的继续SFT控制。
- `profile` 使用最长样本、全层/rank16检查容量，不能替代质量实验。
- 默认短程loss只评8个batch；完整loss使用 `--validation-batches -1`。

所有新权重独立保存，不覆盖8B历史实验。详细命令见 [主线指南](../../../docs/parser-lab.md)。
