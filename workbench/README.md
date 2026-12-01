# 金融模型实验台

复用现有工作台的 Streamlit 环境，通过本机 OpenAI 兼容模型接口运行金融任务。原 Agent API 保留在 8080；本页定性对比直接请求模型服务，避免 Agent 提示词和会话历史干扰微调前后对比。

## 本机启动

当前项目根目录下已有 `agent-service-toolkit/` 及其虚拟环境时执行：

```bash
agent-service-toolkit/.venv/bin/python workbench/run_local.py
```

启动底座模型（8081）、Agent API（8080）、金融实验台（8501）。按 Ctrl+C 停止服务。旧通用聊天界面仍保留在 `agent-service-toolkit/src/streamlit_app.py`。

如果只克隆本微调仓库，可独立启动界面：

```bash
cd finetune
uv run mlx_lm.server --model models/Qwen3-4B-4bit --host 127.0.0.1 --port 8081 --chat-template-args '{"enable_thinking":false}'
# 在第二个终端、同一目录运行
uv run --with streamlit streamlit run ../workbench/app.py --server.address 127.0.0.1 --server.port 8501
```

## 金融模型接入

正式训练输出 `finetune/outputs/adapters/qwen3-4b-finance/adapters.safetensors` 后，重启本机启动脚本，会自动在 8082 启动加载该 adapter 的模型服务。未训练前不以 smoke adapter 冒充金融模型。独立启动时可在另一个终端运行：

```bash
cd finetune
uv run mlx_lm.server --model models/Qwen3-4B-4bit --adapter-path outputs/adapters/qwen3-4b-finance --host 127.0.0.1 --port 8082 --chat-template-args '{"enable_thinking":false}'
```

两个模型使用同一提示词、temperature=0 和输出上限，并依次请求以减少 GPU 竞争。页面显示回答、请求耗时和截断提醒，可导出带提示词、参数、时间和模型路径的 JSON。耗时包含 HTTP 请求和生成，不是首 token 延迟。此处不自动给出准确率，独立测试集评测仍待实现。

情绪分类、关系分类和摘要均可填入示例并自定义输入；关系任务支持头实体和尾实体。更改输入或参数后旧结果不再作为当前结果展示。

## 验证

```bash
agent-service-toolkit/.venv/bin/python -m pytest workbench/tests -q
```

自动测试覆盖相同输入与参数对比、缺少 adapter 的禁用状态、单个服务失败及输出截断提醒；模拟模型只验证流程。另已对真实底座执行一次界面层测试，情绪示例返回“消极”。
