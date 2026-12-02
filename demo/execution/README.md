# 真实执行证据回放

根目录运行`python3 -m http.server 18764 --bind 127.0.0.1`，打开`http://127.0.0.1:18764/demo/execution/`；也可直接打开自包含`index.html`。无网络模型请求、无权重依赖。

演示包含：响应式修复、注入并发保存后的恢复、多文件漏项、声明修复局部回退，以及新迁移集的只读任务回退。顶部同时显示原同类集改善和新迁移集退化。

- 手机/桌面切换控制iframe实际视口，界面等比缩放；gap和圆角读取实际预览计算样式。
- 动作列表来自真实工具边界日志，点击可看实际参数；顺序回放是阅读动画，不冒充实时推理。
- 源码为两侧实际最终文件。预览是Next构建后的main和原CSS，不手工修正模型输出。
- 对原评测失败而跳过构建的源码，另复制到独立工作区做预览构建；原评分不变。来源及静态HTML SHA保存在`evidence.json`。

使用公开证据重建：

```bash
python3 finetune/scripts/build_execution_demo.py \
  --from-bundle demo/execution/evidence.json \
  --output demo/execution/index.html --overwrite
```

本次浏览器访问宿主不可用且原生应用控制未授权，未完成自动截图/视觉验收。已做源码/HTML/JS语法、证据一致性及断点样式逻辑检查；不把这些检查描述为浏览器视觉测试。
