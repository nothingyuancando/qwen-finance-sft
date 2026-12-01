"""Financial SFT playground, sharing the local toolkit's Streamlit runtime."""

import json
import time
from datetime import UTC, datetime

import httpx
import streamlit as st

BASE_URL = "http://127.0.0.1:8081/v1"
FINANCE_URL = "http://127.0.0.1:8082/v1"
MODEL_LABELS = {"base": "Qwen3-4B · 原始底座", "finance": "Qwen3-4B · 金融 LoRA"}
TASKS = {
    "金融情绪分类": (
        "判断文本情绪，只输出积极、中性或消极。",
        "公司本季度净利润同比下降45%，主要产品销量持续走低。",
    ),
    "金融关系分类": (
        "根据文本判断给定头实体与尾实体的关系，只输出关系名称；无法确定时输出unknown。",
        "甲公司拟收购乙公司60%的股份，交易完成后乙公司将成为其控股子公司。",
    ),
    "金融新闻摘要": (
        "根据原文生成一句中文金融新闻摘要，保留关键主体、金额和变化方向，不添加原文没有的事实。",
        "甲公司公告，2025年实现营业收入120亿元，同比增长15%；归母净利润8亿元，同比增长10%。公司表示增长主要来自核心产品销量提升。",
    ),
}


def model_id(url):
    response = httpx.get(f"{url}/models", timeout=3)
    response.raise_for_status()
    models = response.json()["data"]
    if not models:
        raise ValueError("服务没有可用模型")
    return models[0]["id"]


def predict(url, model, prompt, max_tokens):
    start = time.perf_counter()
    response = httpx.post(
        f"{url}/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    return {
        "answer": choice["message"]["content"],
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage", {}),
        "model": model,
    }


def main():
    st.set_page_config(page_title="金融模型实验台", page_icon="📊", layout="wide")
    st.title("金融模型实验台")
    st.caption("Qwen3-4B / MLX / LoRA · 用相同输入观察微调前后的输出")
    available = {}
    for key, url in [("base", BASE_URL), ("finance", FINANCE_URL)]:
        try:
            available[key] = (url, model_id(url))
        except (httpx.HTTPError, ValueError, KeyError, IndexError):
            pass
    with st.sidebar:
        st.header("实验设置")
        if "base" in available:
            st.success("底座服务已连接")
        else:
            st.error("底座服务未连接")
        if "finance" in available:
            st.success("金融 adapter 服务已连接")
        else:
            st.info("金融微调模型未就绪。完成正式训练并重启服务后，可切换与对比。")
        task = st.selectbox("金融任务", list(TASKS))
        mode = st.radio("运行方式", ["单模型体验", "底座与微调对比"])
        selected = st.selectbox(
            "选择模型",
            list(available) or ["base"],
            format_func=MODEL_LABELS.get,
            disabled=mode != "单模型体验",
        )
        max_tokens = st.slider("最大输出 tokens", 64, 1024, 256, 64)
        st.caption("对比固定 temperature=0，两个模型使用相同提示词和输出上限。")
        st.divider()
        st.markdown("[项目仓库](https://github.com/nothingyuancando/qwen-finance-sft)")
        st.caption("本页面仅调用本机模型服务，输出为定性观察，不代表测试集指标。")
    st.subheader(task)
    if st.button("填入示例"):
        st.session_state[f"text_{task}"] = TASKS[task][1]
    text = st.text_area(
        "待分析文本", value=TASKS[task][1], height=170, key=f"text_{task}"
    )
    entities = ""
    if task == "金融关系分类":
        left, right = st.columns(2)
        head = left.text_input("头实体", value="甲公司")
        tail = right.text_input("尾实体", value="乙公司")
        entities = f"\n头实体：{head.strip()}\n尾实体：{tail.strip()}"
    prompt = f"{TASKS[task][0]}\n文本：{text.strip()}{entities}"
    with st.expander("查看本次提示词"):
        st.code(prompt, language=None)
    keys = [selected] if mode == "单模型体验" else ["base", "finance"]
    missing = [key for key in keys if key not in available]
    if missing:
        st.warning(
            "当前无法运行："
            + "、".join(MODEL_LABELS[key] for key in missing)
            + "尚未连接。"
        )
    signature = [prompt, keys, max_tokens]
    if st.button(
        "开始对比" if len(keys) == 2 else "开始分析",
        type="primary",
        disabled=bool(missing) or not text.strip(),
    ):
        results = {}
        # Sequential calls avoid concurrent GPU contention on a single Mac.
        for key in keys:
            with st.spinner(f"正在运行 {MODEL_LABELS[key]}…"):
                try:
                    url, model = available[key]
                    results[key] = predict(url, model, prompt, max_tokens)
                except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                    results[key] = {
                        "error": f"调用失败：{type(exc).__name__}。请检查本地服务日志。"
                    }
        st.session_state.finance_run = {
            "signature": signature,
            "task": task,
            "prompt": prompt,
            "created_at": datetime.now(UTC).isoformat(),
            "settings": {"temperature": 0, "max_tokens": max_tokens},
            "results": results,
        }
    run = st.session_state.get("finance_run")
    if run and run["signature"] == signature:
        for column, key in zip(st.columns(len(keys)), keys, strict=True):
            with column:
                st.subheader(MODEL_LABELS[key])
                result = run["results"][key]
                if "error" in result:
                    st.error(result["error"])
                    continue
                st.write(result["answer"])
                st.metric("请求耗时", f"{result['elapsed_seconds']:.3f} 秒")
                st.caption("包含本机 HTTP 请求及生成时间；不是首 token 延迟。")
                if result["finish_reason"] == "length":
                    st.warning("输出达到长度上限，可能不完整。")
        st.download_button(
            "下载本次实验记录（JSON）",
            json.dumps(run, ensure_ascii=False, indent=2),
            file_name="finance-comparison.json",
            mime="application/json",
        )
    st.divider()
    st.caption(
        "训练进度：原始数据已下载 · 冒烟训练已通过 · 正式金融 SFT 与独立评测待完成"
    )


if __name__ == "__main__":
    main()
