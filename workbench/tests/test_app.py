"""UI flow tests; mocked model responses are not quality evaluation."""

from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def get_models(url, **kwargs):
    return httpx.Response(
        200, json={"data": [{"id": "fixture-model"}]}, request=httpx.Request("GET", url)
    )


def test_comparison_uses_identical_prompts_and_settings():
    calls = []

    def post(url, *, json, **kwargs):
        calls.append((url, json))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "消极"}, "finish_reason": "stop"}]
            },
            request=httpx.Request("POST", url),
        )

    with (
        patch("httpx.get", side_effect=get_models),
        patch("httpx.post", side_effect=post),
    ):
        at = AppTest.from_file(str(APP)).run()
        at.radio[0].set_value("底座与微调对比").run()
        next(b for b in at.button if b.label == "开始对比").click().run()
        assert not at.exception
        assert len(calls) == 2
        assert calls[0][1] == calls[1][1]
        assert calls[0][0] != calls[1][0]
        assert len(at.session_state["finance_run"]["results"]) == 2
        # Changed inputs must not retain the previous output as current results.
        at.text_area[0].set_value("不同的输入").run()
        assert not at.metric


def test_missing_adapter_disables_comparison():
    def get(url, **kwargs):
        if ":8082" in url:
            raise httpx.ConnectError("offline")
        return get_models(url)

    with patch("httpx.get", side_effect=get):
        at = AppTest.from_file(str(APP)).run()
        at.radio[0].set_value("底座与微调对比").run()
        assert not at.exception
        assert next(b for b in at.button if b.label == "开始对比").disabled


def test_one_model_failure_keeps_other_result():
    def post(url, **kwargs):
        if ":8082" in url:
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "消极"}, "finish_reason": "length"}]
            },
            request=httpx.Request("POST", url),
        )

    with (
        patch("httpx.get", side_effect=get_models),
        patch("httpx.post", side_effect=post),
    ):
        at = AppTest.from_file(str(APP)).run()
        at.radio[0].set_value("底座与微调对比").run()
        next(b for b in at.button if b.label == "开始对比").click().run()
        assert not at.exception
        results = at.session_state["finance_run"]["results"]
        assert results["base"]["answer"] == "消极"
        assert "error" in results["finance"]
        assert any("长度上限" in w.value for w in at.warning)
