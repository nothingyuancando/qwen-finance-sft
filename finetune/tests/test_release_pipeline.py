import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_public_assets import findings
from prepare_execution_release import content_digest
from run_execution_eval import assert_no_transport_failure


def test_training_fingerprint_ignores_evidence_metadata_but_not_content_or_order(tmp_path):
    p = tmp_path / "data.jsonl"
    row = {"messages": [{"role": "user", "content": "original"}], "tools": [], "_meta": {"time": "first"}}
    p.write_text(json.dumps(row) + "\n")
    before = content_digest(p)
    row["_meta"]["time"] = "second"
    p.write_text(json.dumps(row) + "\n")
    assert content_digest(p) == before
    row["messages"][0]["content"] = "changed"
    p.write_text(json.dumps(row) + "\n")
    assert content_digest(p) != before
    other = {"messages": [{"role": "user", "content": "other"}], "tools": []}
    p.write_text(json.dumps(row) + "\n" + json.dumps(other) + "\n")
    first_order = content_digest(p)
    p.write_text(json.dumps(other) + "\n" + json.dumps(row) + "\n")
    assert content_digest(p) != first_order


def test_transport_failure_invalidates_pair_but_model_protocol_failure_is_scored(tmp_path):
    (tmp_path / "case").mkdir()
    (tmp_path / "summary.json").write_text(json.dumps({"results": [{"id": "case"}]}))
    result = tmp_path / "case/result.json"
    result.write_text(json.dumps({"error": {"code": "MISSING_TOOL_CALLS"}}))
    assert_no_transport_failure(tmp_path)
    result.write_text(json.dumps({"error": {"code": "PROVIDER_ERROR"}}))
    with pytest.raises(ValueError, match="invalidates entire pair"):
        assert_no_transport_failure(tmp_path)


def test_publication_filter_rejects_weights_and_credentials_without_printing_values():
    assert "blocked_artifact" in findings("models/model.safetensors", b"test")
    assert "environment_file" in findings("finetune/.env", b"test")
    assert "openai_style_secret" in findings("sample.txt", b"sk-" + b"x" * 40)
    assert findings("demo/execution/evidence.json", b'{"source":"synthetic"}') == []
