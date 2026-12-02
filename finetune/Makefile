.PHONY: setup doctor download data infer smoke train serve lint finance-data
setup:
	uv sync --frozen
doctor:
	uv run python scripts/doctor.py
download:
	uv run hf download mlx-community/Qwen3-4B-4bit --local-dir models/Qwen3-4B-4bit
finance-data:
	uv run python scripts/download_finance_data.py
data:
	uv run python scripts/prepare_smoke_data.py
infer:
	uv run python scripts/infer.py
smoke: data
	uv run mlx_lm.lora --config configs/smoke.yaml
train:
	@test -s data/processed/finance/train.jsonl -a -s data/processed/finance/valid.jsonl -a -s data/processed/finance/test.jsonl || (echo "Prepare finance train/valid/test.jsonl first; see ../README.md"; exit 1)
	uv run mlx_lm.lora --config configs/sft.yaml
serve:
	uv run mlx_lm.server --model models/Qwen3-4B-4bit --host 127.0.0.1 --port 8080 --chat-template-args '{"enable_thinking":false}'
lint:
	uv run ruff check scripts

.PHONY: prepare-research train-research
prepare-research:
	uv run python scripts/prepare_research_data.py
train-research:
	@test -s data/processed/research-v1/train.jsonl -a -s data/processed/research-v1/valid.jsonl -a -s data/processed/research-v1/test.jsonl || (echo "Run make prepare-research first"; exit 1)
	uv run mlx_lm.lora --config configs/research.yaml

.PHONY: release-check
release-check:
	@test -n "$(QP_RUNTIME)" || (echo "Set QP_RUNTIME to the pinned QuantPilot path"; exit 1)
	uv run ruff check scripts tests
	uv run pytest tests -q
	uv run python scripts/release_doctor.py --quantpilot "$(QP_RUNTIME)"
	cd "$(QP_RUNTIME)" && node --import tsx "$(CURDIR)/tests/test_execution_v2.mts" "$(QP_RUNTIME)"
	cd "$(QP_RUNTIME)" && node --import tsx "$(CURDIR)/tests/test_transfer_contracts.mts" "$(QP_RUNTIME)"
	cd "$(QP_RUNTIME)" && node --import tsx "$(CURDIR)/tests/test_demo_evidence.mts" "$(QP_RUNTIME)"
