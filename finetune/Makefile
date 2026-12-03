.PHONY: setup download prepare profile train evaluate report test lint
setup:
	uv sync --frozen
download:
	uv run python scripts/parser_lab_cli.py download --model 1.7b
prepare:
	uv run python scripts/finance_formal.py prepare
profile:
	uv run python scripts/finance_formal.py profile
train:
	uv run python scripts/finance_formal.py train --names sft
evaluate:
	uv run python scripts/finance_formal.py evaluate --names base sft
report:
	uv run python scripts/finance_formal.py report
test:
	uv run pytest tests -q
lint:
	uv run ruff check scripts tests
