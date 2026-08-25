PY ?= python3

.PHONY: help install lint test experiments bench charts receipts verify evidence pdf clean

help:
	@echo "install      editable install with the dev extra"
	@echo "lint         ruff check and format check"
	@echo "test         pytest with coverage, writing reports/"
	@echo "experiments  re-run all five, writing docs/experiments/*.json"
	@echo "bench        time the audit against the run it audits"
	@echo "charts       redraw the cost chart from the benchmark json"
	@echo "receipts     re-measure every figure, then check it against the documents"
	@echo "verify       lint, tests and receipts. No network, no tracker, no GPU"
	@echo "evidence     diagram, screenshots, demo recording and the README image check."
	@echo "             Needs the evidence extra: pip install -e '.[evidence]'"
	@echo "pdf          lay out the defense guide for offline reading"

install:
	$(PY) -m pip install -e ".[dev]"

lint:
	$(PY) -m ruff check src tests tools experiments benchmark
	$(PY) -m ruff format --check src tests tools experiments benchmark

test:
	$(PY) -m pytest -q --junitxml=reports/junit.xml \
		--cov=runprov --cov-report=json:reports/coverage.json \
		--cov-report=xml:reports/coverage.xml --cov-report=term-missing

experiments:
	$(PY) experiments/exp01_do_the_changes_reach_the_model.py
	$(PY) experiments/exp02_what_each_record_can_see.py
	$(PY) experiments/exp03_the_seed_nobody_records.py
	$(PY) experiments/exp04_the_precision_the_claim_is_made_at.py
	$(PY) experiments/exp05_which_field_is_doing_the_work.py

bench:
	$(PY) benchmark/bench_audit.py

# Reads benchmark/results/audit_latency.json rather than timing anything, so the
# chart and the README table can never disagree about a number.
charts:
	$(PY) benchmark/plot_results.py

# Reads the reports that `make test` produced rather than running pytest again, so
# a red test surfaces as a failing test target and not as a traceback from a
# metrics script.
receipts:
	$(PY) tools/collect_metrics.py --skip-tests
	$(PY) tools/check_numbers.py --strict

# Everything, from a clean clone, with no network and no tracking server. The
# corpus is generated and the model is a few dozen lines of numpy, which is what
# makes this one command rather than a setup section.
verify: lint test receipts

evidence:
	$(PY) tools/render_diagram.py
	$(PY) tools/capture_screenshots.py
	$(PY) tools/record_demo.py
	$(PY) tools/check_readme.py README.md

pdf:
	$(PY) tools/build_pdf.py docs/defense-guide.md

clean:
	rm -rf reports .cache .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
