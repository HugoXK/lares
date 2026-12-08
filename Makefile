.PHONY: help test test-warnings persona-check web-test demo ask bench bench-adversarial bench-multilingual bench-longhorizon bench-controls grounding serve bench-gate bench-calibrate bench-recall coverage load db-check db-migrate worker maintain lint fmt docker docker-run sdk-check ci clean dist release-dry-run

help:
	@echo "Lares — agent-native companions that remember."
	@echo ""
	@echo "  make test      run the unit test suite"
	@echo "  make test-warnings  run it strictly (tracemalloc + -W error::ResourceWarning)"
	@echo "  make web-test  run the console fixture under node --test"
	@echo "  make persona-check  score persona drift per axis on the demo transcript"
	@echo "  make bench-gate  compare a live bench run against the pinned baseline"
	@echo "  make bench-calibrate  fail when judge agreement drops below the kappa floor"
	@echo "  make bench-recall  fail when retrieval recall or cost regresses"
	@echo "  make demo      run the end-to-end reference demo"
	@echo "  make ask       retrieve memories for a sample query"
	@echo "  make bench     run CompanionBench v0 + v1"
	@echo "  make grounding  score unsupported-claim detection per family"
	@echo "  make bench-controls  memory-controls precision/undo gate"
	@echo "  make serve     run the HTTP API on :8787"
	@echo "  make coverage  run tests with a coverage gate"
	@echo "  make load      run the dependency-free load smoke"
	@echo "  make db-check  print schema version and counts"
	@echo "  make db-migrate  apply migrations"
	@echo "  make worker    run the durable job worker"
	@echo "  make maintain  run memory maintenance (decay + consolidation)"
	@echo "  make lint      run ruff if installed"
	@echo "  make sdk-check  fail when the checked-in generated SDK is stale"
	@echo "  make fmt       format with ruff if installed"
	@echo "  make docker    build the container image"
	@echo "  make docker-run  run via docker compose"
	@echo "  make ci        lint + tests + strict-warning tests + persona-check + bench + bench-gate + bench-calibrate + coverage"
	@echo "  make dist      build dist/lares-<version>-py3-none-any.whl and .tar.gz (no network)"
	@echo "  make release-dry-run  lint the release workflow and build sdist + wheel locally"

test:
	python3 -m unittest discover -s tests -v

# Warning gate (#114): an unclosed file or database must fail the build instead
# of scrolling past. `-W error::ResourceWarning` promotes each one to an error and
# the runner prints the ResourceWarning / unclosed counts, so "clean" is reported,
# not assumed. Tests that must tolerate a foreign warning assert that themselves.
test-warnings:
	python3 scripts/check_resource_warnings.py

# The console is plain ES modules with no build step, so the only thing that can
# run its receipt hydration is Node itself. It is a language runtime, not a
# project dependency: nothing under lares/ imports it.
web-test:
	@command -v node >/dev/null 2>&1 || { \
		echo "node is required to run the console fixture (tests/test_web_receipts.mjs)" >&2; \
		exit 1; \
	}
	node --test tests/test_web_receipts.mjs

demo:
	python3 -m lares demo

persona-check:
	python3 -m lares persona check --fixture tests/fixtures/persona_transcript.json --json

ask:
	python3 -m lares ask "Do you remember Miso?"

bench:
	python3 -m lares bench

bench-adversarial:
	python3 -m lares bench --suite adversarial

bench-security:
	python3 -m lares bench security --redteam

bench-multilingual:
	python3 -m lares bench --suite multilingual

bench-longhorizon:
	python3 -m lares bench --suite long-horizon

# The labelled grounding set (#255 A3). It is not on the `bench` call chain:
# `make bench` must stay byte-identical to the pinned baseline, so this only
# adds an entry point. Exits nonzero when unsupported precision drops below
# the floor, so a regression fails `make grounding` instead of printing PASS.
grounding:
	python3 -m lares.grounding

serve:
	python3 -m lares serve --port 8787

# Coverage exit codes are load-bearing: a threshold failure must fail `make coverage`
# / `make ci`. A missing coverage binary is the only skip (visible message, exit 0);
# CI's `coverage` job installs it and stays the authoritative gate.
coverage:
	@if ! command -v coverage >/dev/null 2>&1; then \
		echo "coverage not installed; skipping (local advisory only; CI coverage job is authoritative)"; \
	else \
		coverage run -m unittest discover -s tests && \
		coverage report --fail-under=80; \
	fi

load:
	python3 scripts/load_test.py --requests 500 --concurrency 20

db-check:
	LARES_DATABASE_URL=memory python3 -m lares db check

db-migrate:
	python3 -m lares db migrate

worker:
	python3 -m lares worker --interval 5

maintain:
	python3 -m lares maintain

# Lint exit codes are load-bearing: a ruff failure must fail `make lint` / `make ci`.
# A missing ruff is the only skip (local advisory); CI's lint job installs ruff and is
# the authoritative gate, so an absent local ruff prints why and exits 0.
RUFF ?= ruff

lint:
	@if command -v "$(firstword $(RUFF))" >/dev/null 2>&1; then \
		"$(RUFF)" check .; \
	else \
		echo "ruff not installed; skipping lint (local advisory only; CI lint job is authoritative)"; \
	fi

fmt:
	@command -v ruff >/dev/null 2>&1 && ruff format . || echo "ruff not installed; skipping"

# The generated SDK is checked in. Regenerate with `python3 scripts/gen_sdk.py`
# after changing the API; this target (and CI's `sdk` job) fail on drift.
sdk-check:
	python3 scripts/gen_sdk.py --check

docker:
	docker build -t lares:local .

docker-run:
	docker compose up --build

# Regenerate the reference/home pages, then build the site (#70). `make ci`
# keeps its current meaning; this is its own target and its own CI job.
docs:
	python3 scripts/gen_docs_reference.py --api
	python3 scripts/gen_docs_reference.py --cli
	python3 scripts/gen_docs_reference.py --home
	mkdocs build --strict

docs-check:
	python3 scripts/gen_docs_reference.py --api --check
	python3 scripts/gen_docs_reference.py --cli --check
	python3 scripts/gen_docs_reference.py --home --check
	python3 scripts/check_docs_links.py

ci: lint sdk-check test test-warnings web-test persona-check bench bench-adversarial bench-security bench-multilingual bench-longhorizon bench-controls bench-gate bench-calibrate bench-recall coverage

# #271: both release artifacts from the tree, with no network and no `build`
# package — setuptools' PEP 517 hooks are called directly. `DIST_DIR` is
# overridable so the packaging test can build into a throwaway directory.
DIST_DIR ?= dist

dist:
	@case "$(DIST_DIR)" in ""|"/") echo "refusing DIST_DIR='$(DIST_DIR)'"; exit 2;; esac
	rm -rf "$(DIST_DIR)"
	@mkdir -p "$(DIST_DIR)"
	python3 -c "from setuptools import build_meta; print(build_meta.build_sdist('$(DIST_DIR)')); print(build_meta.build_wheel('$(DIST_DIR)'))"
	@ls -1 "$(DIST_DIR)"

# #71: lint the release workflow, then build through the `dist` target so the
# local artifacts and the packaging test can never describe two different builds.
release-dry-run:
	python3 scripts/check_release_workflow.py
	@$(MAKE) --no-print-directory dist

clean:
	rm -rf build dist *.egg-info .coverage htmlcov __pycache__ .ruff_cache lares.db lares.db-wal lares.db-shm

# `bench gate` reads thresholds from the CLI, so the data file is the source of
# truth and the string is derived, never hand-written twice.
bench-controls:
	python3 -m lares bench --suite controls


bench-gate:
	python3 -m lares bench gate --baseline benchmarks/pinned-baseline.json \
		--threshold "$$(python3 -c 'import json;d=json.load(open("benchmarks/thresholds.json"));print(",".join("%s=%s"%(k,v) for k,v in sorted(d.items())))')"

# Judge-quality floor (#267): `bench calibrate` already computes per-dimension
# kappa and its 95% CI, so wiring it is a floor, not new math. The floor lives in
# one variable and the CI job runs this same target, so local and remote cannot
# drift; a judge whose agreement collapses must fail `make ci`, not ship green.
CALIBRATION_FIXTURES := tests/fixtures/judge_labels.jsonl
CALIBRATION_MIN_KAPPA := 0.6

bench-calibrate:
	python3 -m lares bench calibrate --fixtures $(CALIBRATION_FIXTURES) \
		--min-kappa $(CALIBRATION_MIN_KAPPA)

# P14b-3: recall@k, latency, and scan cost against human-labelled neighbours.
# The fixture is deterministic (hash embedder, fixed instant), so a regression
# here is a retrieval change, not machine noise.
bench-recall:
	python3 -m lares bench recall --baseline benchmarks/recall-baseline.json
