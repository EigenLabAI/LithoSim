PY ?= python

.PHONY: install build test e2e lint format validate demo app studies serve vendor vendor-check

install:      ## editable install with dev tools (pytest, ruff, streamlit, playwright)
	$(PY) -m pip install -e ".[dev]"

build:        ## wheel + sdist into dist/
	$(PY) -m pip wheel --no-deps -w dist .

lint:         ## ruff lint + format check
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check . --fix

test:         ## physics, CLI and Streamlit (AppTest) tests
	$(PY) -m pytest -q

e2e:          ## browser end-to-end tests (needs: playwright install chromium)
	$(PY) -m pytest -m e2e -q

validate:     ## validation suite
	$(PY) -m lithosim validate

demo:         ## three wafers of the default machine, and the dose-feedback lot -> runs/
	$(PY) -m lithosim run --config configs/default.yaml --out runs/default
	$(PY) -m lithosim run --config configs/hold_cd.yaml --out runs/hold_cd

serve:        ## local run service with the 3-D viewer on http://127.0.0.1:8765
	$(PY) -m lithosim serve

vendor:       ## copy the seven engines in again from their sibling projects
	$(PY) tools/vendor_engines.py

vendor-check: ## fail if a vendored engine differs from its manifest
	$(PY) tools/vendor_engines.py --check

app:          ## interactive front end
	streamlit run app/streamlit_app.py

studies:      ## every README table and figure
	$(PY) experiments/lithosim_studies.py
