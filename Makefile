# Common entry points (humans and AI agents use the same commands).
PY ?= python3

.PHONY: setup build check test test-fast lint fmt site serve clean

setup:            ## install toolkit + dev deps (editable)
	$(PY) -m pip install -e ".[dev]"

build:            ## regenerate everything for all robots
	rhw build q1
	rhw build q1 --variant xl430
	rhw build bench1
	rhw build hm1
	rhw build s1
	rhw build hx1
	rhw build c1
	rhw build d1
	rhw build u1
	rhw build f1

check:            ## what CI runs: lint + tests + strict design checks
	ruff check . && ruff format --check .
	pytest -q
	rhw check q1
	rhw check q1 --variant xl430
	rhw check bench1
	rhw check hm1
	rhw check s1
	rhw check hx1
	rhw check c1
	rhw check d1
	rhw check u1
	rhw check f1

test:
	pytest -q

test-fast:        ## skip CAD/sim end-to-end tests
	pytest -q -m "not slow"

lint:
	ruff check . && ruff format --check . && reuse lint

fmt:
	ruff format . && ruff check --fix .

site: build      ## static viewer in ./site
	rhw site

serve: site
	cd site && $(PY) -m http.server 8000

clean:
	rm -rf build site
