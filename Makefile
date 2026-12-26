PY ?= python3

setup:        ## install pinned dependencies
	$(PY) -m pip install -r requirements.txt

reproduce:    ## download the data and recompute every number (about 15 minutes)
	$(PY) src/leakage.py
	$(PY) src/train.py --rebuild
	$(PY) src/export.py

check:        ## compare the recomputed numbers with the committed ones
	$(PY) src/check.py

test:         ## unit tests, and browser model against scikit-learn
	$(PY) -m pytest -q tests
	node --test tests/*.test.mjs

serve:
	$(PY) -m http.server 8013 --directory web

.PHONY: setup reproduce check test serve
