PY ?= python3

setup:        ## install pinned dependencies
	$(PY) -m pip install -r requirements.txt

reproduce: leakage models    ## download the data and recompute every number

leakage:      ## claim-level models
	$(PY) src/leakage.py

models:       ## provider-level models and the files for the web app
	$(PY) src/train.py --rebuild
	$(PY) src/export.py
	$(PY) src/explain.py

check:        ## compare the recomputed numbers with the committed ones
	$(PY) src/check.py

test:         ## unit tests, and browser model against scikit-learn
	$(PY) -m pytest -q tests
	node --test tests/*.test.mjs

serve:
	$(PY) -m http.server 8013 --directory web

.PHONY: setup reproduce leakage models check test serve
