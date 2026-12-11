PYTHON ?= python3
.DEFAULT_GOAL := delivery-check

.PHONY: delivery-check public-check demo
public-check: delivery-check

delivery-check:
	$(PYTHON) -m pytest -q
	$(PYTHON) release/check.py
	$(PYTHON) provenance/assets.py list > /dev/null

demo:
	$(PYTHON) -m public_demo --output build/demo
