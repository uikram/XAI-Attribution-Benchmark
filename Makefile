# Thin wrappers around the CLI. Run `make help` for the list.
PYTHON ?= python
CONFIG ?= configs/default.yaml

.PHONY: help install install-dev data train evaluate compare faithfulness actmax report all app test lint clean docker-build docker-app

help:
	@printf '%-18s %s\n' \
	  install        "install the package and runtime dependencies" \
	  install-dev    "install with test and interface extras" \
	  data           "download and verify the CIFAR-10 cache" \
	  train          "train every configured model" \
	  evaluate       "evaluate on the held-out test split" \
	  compare        "generate the explanation figures" \
	  faithfulness   "score explanation quality" \
	  actmax         "synthesise class prototypes" \
	  report         "rebuild the Markdown report" \
	  all            "run the whole pipeline end to end" \
	  app            "launch the web interface" \
	  test           "run the test suite" \
	  lint           "run ruff" \
	  clean          "remove figures, checkpoints and caches" \
	  docker-build   "build the container image" \
	  docker-app     "serve the interface from the container"

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e ".[app,dev]"

data:
	xai prepare-data --config $(CONFIG)

train:
	xai train --config $(CONFIG)

evaluate:
	xai evaluate --config $(CONFIG)

compare:
	xai compare --config $(CONFIG)

faithfulness:
	xai faithfulness --config $(CONFIG)

actmax:
	xai activation-max --config $(CONFIG)

report:
	xai report --config $(CONFIG)

all:
	xai all --config $(CONFIG)

app:
	xai app --config $(CONFIG) --host 0.0.0.0 --port 7860

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests

clean:
	rm -rf outputs/* artifacts/* .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

docker-build:
	docker build -t xai-imgcls:latest .

docker-app:
	docker run --rm -p 7860:7860 \
	  -v "$(PWD)/data:/app/data" \
	  -v "$(PWD)/artifacts:/app/artifacts" \
	  -v "$(PWD)/outputs:/app/outputs" \
	  xai-imgcls:latest app --host 0.0.0.0 --port 7860
