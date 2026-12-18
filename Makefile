PYTHON ?= python
SOURCE := $(shell git rev-parse HEAD)
CHECKPOINT := runs/training/local-47.pt

.PHONY: bootstrap demo test train acceptance verify release
bootstrap:
	$(PYTHON) -m pip install -e .

demo:
	$(PYTHON) -m graphite_field demo --out runs/demo

test:
	$(PYTHON) -m unittest discover -s tests -v

train:
	$(PYTHON) scripts/train_campaign.py runs/training

acceptance:
	$(PYTHON) -m graphite_field acceptance --source $(SOURCE) --checkpoint $(CHECKPOINT) --runs runs/training --out runs/evidence

verify:
	$(PYTHON) -m graphite_field verify --source $(SOURCE) runs/evidence

release:
	$(PYTHON) scripts/package_release.py --source $(SOURCE) --evidence runs/evidence --wheel-dir dist --out runs/release
