.PHONY: data lora generate filter classify evaluate paper report stats figures bundle verify archive release ledger complete provenance export seal gate receipt publish closeout snapshot pack handoff witness finish index digest pipeline test test-data test-major lint smoke

CONFIG ?= configs/base.yaml
PYTHON ?= python
PYTHONPATH := src

data:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli data --config $(CONFIG)

lora:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli lora --config $(CONFIG)

generate:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli generate --config $(CONFIG)

filter:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli filter --config $(CONFIG)

classify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli classify --config $(CONFIG)

evaluate:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli evaluate --config $(CONFIG)

paper:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli paper --config $(CONFIG)

report:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli report --config $(CONFIG)

stats:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli stats --config $(CONFIG)

figures:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli figures --config $(CONFIG)

bundle:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli bundle --config $(CONFIG)

verify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli verify --config $(CONFIG)

archive:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli archive --config $(CONFIG)

release:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli release --config $(CONFIG)

ledger:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli ledger --config $(CONFIG)

complete:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli complete --config $(CONFIG)

provenance:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli provenance --config $(CONFIG)

export:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli export --config $(CONFIG)

seal:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli seal --config $(CONFIG)

gate:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli gate --config $(CONFIG)

receipt:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli receipt --config $(CONFIG)

publish:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli publish --config $(CONFIG)

closeout:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli closeout --config $(CONFIG)

snapshot:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli snapshot --config $(CONFIG)

pack:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli pack --config $(CONFIG)

handoff:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli handoff --config $(CONFIG)

witness:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli witness --config $(CONFIG)

finish:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli finish --config $(CONFIG)

index:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli index --config $(CONFIG)

digest:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli digest --config $(CONFIG)

pipeline:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli pipeline --config $(CONFIG)

smoke:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli smoke --config $(CONFIG)

test:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src pytest

test-data: data
	DEFECTSLERP_REQUIRE_REAL_DATA=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src pytest tests/integration

test-major: test-data

lint:
	ruff check src tests
