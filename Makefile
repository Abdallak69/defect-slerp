.PHONY: data lora generate filter classify evaluate quality tier0 cpu-submission paper report stats figures bundle verify archive release ledger complete provenance export seal gate receipt publish closeout snapshot pack handoff witness finish index digest lock emit ack certify register pin attest relay vouch ratify enroll moor dock buoy cleat belay warp haul reeve pipeline test test-data test-major lint smoke

CONFIG ?= configs/base.yaml
CPU_CONFIG ?= configs/cpu_submission.yaml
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

quality:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli quality --config $(CONFIG)

tier0:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli tier0 --config $(CONFIG)

cpu-submission:
	CONFIG=$(CPU_CONFIG) bash scripts/run_cpu_submission.sh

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

lock:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli lock --config $(CONFIG)

emit:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli emit --config $(CONFIG)

ack:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli ack --config $(CONFIG)

certify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli certify --config $(CONFIG)

register:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli register --config $(CONFIG)

pin:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli pin --config $(CONFIG)

attest:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli attest --config $(CONFIG)

relay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli relay --config $(CONFIG)

vouch:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli vouch --config $(CONFIG)

ratify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli ratify --config $(CONFIG)

enroll:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli enroll --config $(CONFIG)

moor:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli moor --config $(CONFIG)

dock:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli dock --config $(CONFIG)

buoy:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli buoy --config $(CONFIG)

cleat:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli cleat --config $(CONFIG)

belay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli belay --config $(CONFIG)

warp:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli warp --config $(CONFIG)

haul:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli haul --config $(CONFIG)

reeve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m defectslerp.orchestration.cli reeve --config $(CONFIG)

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
