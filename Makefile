# GNU Make or Microsoft NMAKE. Activate the project virtual environment first.
PYTHON = python
DATASET = synthetic
SYSTEMS = baseline v1 v2
OUT = out/work
FLAGS =
REPORT_FLAGS =
RUN = "$(PYTHON)" -m scripts.run_all --dataset $(DATASET) --systems $(SYSTEMS) --out "$(OUT)" $(FLAGS)

test: FORCE
	"$(PYTHON)" -m pytest -q

compare: FORCE
	$(RUN) --judge

parsing: FORCE
	$(RUN) --stage parsing

qa-records: FORCE
	$(RUN) --stage qa-records

qa: FORCE
	$(RUN) --stage qa

safety: FORCE
	"$(PYTHON)" -m scripts.eval safety --dataset $(DATASET)

retrieval: FORCE
	"$(PYTHON)" -m scripts.eval retrieval --dataset $(DATASET)

reports: FORCE
	"$(PYTHON)" -m scripts.eval report --dataset $(DATASET) --out "$(OUT)" $(REPORT_FLAGS)

FORCE:
