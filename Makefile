# Pipeline shortcuts. `make all` runs the real pipeline end to end.
#
# Override any variable on the command line, e.g.
#   make all DATA=massbank_output NBOOT=2000

DATA     ?= massbank_output
FEATURES ?= features
RESULTS  ?= results
NBOOT    ?= 1000
PY       ?= python3

.PHONY: all features train figures smoke clean clean-features help

help:
	@echo "make smoke     - synthetic data through the whole pipeline (~30 s, no download)"
	@echo "make all       - features + train + figures on $(DATA)"
	@echo "make features  - build and cache representation blocks only"
	@echo "make train     - train every arm (requires cached features)"
	@echo "make figures   - figures and summary table (requires results)"
	@echo "make clean     - remove $(RESULTS)"

all: figures

features:
	$(PY) featurize.py --data-dir $(DATA) --features-dir $(FEATURES)

train: features
	$(PY) train_models.py --data-dir $(DATA) --features-dir $(FEATURES) \
		--output-dir $(RESULTS) --n-boot $(NBOOT)

figures: train
	$(PY) make_figures.py --results-dir $(RESULTS)

# End-to-end check on synthetic data. Labels are random, so the metrics are
# meaningless by design; this proves the stages run and agree on shapes.
smoke:
	$(PY) make_synthetic_data.py --output-dir synthetic_output --n-precursors 20 \
		--spectra-per-precursor 3 --positive-rate 0.06
	$(PY) featurize.py --data-dir synthetic_output --features-dir synthetic_features
	$(PY) train_models.py --data-dir synthetic_output --features-dir synthetic_features \
		--output-dir synthetic_results --n-boot 100
	$(PY) make_figures.py --results-dir synthetic_results
	@echo "smoke test passed"

clean:
	rm -rf $(RESULTS)

clean-features:
	rm -rf $(FEATURES)
