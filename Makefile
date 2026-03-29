# =====================
# VARIABLES
# =====================
PYTHON=python
CONFIG_DIR=configs
MODEL?=tfidf_lr
CONFIG=$(CONFIG_DIR)/$(MODEL).yaml

SAMPLE?=data/samples/sample_297.json

# =====================
# MAIN TARGETS
# =====================

train:
	@echo "Training $(MODEL)..."
	$(PYTHON) main.py --config $(CONFIG) --train

eval:
	@echo "Evaluating $(MODEL)..."
	$(PYTHON) main.py --config $(CONFIG) --evaluate

predict:
	@echo "Predicting with $(MODEL)..."
	$(PYTHON) main.py --config $(CONFIG) --predict $(SAMPLE)

# =====================
# FULL PIPELINE
# =====================

all: train eval

# =====================
# MULTI-MODEL BENCHMARK
# =====================

benchmark:
	$(MAKE) train MODEL=tfidf_lr
	$(MAKE) eval MODEL=tfidf_lr

	$(MAKE) train MODEL=tfidf_svm
	$(MAKE) eval MODEL=tfidf_svm

	$(MAKE) train MODEL=tfidf_lgbm
	$(MAKE) eval MODEL=tfidf_lgbm

	$(MAKE) train MODEL=bert
	$(MAKE) eval MODEL=bert

# =====================
# CLEAN
# =====================

clean:
	rm -rf models/*
	rm -rf results/*

# =====================
# HELP
# =====================

help:
	@echo "Available commands:"
	@echo "  make train MODEL=tfidf_lr"
	@echo "  make eval MODEL=lgbm_chain"
	@echo "  make predict MODEL=bert SAMPLE=path/to/sample.json"
	@echo "  make benchmark"
	@echo "  make clean"