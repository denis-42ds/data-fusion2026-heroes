# ──────────────────────────────────────────────────────────────────────────────
# Heroes VRPTW — Makefile
# ──────────────────────────────────────────────────────────────────────────────
#
# Customisable variables (override on command line):
#   OUT=my_solution.csv   — output filename inside solutions/ (default: submit.csv)
#
# Examples:
#   make solve                          → solutions/submit.csv
#   make solve OUT=experiment_v2.csv    → solutions/experiment_v2.csv
#   make evaluate OUT=experiment_v2.csv → evaluate solutions/experiment_v2.csv
# ──────────────────────────────────────────────────────────────────────────────

IMAGE      := heroes-vrptw
DATA_DIR   := $(PWD)/data
SOLUTIONS  := $(PWD)/solutions
SRC        := $(PWD)/src

# Output filename — override with: make solve OUT=my_run.csv
OUT        ?= submit.csv

# Full paths used internally
OUT_HOST   := $(SOLUTIONS)/$(OUT)
OUT_DOCKER := solutions/$(OUT)

.PHONY: help build solve evaluate notebook shell install-local solve-local evaluate-local clean

# ── default target ────────────────────────────────────────────────────────────
.DEFAULT_GOAL := help

help: ## Show this help message
	@echo ""
	@echo "  Heroes VRPTW — command reference"
	@echo "  ════════════════════════════════════════════════════════"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	    | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Variables:"
	@echo "    OUT=<filename>   Output CSV name inside solutions/ (default: submit.csv)"
	@echo ""
	@echo "  Examples:"
	@echo "    make build"
	@echo "    make solve"
	@echo "    make solve OUT=run_v2.csv"
	@echo "    make evaluate OUT=run_v2.csv"
	@echo "    make notebook"
	@echo "    make solve-local OUT=local_test.csv"
	@echo ""

# ── Docker targets ────────────────────────────────────────────────────────────
build: ## Build Docker image (heroes-vrptw)
	docker build -t $(IMAGE) .

solve: build ## Run solver in Docker  →  solutions/$(OUT)
	@mkdir -p $(SOLUTIONS)
	docker run --rm \
	    -v $(DATA_DIR):/app/data:ro \
	    -v $(SOLUTIONS):/app/solutions \
	    $(IMAGE) \
	    python src/solver.py --data data/ --out $(OUT_DOCKER)
	@echo ""
	@echo "  Solution written to: $(OUT_HOST)"

evaluate: build ## Evaluate solutions/$(OUT) in Docker
	@mkdir -p $(SOLUTIONS)
	docker run --rm \
	    -v $(DATA_DIR):/app/data:ro \
	    -v $(SOLUTIONS):/app/solutions:ro \
	    $(IMAGE) \
	    python src/evaluate.py $(OUT_DOCKER) --data data/ --detail

notebook: build ## Launch JupyterLab at http://localhost:8888
	@mkdir -p $(SOLUTIONS)
	docker run --rm -it \
	    -v $(DATA_DIR):/app/data:ro \
	    -v $(SOLUTIONS):/app/solutions \
	    -v $(PWD)/notebooks:/app/notebooks \
	    -v $(SRC):/app/src \
	    -p 8888:8888 \
	    $(IMAGE) \
	    jupyter lab \
	        --ip=0.0.0.0 \
	        --port=8888 \
	        --no-browser \
	        --allow-root \
	        --ServerApp.token='' \
	        --ServerApp.password='' \
	        --notebook-dir=/app/notebooks

shell: build ## Interactive shell inside Docker
	docker run --rm -it \
	    -v $(DATA_DIR):/app/data:ro \
	    -v $(SOLUTIONS):/app/solutions \
	    -v $(SRC):/app/src \
	    $(IMAGE) bash

# ── Local targets (no Docker) ─────────────────────────────────────────────────
install-local: ## Install Python deps locally (pip)
	pip install -r requirements.txt

solve-local: ## Run solver locally  →  solutions/$(OUT)
	@mkdir -p $(SOLUTIONS)
	PYTHONPATH=$(SRC) python $(SRC)/solver.py \
	    --data $(DATA_DIR)/ \
	    --out $(OUT_HOST)
	@echo ""
	@echo "  Solution written to: $(OUT_HOST)"

evaluate-local: ## Evaluate solutions/$(OUT) locally
	PYTHONPATH=$(SRC) python $(SRC)/evaluate.py $(OUT_HOST) \
	    --data $(DATA_DIR)/ --detail

# ── Housekeeping ──────────────────────────────────────────────────────────────
clean: ## Remove Docker image and all solution CSVs
	-docker rmi $(IMAGE) 2>/dev/null || true
	-rm -f $(SOLUTIONS)/*.csv
	@echo "Cleaned."
