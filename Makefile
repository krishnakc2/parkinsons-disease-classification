.PHONY: setup download_data train eval report clean test

# Environment setup
setup:
	@echo "Setting up environment..."
	conda env create -f environment.yml -n parkinsons_multimodal || conda env update -f environment.yml -n parkinsons_multimodal
	@echo "Environment setup complete. Activate with: conda activate parkinsons_multimodal"

# Alternative pip setup
setup-pip:
	@echo "Setting up environment with pip..."
	python -m venv venv
	source venv/bin/activate && pip install -r requirements.txt

# Data download
download_data:
	@echo "Downloading datasets..."
	python -m src.data.download_data

# Training targets
train-drawings:
	python -m src.training.train --config configs/baseline_2d_drawings.yaml

train-mri-2d:
	python -m src.training.train --config configs/mri_2d_mil.yaml

train-mri-3d:
	python -m src.training.train --config configs/mri_3d.yaml

train-fusion:
	python -m src.training.train --config configs/fusion_late.yaml

# Evaluation
eval:
	python -m src.training.eval --checkpoint $(CHECKPOINT) --split test

# Generate reports
report:
	python -m src.utils.generate_report

# Run tests
test:
	pytest tests/ -v

# Code formatting
format:
	black src/ tests/
	flake8 src/ tests/

# Clean outputs
clean:
	rm -rf outputs/*
	rm -rf reports/*.png reports/*.json
	find . -type d -name "__pycache__" -exec rm -rf {} +

# Full pipeline
all: setup download_data train-drawings train-mri-2d train-fusion report

# Help
help:
	@echo "Available targets:"
	@echo "  setup          - Create conda environment"
	@echo "  setup-pip      - Create pip virtual environment"
	@echo "  download_data  - Download Kaggle datasets"
	@echo "  train-drawings - Train drawings-only baseline"
	@echo "  train-mri-2d   - Train MRI 2D MIL model"
	@echo "  train-mri-3d   - Train MRI 3D model"
	@echo "  train-fusion   - Train late fusion model"
	@echo "  eval           - Evaluate model (specify CHECKPOINT=path)"
	@echo "  report         - Generate final reports"
	@echo "  test           - Run unit tests"
	@echo "  format         - Format code"
	@echo "  clean          - Clean outputs"
	@echo "  all            - Run full pipeline"