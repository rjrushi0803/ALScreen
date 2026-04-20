# ALScreen

**ALScreen** is an AI-powered virtual screening tool that leverages active learning to efficiently screen large compound libraries against biological targets.

## Overview

Traditional virtual screening methods can be computationally expensive when applied to large chemical libraries. ALScreen addresses this by using an iterative active learning approach — training predictive models on a small set of known compounds and intelligently selecting the most promising candidates for further evaluation.

## Key Features

- **Active Learning Pipeline** — Iteratively refines predictions to identify high-potential compounds with minimal computational cost.
- **Multi-Model Ensemble** — Combines multiple AI/ML architectures to improve prediction accuracy and reliability.
- **Uncertainty-Guided Selection** — Prioritizes compounds where model predictions are most uncertain, maximizing information gain in each iteration.
- **Command-Line Interface** — Simple CLI-based workflow for easy integration into existing computational pipelines.

## Requirements

- Python 3.10
- CUDA-compatible GPU (developed with RTX 4090, CUDA 12.2)
- Conda package manager

## Installation

```sh
git clone https://github.com/rjrushi0803/ALScreen.git
cd ALScreen
conda env create -f environment.yml
conda activate ALScreen
```

## License

This project is proprietary and confidential. Unauthorized distribution or reproduction is prohibited.
