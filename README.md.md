# Zero-Knowledge Proofs & Oblivious Transfer in Federated Learning

This repository implements an experimental evaluation of **Zero-Knowledge Proofs (ZKP)** for update norm bounding and **1-out-of-N Oblivious Transfer (OT)** for private candidate model selection in **Federated Learning (FL)**.

## Overview

The codebase is structured into three phases:

- **Phase A — ZKP Norm-Bound Proof:** Enforces an L2 norm bound ($\|\delta\|_2 \le 2.048$, with `SCALE = 1000` and `K = 22` range-proof bits) on quantised client updates over a Schnorr group (1024-bit prime modulus `p` and 256-bit subgroup order `q`) using Pedersen commitments, square-relation proofs, CDS OR-proofs, and homomorphic aggregate opening checks.
- **Phase B — 1-out-of-N Oblivious Transfer:** Implements a Chou-Orlandi-style OT protocol for private selection among server-side candidate models (`OT_ETAS = [0.5, 1.0, 1.5, 2.0]`), testing retrieval correctness, sender privacy, and receiver privacy.
- **Phase C — Federated Evaluation:** Runs a 5-client federated logistic regression experiment on a binary diagnosis dataset (`Benign` vs. `Malignant`) with a Dirichlet label-skew split (`alpha = 2.0`), comparing **Plain FedAvg**, **FedAvg + ZKP**, and **FedAvg + ZKP + OT** under clean and malicious-client scenarios (client `4` cycling through `forge_range`, `tamper`, and `signflip` attacks).

## Repository Contents

- `fl_zkp_ot_graphs_manual.py` — Main implementation script covering Schnorr group setup, Phase A & B tests, Phase C training/evaluation, CSV export, and matplotlib chart generation.
- `group_params.json` — Cached Schnorr group parameters (`p` and `q`).
- `experiment_output.txt` — Captured console output from an experiment run.
- `results.csv` — Summary metrics CSV written at the end of Phase C.

## Requirements

- Python 3.x
- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`

## Setup & Usage

1. Install the required Python packages:
   ```bash
   pip install numpy pandas matplotlib scikit-learn