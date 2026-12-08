# PIE Pedestrian Intention & Action Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-1B365D?logo=python&logoColor=white)](src/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-3B6E9C?logo=pytorch&logoColor=white)](src/models/)
[![PyG](https://img.shields.io/badge/Graph-PyTorch%20Geometric-2A9D8F)](src/graph_builder.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569)](LICENSE)

[中文 README](README.md) · [English Research Report](docs/RESEARCH_REPORT.en.md) · [中文研究报告](docs/RESEARCH_REPORT.md)

A multi-pedestrian spatial-temporal graph learning study on the PIE autonomous-driving dataset. Sharing a common GATv2 spatial encoder, we compare a **Causal Temporal GAT** against a **Unidirectional GRU** and run a 2×2 ablation to measure how per-frame gaze (`look`) cues affect crossing intention versus current action prediction.

---

## Motivation & Research Questions

In autonomous driving, knowing whether a pedestrian is currently walking is not enough—a vehicle needs to read pedestrian kinematics, nearby traffic, crosswalk signals, and its own speed to anticipate **crossing intention** ahead of time.

This project models each traffic frame as a heterogeneous spatial graph and jointly predicts two binary tasks per pedestrian:
- **Crossing Intention**: `crossing` vs. `not-crossing`
- **Current Action**: `walking` vs. `standing`

Our experiments target two concrete questions:
1. Under an identical spatial graph encoder, which temporal backbone performs better—a **Causal Temporal GAT** or a **Unidirectional GRU**?
2. Does adding per-frame pedestrian gaze (`look`) benefit crossing intention and current action equally?

---

## Pipeline & Graph Formulation

1. **Multi-source alignment**: Parse PIE bounding-box tracks, pedestrian attributes, and ego-vehicle OBD speed per frame.
2. **Leak-free splitting**: Group 15 consecutive frames into observation windows and split strictly at the **video level** (70% / 15% / 15%, seed 42) so frames from the same video never leak across splits.
3. **Frame-level spatial graph (GATv2)**: Represent pedestrians, nearby vehicles, and crosswalks (with effective traffic-light state) as nodes, apply EgoFiLM conditioning using normalized ego OBD speed, and run 2 layers of GATv2Conv.
4. **Causal temporal modeling**: Align each target pedestrian's 15-frame embeddings and feed them into either a 2-layer Causal Temporal GAT or a 2-layer Unidirectional GRU.
5. **Dual-head classification**: Predict crossing intention (augmented with static intersection context) and current action via separate MLP heads.

| Node / Global Context | Input Features | Role |
| --- | --- | --- |
| Pedestrian | Position, size, velocity; +`look` adds `is_looking` | Primary prediction targets |
| Vehicle | Position, size, car indicator | Nearby dynamic traffic context |
| Crosswalk | Position, size, associated traffic-light state | Road geometry and signal cues |
| Ego Vehicle | Normalized OBD speed | Global node modulation via EgoFiLM |

Spatial edges connect pedestrians via KNN (`k=5`), nearby vehicles to pedestrians within radius, crosswalks to all pedestrians, plus self-loops. Edge attributes encode relative displacement, distance, and a 4D relationship one-hot vector.

![Project architecture and data flow](docs/project-architecture.png)

---

## Model Architectures

### GATv2 + Unidirectional GRU

![GATv2 and Unidirectional GRU architecture](docs/gru-architecture-corrected.png)

Per-frame pedestrian embeddings form a 15-step sequence processed sequentially by a 2-layer unidirectional GRU; the final hidden state feeds both prediction heads.

### GATv2 + Causal Temporal GAT

![GATv2 and Causal Temporal GAT architecture](docs/temporal-gat-architecture-corrected.png)

Each pedestrian's 15 frame embeddings become nodes in a causal temporal chain graph with directed edges from past frames to the current frame (`t' <= t`). Two Temporal GATv2 layers aggregate history directly via attention using edge features `[dt / T, is_self, is_past]`.

---

## Results & Key Findings

| Temporal Encoder | `look` Feature | Parameters | Intention F1 | Action F1 |
| --- | :---: | ---: | ---: | ---: |
| Temporal GAT | No | 239,106 | 0.7934 | **0.7545** |
| Temporal GAT | Yes | 239,234 | **0.8287** | 0.7504 |
| GRU | No | 369,410 | 0.8112 | 0.7347 |
| GRU | Yes | 369,538 | 0.8182 | 0.7346 |

Full metrics (Accuracy, Precision, Recall, F1) are in [`results/final_report_metrics.csv`](results/final_report_metrics.csv); see the [English Research Report](docs/RESEARCH_REPORT.en.md) for detailed analysis.

![Final F1 comparison](docs/final-results-summary.svg)

**Key Takeaways:**
- **Best intention prediction comes from Temporal GAT + `look`**: Achieves **0.8287 F1** while using ~35% fewer parameters than the GRU model (~239K vs. ~369K).
- **Task-specific gaze effect**: Adding `look` boosts intention F1 by **+3.53 points** on Temporal GAT and **+0.70 points** on GRU, while leaving action F1 essentially flat. This aligns with intuition: looking toward oncoming traffic is a pre-crossing **intent cue**, not a direct proxy for whether the pedestrian is already walking.

---

## Quick Reproduction

### 1. Environment

Requires Python 3.10+, PyTorch 2.x, and PyTorch Geometric:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data Preparation

Obtain the annotations from the [official PIE repository](https://github.com/aras62/PIE) (`annotations/`, `annotations_attributes/`, and `annotations_vehicle/`), then run:

```bash
python src/preprocess.py \
  --pie-root /path/to/PIE_ROOT \
  --output data/processed
```

This builds 15-frame windows (stride 15, seed 42, 70/15/15 video split), yielding 12,393 training windows and 3,292 validation windows (training configs evaluate on a fixed 30% validation subsample of 987 windows).

### 3. Run the 2×2 Ablations

```bash
python src/train.py --config configs/temporal_gat_baseline.yaml
python src/train.py --config configs/temporal_gat_look.yaml
python src/train.py --config configs/gru_baseline.yaml
python src/train.py --config configs/gru_look.yaml
```

Checkpoints are saved under `outputs/` (gitignored). Run `python analysis/plot_final_results.py` to regenerate the SVG summary chart, or `python analysis/analyze_pie_dataset.py --help` for dataset profiling options.

---

## Repository Structure

```text
configs/                 Four 2×2 ablation YAML configurations
src/preprocess.py        PIE XML parsing, video-level split & 15-frame windowing
src/graph_builder.py     Per-frame multi-pedestrian spatial graph builder
src/dataset.py           Sliding-window PyTorch Dataset & static scene encoding
src/models/              GATv2 + GRU and GATv2 + Temporal GAT architectures
src/train.py             Unified training and validation entry point
analysis/                Dataset profiling and SVG results plotting scripts
docs/                    Bilingual research reports and architecture/result visuals
results/                 Final experiment metrics CSV
```

---

## License & Citation

- **License**: All code and documentation in this repository are released under the [MIT License](LICENSE). Raw PIE data and trained weights are not redistributed; please follow the [official PIE dataset license](https://data.nvision2.eecs.yorku.ca/PIE_dataset/).

```bibtex
@inproceedings{Rasouli2019PIE,
  author    = {Amir Rasouli and Iuliia Kotseruba and Toni Kunic and John K. Tsotsos},
  title     = {PIE: A Large-Scale Dataset and Models for Pedestrian Intention Estimation and Trajectory Prediction},
  booktitle = {International Conference on Computer Vision (ICCV)},
  year      = {2019}
}
```
