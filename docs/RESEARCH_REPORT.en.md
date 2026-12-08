# PIE Pedestrian Intention & Action Prediction — Experimental Report

[中文研究报告](RESEARCH_REPORT.md) · [Back to English README](../README.en.md)

## 1. Motivation and Research Questions

Anticipating whether a pedestrian is about to cross an urban street requires reading multiple interacting cues: pedestrian velocity, relative distance to approaching vehicles and crosswalks, traffic-light states, ego-vehicle speed, and whether the pedestrian glances toward oncoming traffic.

Using the PIE (Pedestrian Intention Estimation) dataset, this study models traffic scenes as multi-pedestrian spatial-temporal graphs to jointly predict **crossing intention** (`crossing` / `not-crossing`) and **current action** (`walking` / `standing`), focusing on two questions:

1. Under an identical spatial graph encoder, does a **Causal Temporal GAT** or a **Unidirectional GRU** better model pedestrian temporal dynamics?
2. Does adding per-frame gaze (`is_looking`) improve intention prediction and action recognition equally?

---

## 2. Data Organization and Graph Formulation

### 2.1 Windowing and Leak-Free Splits

- **Observation window**: 15 consecutive frames (stride 15), keeping pedestrians visible across all 15 frames as prediction targets.
- **Video-level split**: All 53 videos are split **70% / 15% / 15%** (seed 42) into train, validation, and test sets so frames from the same video never leak across splits.
- **Scale**: Preprocessing yields 12,393 training windows and 3,292 validation windows; training runs evaluate on a fixed 30% validation subsample (987 windows) for early stopping and model selection.

### 2.2 Heterogeneous Spatial Graph and Ego Modulation

Each frame is represented as a heterogeneous graph over all traffic participants:

- **Pedestrian nodes**: `[cx, cy, w, h, vx, vy]` (6D), expanded to 7D with `is_looking` in +`look` runs.
- **Vehicle nodes**: `[cx, cy, w, h, is_car]` (5D, up to 6 closest vehicles to the pedestrian centroid).
- **Crosswalk nodes**: `[cx, cy, w, h, has_ped_tl, tl_stop, tl_go]` (7D, folding in the nearest effective traffic-light state).
- **Ego context**: Normalized OBD speed (1D), modulating all frame nodes via **EgoFiLM**.
- **Static road context**: `[is_intersection, has_signal, num_lanes / 4]` (3D), concatenated only into the intention head.

Spatial edges include bidirectional pedestrian KNN edges (`k=5`), directed `vehicle -> pedestrian` edges within radius `0.20`, dense `crosswalk -> pedestrian` edges, and self-loops. Edge features (7D) combine relative offsets, Euclidean distance, and a 4D relationship one-hot vector.

---

## 3. Architectures and Training Setup

Both models share a 2-layer, 4-head **GATv2Conv** spatial encoder and differ only in temporal encoding:

1. **Causal Temporal GAT**: Unrolls each pedestrian's 15-frame sequence into a causal chain graph (`t' <= t`, edge features `[dt / T, is_self, is_past]`) processed by 2 layers of 4-head Temporal GATv2.
2. **Unidirectional GRU**: Processes the 15-frame sequence sequentially with a 2-layer unidirectional GRU and takes the final hidden state.

**Training details:**
- **Optimization**: AdamW (`lr=5e-4`, `weight_decay=3e-4`) with cosine annealing and `dropout=0.2`.
- **Variable-size graph batching**: `batch_size=1` with 8-step gradient accumulation normalized by total valid pedestrian weight so windows with many pedestrians are not diluted.
- **Imbalance & occlusion weighting**: Positive-class weights derived from training label statistics (`~0.2155` for intention, `~0.9679` for action); `0.05` label smoothing on intention; occlusion-aware down-weighting (`0.7` partial, `0.3` full) on action labels.

---

## 4. Ablation Results

![Final F1 comparison](final-results-summary.svg)

| Temporal Encoder | `look` Feature | Parameters | Intention F1 | Intention Δ | Action F1 | Action Δ |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Temporal GAT | No | 239,106 | 0.7934 | — | **0.7545** | — |
| Temporal GAT | Yes | 239,234 | **0.8287** | **+0.0353** | 0.7504 | -0.0041 |
| GRU | No | 369,410 | 0.8112 | — | 0.7347 | — |
| GRU | Yes | 369,538 | 0.8182 | +0.0070 | 0.7346 | -0.0001 |

Complete Accuracy, Precision, Recall, F1, and early-stop epochs are recorded in [`results/final_report_metrics.csv`](../results/final_report_metrics.csv).

---

## 5. Discussion and Limitations

1. **Temporal attention captures brief gaze cues better than recurrence**: In PIE, `looking` frames represent less than 10% of observations. Rather than compressing history through a recurrent bottleneck, Causal Temporal GAT lets the final frame attend directly to brief glances earlier in the 15-frame window—explaining its **+3.53 F1** gain versus +0.70 on GRU.
2. **Gaze signals pre-crossing intent, not locomotion**: Neither model improves on action recognition when `look` is added. Pedestrians often look at oncoming traffic while standing at the curb, making gaze strongly predictive of *intent* rather than current *walking* state.
3. **Parameter efficiency**: Temporal GAT uses ~35% fewer parameters than GRU (~239K vs. ~369K) while achieving the highest intention F1 (**0.8287**) and stronger action F1.

### Limitations & Future Work
- Features rely purely on structured annotations without RGB appearance or 2D pose keypoints.
- Experiments fix the window length at 15 frames and pedestrian KNN at `k=5`; sensitivity studies over horizon length and graph neighborhood size remain open.
- Incorporating graph explainability (such as counterfactual edge perturbations) is a natural next step to quantify how vehicles, crosswalk signals, and gaze frames influence specific crossing decisions.
