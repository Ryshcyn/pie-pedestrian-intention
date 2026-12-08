# Joint Pedestrian Crossing Intention and Action Prediction with Spatial-Temporal Graph Neural Networks

[中文研究报告](RESEARCH_REPORT.md) · [Back to English README](../README.en.md)

---

## Abstract

In complex urban driving scenarios, recognizing whether a pedestrian is currently walking is insufficient for proactive braking or yielding; autonomous vehicles must jointly infer **crossing intention** and **current action** from short observation windows. Using the PIE (Pedestrian Intention Estimation) benchmark, this study develops a multi-pedestrian heterogeneous spatial-temporal graph framework. Per frame, pedestrians, nearby vehicles, and signal-aware crosswalks are encoded as a spatial interaction graph modulated by ego-vehicle OBD speed via **EgoFiLM** and processed through two **GATv2Conv** layers. Across time, a controlled 2×2 ablation compares a **Causal Temporal GAT** against a **Unidirectional GRU** while quantifying the task-specific impact of per-frame pedestrian gaze (`look`).

Under strict video-level splitting (preventing frame leakage), **Temporal GAT + `look`** achieves the strongest crossing intention performance with **0.8287 F1** (0.9500 Precision, 0.7349 Recall) using only 239,234 parameters (~35% fewer than GRU) and converging within 4 epochs. Two core findings emerge: (1) adding the sparse `look` signal raises intention F1 by **+3.53 points** on Temporal GAT (+4.82 Recall) versus +0.70 on GRU, demonstrating that direct causal temporal attention captures brief behavioral cues far more effectively than recurrent hidden states; and (2) `look` provides no net gain on current action recognition—instead trading Precision for Recall due to curb-side pedestrians who watch oncoming traffic while standing still—confirming that gaze operates primarily as a **pre-crossing intent cue** rather than a locomotion indicator.

---

## 1. Background and Research Questions

### 1.1 Challenges in Urban Pedestrian Behavior Prediction

Anticipating pedestrian crossing behavior remains one of the highest-uncertainty downstream tasks in autonomous driving perception. Unlike vehicles constrained by lane geometry and rigid kinematics, pedestrian decisions depend on tightly coupled social, geometric, and behavioral cues:
- **Multi-agent spatial interactions**: Crossing readiness is shaped jointly by nearby pedestrians (group following), approaching vehicle proximity, crosswalk geometry, and pedestrian traffic-light states.
- **Ego-vehicle coupling**: The ego vehicle's own speed (OBD velocity) directly alters a pedestrian's perceived safety gap and yielding negotiation.
- **Sparse, asynchronous behavioral cues**: High-value cues such as glancing toward oncoming traffic (`look`) occur briefly (active in only ~9.49% of PIE frames) and often precede physical stepping by several frames.

### 1.2 Research Questions

To isolate temporal inductive bias from spatial representation and behavioral features, this study investigates two core questions:

1. **Temporal Inductive Bias (RQ1)**: Given an identical heterogeneous GATv2 spatial encoder and task heads, how do a **Causal Temporal GAT** and a **Unidirectional GRU** compare in accuracy, precision/recall balance, convergence speed, and parameter efficiency?
2. **Task Specificity of Gaze Cues (RQ2)**: When per-frame `is_looking` is added, do crossing intention and current action benefit equally, and do attention-based and recurrent temporal encoders absorb this sparse signal differently?

---

## 2. Dataset Profiling and Leak-Free Experimental Protocol

### 2.1 Multi-Source Alignment and Label Distribution

We align three XML annotation streams across 53 urban driving videos in PIE: frame-level object tracks and behavioral tags (`annotations`), pedestrian-level crossing intention probabilities and static road attributes (`annotations_attributes`), and ego-vehicle OBD speed logs (`annotations_vehicle`).

PIE provides continuous annotator-consensus crossing intention probabilities `intention_prob` $\in [0, 1]$. As shown below, the distribution is strongly bimodal; we therefore binarize labels at threshold `0.5` (`crossing` vs. `not-crossing`) and apply label smoothing (`0.05`) during training to preserve uncertainty near decision boundaries.

![PIE pedestrian intention probability distribution](intention-probability-distribution.png)

### 2.2 Video-Level Splitting and Observation Windows

Random frame- or window-level splitting leaks visually identical backgrounds and adjacent pedestrian poses from the same video across train and validation sets. We enforce a strict **video-level split**:

- **Split ratio**: All 53 videos are partitioned **70% / 15% / 15%** (seed `42`) into train, validation, and test sets.
- **Persistent-pedestrian windowing**: Observation windows span $T = 15$ consecutive frames (`stride = 15`), retaining only target pedestrians $P$ visible across all 15 frames so temporal encoders observe complete trajectories.
- **Sample counts**: Preprocessing yields **12,393 training windows** and **3,292 validation windows**. All four ablation runs evaluate on a fixed 30% validation subsample (987 windows) for consistent early stopping and head-to-head comparison.

---

## 3. Methodology: Multi-Pedestrian Spatial-Temporal Graph Framework

![Overall architecture and data flow](project-architecture.png)

### 3.1 Per-Frame Heterogeneous Spatial Graph

Rather than cropping isolated ego-centric windows per pedestrian, we represent frame $t$ as a single multi-pedestrian spatial graph $G_t = (V_t, E_t, X_t, A_t)$, allowing all pedestrians in the scene to share spatial message passing and interact directly:

| Node / Context | Dim | Feature Layout | Rationale |
| --- | :---: | --- | --- |
| Pedestrian $X_t^{\text{ped}}$ | 6 / 7 | `[cx, cy, w, h, vx, vy]` (+`is_looking` in +`look`) | Normalized geometry, scale, frame-to-frame velocity, and gaze |
| Vehicle $X_t^{\text{veh}}$ | 5 | `[cx, cy, w, h, is_car]` | Up to 6 vehicles closest to the pedestrian centroid |
| Crosswalk $X_t^{\text{cw}}$ | 7 | `[cx, cy, w, h, has_ped_tl, tl_stop, tl_go]` | Up to 2 closest crosswalks folded with effective signal state |
| Ego State $e_t$ | 1 | `[OBD_speed / 80.0]` clipped to $[0, 1]$ | Global speed conditioning via EgoFiLM |

**Effective traffic-light folding**: For each crosswalk, the graph builder prioritizes the nearest pedestrian signal (`pedestrian`) within normalized radius `0.30`; if none exists, it falls back to the nearest regular traffic light (`regular`), encoding red/yellow (`tl_stop`) and green (`tl_go`) directly into the crosswalk node.

**Spatial edges $E_t$**: Every edge carries a 7D attribute vector $[\Delta x, \Delta y, d, \text{onehot}_4(\text{type})]$ across four semantic edge types:
1. **`ped -> ped`**: Bidirectional KNN (`k = 5`) capturing social grouping and follower behavior.
2. **`veh -> ped`**: Directed edges within normalized radius `veh_dist = 0.15` routing nearby vehicle threats to each pedestrian.
3. **`cw -> ped`**: Dense directed edges from crosswalks to all pedestrians providing road-infrastructure context.
4. **`self-loop`**: Preserves self-representations during neighborhood aggregation.

### 3.2 EgoFiLM Conditioning and Shared GATv2 Spatial Encoder

Each node type is linearly projected into a shared hidden space ($d = 128$). Normalized ego OBD speed $e_t$ passes through a two-layer SiLU MLP producing affine scale $\gamma(e_t)$ and shift $\beta(e_t)$ parameters that modulate all frame nodes via Feature-wise Linear Modulation (FiLM):

$$\tilde{h}_i^{(0)} = h_i^{(0)} \odot \left(1 + \gamma(e_t)\right) + \beta(e_t)$$

Compared to simple feature concatenation, FiLM lets ego speed multiplicatively gate spatial sensitivity across every traffic participant. Modulated nodes pass through two 4-head **GATv2Conv** layers (with 7D edge attributes, residual connections, ELU, and LayerNorm). Aligning pedestrian embeddings across $T = 15$ frames produces $H_{\text{seq}} \in \mathbb{R}^{P \times T \times d}$.

### 3.3 Temporal Encoders: Causal Temporal GAT vs. Unidirectional GRU

Both models share identical spatial encoders and prediction heads, differing strictly in temporal modeling:

#### (1) Unidirectional GRU Baseline (`GAT2_GRU_Model`)

![GATv2 and Unidirectional GRU architecture](gru-architecture-corrected.png)

Processes $H_{\text{seq}}$ sequentially through a 2-layer unidirectional GRU ($d = 128$, `dropout = 0.2`) and extracts the final hidden state $z_p = H_{\text{out}}[p, T-1, :]$. Its recurrent gating compresses history step by step, totaling ~369K parameters.

#### (2) Causal Temporal GAT (`GAT2_TempGAT_Model`)

![GATv2 and Causal Temporal GAT architecture](temporal-gat-architecture-corrected.png)

Unrolls each target pedestrian's 15-frame trajectory into a causal temporal chain graph: for every time step $t \in \{0, \dots, T-1\}$, directed edges connect all past and current frames $t' \le t$ to $t$, strictly preventing future leakage. Temporal edge features encode relative lag and causality:

$$a_{t' \to t} = \left[\frac{t - t'}{T},\ \mathbb{I}(t' = t),\ \mathbb{I}(t' < t)\right]$$

All $P$ pedestrian chains in a window are batched into one disjoint PyG graph ($P \times T$ nodes) and processed in parallel by two 4-head **GATv2Conv** layers. Every past frame sits at a 1-hop attention distance from the final frame—enabling direct retrieval of brief early glances—while requiring only ~239K parameters (~35% fewer than GRU).

### 3.4 Task-Specific Heads and Loss Formulation

- **Static road context injection**: A 3D static vector `[is_intersection, has_signal, num_lanes / 4]` (clipped to $[0, 1.5]$) is projected and concatenated **only into the intention head**, as intersection layout informs crossing intent rather than instantaneous leg motion.
- **Class imbalance & label smoothing**: Positive-class BCE weights derived from training label counts (`~0.2155` for intention, `~0.9679` for action); `0.05` label smoothing applied only to intention.
- **Occlusion-aware weighting**: Crossing intention is a video-level human label unaffected by single-frame occlusion (weight `1.0`), whereas frame-level action reliability drops under occlusion—so action loss is weighted `1.0` (none), `0.7` (partial), and `0.3` (full).
- **Per-pedestrian normalized gradient accumulation**: Because pedestrian counts $P$ vary per window, training uses `batch_size = 1` with 8-step gradient accumulation normalized by total valid pedestrian weight $\sum w$, preventing multi-pedestrian scenes from being diluted relative to single-pedestrian windows.

---

## 4. Experimental Protocol and Quantitative Analysis

All four ablation runs use AdamW (`lr = 5e-4`, `weight_decay = 3e-4`), cosine annealing, `dropout = 0.2`, and equal task loss weights (`intention: 1.0, action: 1.0`).

### 4.1 Complete 2×2 Ablation Metrics

![Final F1 comparison](final-results-summary.svg)

#### Table 1: Crossing Intention Prediction

| Temporal Encoder | `look` | Parameters | Early-Stop Epoch | Accuracy | Precision | Recall | F1 | F1 Δ |
| --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Temporal GAT | No | 239,106 | 4 | 0.7437 | 0.9394 | 0.6867 | 0.7934 | — |
| Temporal GAT | Yes | 239,234 | 4 | **0.7822** | **0.9500** | **0.7349** | **0.8287** | **+0.0353** |
| GRU | No | 369,410 | 5 | 0.7626 | 0.9428 | 0.7119 | 0.8112 | — |
| GRU | Yes | 369,538 | 7 | 0.7682 | 0.9345 | 0.7276 | 0.8182 | +0.0070 |

#### Table 2: Current Action Recognition

| Temporal Encoder | `look` | Parameters | Early-Stop Epoch | Accuracy | Precision | Recall | F1 | F1 Δ |
| --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Temporal GAT | No | 239,106 | 4 | **0.6898** | **0.7298** | 0.7808 | **0.7545** | — |
| Temporal GAT | Yes | 239,234 | 4 | 0.6677 | 0.6929 | **0.8183** | 0.7504 | -0.0041 |
| GRU | No | 369,410 | 5 | 0.6677 | 0.7165 | 0.7538 | 0.7347 | — |
| GRU | Yes | 369,538 | 7 | 0.6452 | 0.6759 | 0.8045 | 0.7346 | -0.0001 |

### 4.2 Analytical Insights

#### Finding 1: Causal Temporal Attention Amplifies Sparse Gaze Signals Far Better Than Recurrence
Without `look`, GRU (0.8112 intention F1) slightly outperforms Temporal GAT (0.7934), reflecting recurrence's strong smoothing bias on pure kinematic trajectories. Once `look` is introduced, however, **Temporal GAT surges by +3.53 F1 points to 0.8287**—driven by a **+4.82-point jump in Recall** (0.6867 → 0.7349) while simultaneously improving Precision (0.9394 → 0.9500) and Accuracy (+3.85 points). GRU gains only +0.70 F1 with a slight dip in Precision.

This divergence directly reflects architectural path length: because `is_looking` is active in under 10% of frames, brief glances early in the 15-frame window can decay across GRU's recurrent updates, whereas Causal Temporal GAT attends directly across all $t' \le t$ in one hop to recover pre-crossing pedestrians who have not yet stepped into the road.

#### Finding 2: Gaze Is Strongly Task-Specific — Trading Precision for Recall on Action Recognition
Across both backbones, adding `look` yields zero improvement on action F1 (-0.0041 and -0.0001) and lowers Accuracy by ~2.2 points. Decomposing Precision and Recall explains why: action Recall rises (+3.75 and +5.07 points), but Precision falls almost symmetrically (-3.69 and -4.06 points).

In real traffic, many curb-side pedestrians **stand still (`standing`) while actively watching oncoming cars** for a gap. Feeding `is_looking = 1` into the shared trunk induces false `walking` predictions on stationary observers—quantitatively confirming that gaze is a **pre-crossing intent signal** that should ideally be isolated to the intention branch rather than shared indiscriminately with action classification.

#### Finding 3: Parameter Efficiency and Faster Convergence
Temporal GAT uses 64.7% as many parameters as GRU (~239K vs. ~369K), converges earlier (epoch 4 vs. epochs 5–7), and outperforms GRU on both the baseline action task (0.7545 vs. 0.7347) and the +`look` intention task (0.8287 vs. 0.8182).

---

## 5. Limitations and Future Directions

1. **Structured-only inputs**: Node features rely on bounding boxes and structured annotations without RGB crops or 2D pose skeletons, leaving room for improvement under heavy occlusion or subtle torso-orientation shifts.
2. **Task-isolated gaze engineering**: Rather than injecting binary `is_looking` into the shared spatial trunk, future architectures can route explicit gaze duration/transition features exclusively to the intention branch to avoid action Precision degradation.
3. **Horizon and neighborhood sensitivity**: Current experiments fix $T = 15$, pedestrian KNN `k = 5`, and vehicle radius `0.15`; systematic sensitivity sweeps across observation horizons and spatial radii remain open.
4. **Graph explainability**: Applying counterfactual graph explainers (e.g., edge-mask perturbation via CF-GNNExplainer) is a natural next step to audit how vehicle proximity, signal states, and specific gaze frames drive individual crossing predictions.

---

## 6. Conclusion

This study presents a multi-pedestrian heterogeneous spatial-temporal graph framework on PIE and isolates the interaction between temporal modeling architecture and pedestrian gaze cues through a controlled 2×2 ablation. Pairing **EgoFiLM spatial conditioning** with a **Causal Temporal GAT** and per-frame **`look`** features achieves the highest crossing intention F1 (**0.8287**) with 35% fewer parameters and faster convergence than a unidirectional GRU. Precision–recall decomposition further demonstrates that gaze functions specifically as a pre-crossing intent signal rather than an action proxy, offering actionable guidance for task-decoupled multi-task architectures in autonomous driving perception.
