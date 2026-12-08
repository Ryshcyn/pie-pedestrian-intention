# PIE Pedestrian Intention & Action Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-1B365D?logo=python&logoColor=white)](src/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-3B6E9C?logo=pytorch&logoColor=white)](src/models/)
[![PyG](https://img.shields.io/badge/Graph-PyTorch%20Geometric-2A9D8F)](src/graph_builder.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569)](LICENSE)

[English README](README.en.md) · [中文研究报告](docs/RESEARCH_REPORT.md) · [English Report](docs/RESEARCH_REPORT.en.md)

基于 PIE 自动驾驶行人数据集的时空图神经网络实验：在共享 GATv2 空间编码器的前提下，对比因果 Temporal GAT 与单向 GRU 两种时间建模方式，并通过 2×2 消融实验分析行人注视特征（`look`）对过街意图和当前动作预测的不同影响。

---

## 研究动机与核心问题

在真实自动驾驶场景中，仅仅识别行人“此刻有没有在走”并不够——车辆需要结合行人位置、速度、周围车辆、人行横道信号灯以及自车车速，提前判断行人**是否准备过街**。

本项目把每一帧交通场景构造成一张多对象空间图，同时预测行人的两项二分类标签：
- **过街意图（Intention）**：`crossing` / `not-crossing`
- **当前动作（Action）**：`walking` / `standing`

实验围绕两个核心问题展开：
1. 在相同的空间图编码器下，**因果 Temporal GAT** 与 **单向 GRU** 哪种时间建模方式更合适？
2. 逐帧加入行人注视信号（`look`）后，意图预测和动作识别是否会获得同样的提升？

---

## 方法与图结构设计

1. **多源标注对齐**：解析 PIE 的目标框、行人属性与自车 OBD 车速，按帧对齐。
2. **防泄漏划分**：以连续 15 帧为一个观察窗口，按**视频粒度**划分训练 / 验证 / 测试集（70% / 15% / 15%，随机种子 42），避免同一视频的相邻帧跨集合泄漏。
3. **帧级空间图（GATv2）**：每帧包含行人、邻近车辆与人行横道节点，并用自车归一化车速通过 EgoFiLM 调制全部节点特征，再经过两层 GATv2 聚合空间关系。
4. **因果时间建模**：跨 15 帧对齐同一行人的空间表示，分别接入两层因果 Temporal GAT 或两层单向 GRU。
5. **双头多任务输出**：使用独立的意图头（拼接静态路口先验）和动作头，逐行人输出预测结果。

| 节点 / 全局上下文 | 输入特征 | 作用 |
| --- | --- | --- |
| 行人 | 位置、尺寸、速度；+`look` 实验增加 `is_looking` | 主要预测对象 |
| 车辆 | 位置、尺寸、是否小轿车 | 表达邻近动态交通参与者 |
| 人行横道 | 位置、尺寸、关联信号灯状态 | 提供过街环境与灯态约束 |
| 自车状态 | 归一化 OBD 车速 | 通过 EgoFiLM 全局调制节点表示 |

空间边涵盖行人 KNN 双向边（`k=5`）、邻近车辆指向行人的有向边、人行横道指向行人的有向边以及全节点自环；边特征包含相对位移、距离与关系类型 one-hot。

![PIE 行人过街意图与动作预测项目流程](docs/project-architecture.png)

---

## 模型架构对比

### GATv2 + 单向 GRU

![GATv2 与单向 GRU 模型架构](docs/gru-architecture-corrected.png)

空间编码后的行人特征按时间组成 15 帧序列，由两层单向 GRU 顺序处理，取最后一帧隐藏状态送入双任务预测头。

### GATv2 + 因果 Temporal GAT

![GATv2 与因果 Temporal GAT 模型架构](docs/temporal-gat-architecture-corrected.png)

将每个行人的 15 帧表示展开为时间链图，只建立从过去帧指向当前帧的因果边（含自环），边特征编码归一化时间差、自环标记与历史标记。两层 Temporal GATv2 通过注意力直接聚合历史帧信息。

---

## 实验结果与发现

| 时间编码器 | `look` 特征 | 参数量 | 意图 F1 | 动作 F1 |
| --- | :---: | ---: | ---: | ---: |
| Temporal GAT | 否 | 239,106 | 0.7934 | **0.7545** |
| Temporal GAT | 是 | 239,234 | **0.8287** | 0.7504 |
| GRU | 否 | 369,410 | 0.8112 | 0.7347 |
| GRU | 是 | 369,538 | 0.8182 | 0.7346 |

完整指标（Accuracy / Precision / Recall / F1）见 [`results/final_report_metrics.csv`](results/final_report_metrics.csv)，详细分析见 [中文研究报告](docs/RESEARCH_REPORT.md)。

![最终实验 F1 结果对比](docs/final-results-summary.svg)

**主要结论：**
- **Temporal GAT + `look` 取得最佳意图预测效果**：意图 F1 达到 **0.8287**，在参数量更小（约 23.9 万，比 GRU 少约 35%）的情况下反超 GRU。
- **`look` 对意图预测增益显著，但对动作识别几乎无影响**：加入 `look` 后，Temporal GAT 的意图 F1 提升 **3.53 个百分点**，GRU 提升 **0.70 个百分点**，而动作 F1 基本持平。这印证了“注视车辆”是典型的**过街前意图信号**，并不等同于已经迈步的行走动作。

---

## 快速复现

### 1. 环境准备

需要 Python 3.10+、PyTorch 2.x 与 PyTorch Geometric：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 获取数据并预处理

从 [PIE 官方仓库](https://github.com/aras62/PIE) 获取标注文件（本地目录需包含 `annotations/`、`annotations_attributes/` 和 `annotations_vehicle/`），然后执行预处理：

```bash
python src/preprocess.py \
  --pie-root /path/to/PIE_ROOT \
  --output data/processed
```

默认参数为 15 帧窗口、步长 15、随机种子 42、按视频 70/15/15 划分（共得到 12,393 个训练窗口和 3,292 个验证窗口，训练配置中固定抽取 30% 验证集共 987 个窗口）。

### 3. 运行 2×2 消融训练

```bash
python src/train.py --config configs/temporal_gat_baseline.yaml
python src/train.py --config configs/temporal_gat_look.yaml
python src/train.py --config configs/gru_baseline.yaml
python src/train.py --config configs/gru_look.yaml
```

训练权重保存在 `outputs/`（Git 忽略）。运行 `python analysis/plot_final_results.py` 可重绘结果对比图；`python analysis/analyze_pie_dataset.py --help` 可查看数据集统计脚本用法。

---

## 目录结构

```text
configs/                 4 组 2×2 消融实验配置
src/preprocess.py        PIE XML 解析、视频级划分与 15 帧窗口生成
src/graph_builder.py     帧级多行人空间图构建
src/dataset.py           多行人滑窗数据集与静态场景特征编码
src/models/              GATv2 + GRU 与 GATv2 + Temporal GAT 模型
src/train.py             统一训练与验证入口
analysis/                数据集统计与实验结果绘图脚本
docs/                    中英文研究报告与架构/结果图
results/                 最终实验指标 CSV
```

---

## 许可与引用

- **代码许可**：本仓库代码与文档采用 [MIT License](LICENSE)；PIE 数据集请遵守 [PIE 官方使用条款](https://data.nvision2.eecs.yorku.ca/PIE_dataset/)，原始数据与模型权重不随仓库分发。

```bibtex
@inproceedings{Rasouli2019PIE,
  author    = {Amir Rasouli and Iuliia Kotseruba and Toni Kunic and John K. Tsotsos},
  title     = {PIE: A Large-Scale Dataset and Models for Pedestrian Intention Estimation and Trajectory Prediction},
  booktitle = {International Conference on Computer Vision (ICCV)},
  year      = {2019}
}
```
