# YOLO-Crack-Pro: Lightweight Pavement Crack Segmentation & GIS Monitoring Platform

An end-to-end pavement crack inspection system combining a lightweight instance segmentation architecture (**YOLO-Crack-Pro**, 3.4M parameters) with a real-time **Streamlit + SQLite + Pydeck** monitoring and GIS heatmap dashboard.

## Key Highlights
- **67% Parameter Reduction & 2× Speedup:** Achieves **0.813 Mask mAP@0.5** (vs. 0.828 baseline) while cutting parameters from 10.3M to **3.4M** and reducing average inference latency from 112.6 ms to **55.6 ms** (P95: **57.5 ms**).
- **Crack-Specialized Operators:** Integrates **ARConv** (asymmetric 1×5 / 5×1 rectangular convolutions in Backbone P3/P4), **PolaFormer** (polarity-aware attention replacing C2PSA in P5), **DSConv** (dynamic snake convolution in Neck for topological continuity), and **ABL** (Active Boundary Loss).
- **Ablation & Anti-Overfitting Insight:** Empirically diagnosed data starvation when over-stacking heavy modules (`OverLoCK` + `DN-FPN`, 14.6M params, dropping mAP@0.5 to 0.702 on 3,717 images), motivating a principled lightweight Nano redesign.
- **Full-Stack Inspection Platform:** Decoupled multi-page Streamlit dashboard (`Live`, `History`, `Map`, `Status`) featuring OpenCV mask-area severity grading, virtual GPS synchronization, SQLite persistence, and Pydeck GIS heatmaps.

## Quantitative Results (3,717-Image Crack Dataset, 179-Frame Video Stream)
<img width="1920" height="1920" alt="train_batch0" src="https://github.com/user-attachments/assets/80d93622-14a0-424e-989a-a797e08c2e85" />

| Model Architecture | Params (M) | Custom Modules | Mask mAP@0.5 | Mask mAP@0.5:0.95 | Avg Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **YOLO26s-seg (Baseline)** | 10.3 | Official baseline | **0.828** | **23.5%** | 112.6 | 151.4 |
| **YOLO-Crack-Pro (Heavy S)** | 14.6 | ARConv + DSConv + Pola + ABL + OverLoCK + DN-FPN | 0.702 | 20.5% | > 135.0 | — |
| **YOLO-Crack-Pro (Nano)** | **3.4** | **ARConv + DSConv + Pola + ABL** | 0.813 | 22.3% | **55.6** | **57.5** |

## Project Structure
- `model/` — Custom YOLO-Crack-Pro modules (`ARConv`, `PolaFormer`, `DSConv`, `ABL`), YAML configs, and training scripts
- `platform/` — Multi-page Streamlit application (`Live`, `History`, `Map`, `Status`), virtual GPS engine, and SQLite utilities
- `assets/` — System architecture diagram and dashboard screenshots

## Quick Start
```bash
# 1. Install dependencies (Python 3.10+, PyTorch 2.1.2 + CUDA 12.1)
pip install -r requirements.txt

# 2. Launch the Streamlit monitoring dashboard
streamlit streamlit run Platform/viewer/app.py
