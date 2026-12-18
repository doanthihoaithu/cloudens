# ClouDens: Operational Context-Aware Anomaly Detection for Large-scale Cloud System Monitoring

[![TNSM](https://img.shields.io/badge/IEEE%20TNSM-published-brightgreen.svg)](https://doi.org/10.1109/TNSM.2026.3761553)
[![arXiv](https://img.shields.io/badge/arXiv-2607.18127-b31b1b.svg)](https://arxiv.org/abs/2607.18127)
[![paper PDF](https://img.shields.io/badge/paper-PDF-red.svg)](paper/cloudens_with_licensed.pdf)
[![dataset DOI](https://img.shields.io/badge/dataset%20DOI-10.5281%2Fzenodo.14062900-blue.svg)](https://doi.org/10.5281/zenodo.14062900)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repository contains the official implementation and replication package for our paper **"ClouDens: Operational Context-Aware Anomaly Detection for Large-scale Cloud System Monitoring"**, published in **IEEE Transactions on Network and Service Management (TNSM)**, vol. 24, pp. 741–757, 2027 ([doi:10.1109/TNSM.2026.3761553](https://doi.org/10.1109/TNSM.2026.3761553)). The accepted manuscript is in [`paper/cloudens_with_licensed.pdf`](paper/cloudens_with_licensed.pdf).

ClouDens is an ensemble-based anomaly detection framework built on spatio-temporal graph neural networks (ST-GNNs), with features tailored for large-scale cloud telemetry. This repository includes scripts for every step of the pipeline — data pre-processing, model training, anomaly scoring, ensembling, and evaluation/plotting — configured end-to-end with [Hydra](https://github.com/facebookresearch/hydra) so experiments can be reproduced or swept from the command line.

## Authors

Thu T. H. Doan, Mohammad Saiful Islam, Andriy Miranskyy, Ngoc-Thanh Nguyen, Rogardt Heldal, and Patrizio Pelliccione

**Manuscript (LaTeX source):** [Overleaf project](https://www.overleaf.com/project/685e823919f4a5ae46916b44) and its synchronized GitHub repository [doanthihoaithu/ClouDens_TNSM2026](https://github.com/doanthihoaithu/ClouDens_TNSM2026) — *both private, accessible to the authors only.*


## 🔍 Overview

![ClouDens workflow](figures/readme/overview_revised.png)

<table>
  <tr>
    <td width="33%" align="center" valign="top"><img src="figures/readme/api_signals_to_mtsad.png" alt="Telemetry-driven anomaly detection for LCS monitoring"></td>
    <td width="33%" align="center" valign="top"><img src="figures/readme/graph_with_weights.png" alt="Operational-context graph"></td>
    <td width="33%" align="center" valign="top"><img src="figures/readme/results_by_window_VUS-PR.png" alt="VUS-PR across sliding-window sizes"></td>
  </tr>
  <tr>
    <td valign="top"><sub><b>Input.</b> Telemetry logs of distributed RESTful API calls (a) are aggregated into multivariate time series (b), the input of forecasting-based detection models.</sub></td>
    <td valign="top"><sub><b>Operational-context graph.</b> Nodes are API activities; edges link activities of the same component and endpoint, weighted (0.8 / 0.6 / 0.2) by shared HTTP method and communication role.</sub></td>
    <td valign="top"><sub><b>VUS-PR</b> across sliding-window sizes on <code>4xx count</code> and <code>5xx count</code>. <code>-ctx</code>: BigST with the operational-context graph (A3T-GCN always uses it); <code>*</code>: with the sparsity indicator.</sub></td>
  </tr>
</table>

Large-scale cloud systems (LCSs) continuously emit high-dimensional, multivariate telemetry describing the activities of distributed cloud services. Detecting anomalies in this telemetry is hard for three reasons: **(C1)** high dimensionality, **(C2)** complex spatio-temporal dependencies among services, and **(C3)** severe sparsity caused by intermittently active services (99.02% of the values of a `5xx` subset are inactive).

ClouDens is an *operational context-aware* anomaly detection framework that addresses these challenges in three modules:

1. **Telemetry decomposition and pre-processing** — the pivoted telemetry is split into semantically coherent subsets by HTTP status-code group (`4xx`, `5xx`) and aggregation function (`count`, `avg`, `min`, `max`); inactive values are imputed (zero, mean or median).
2. **Context-aware spatio-temporal forecasting** — for each subset, an *operational-context graph* is built from the contextual attributes encoded in the API activity names (no numerical telemetry is used); each node carries its metric value and an optional binary *sparsity indicator*. A Spatio-Temporal Graph Neural Network (STGNN) backbone forecasts the next value. ClouDens is model-agnostic: A3T-GCN and BigST are used as representative backbones.
3. **Anomaly scoring with ensemble post-processing** — the mean absolute forecasting error of a subset is its continuous anomaly score (evaluated with AUC-PR and VUS-PR); the *Likelihood Function* turns it into a likelihood score that is thresholded at a fixed percentile (p = 99.7) and the subset-level decisions are fused by *one-vote (OR)* ensembling (evaluated with the NAB score and the confusion matrix).

### Key results

Evaluated on the [IBM Cloud Telemetry Dataset](https://doi.org/10.5281/zenodo.14062900) (5 weeks of training, 3 months of testing, 19 ground-truth anomaly windows) against two temporal-only baselines, GRU and Anomaly Transformer:

- Graph-based forecasting within ClouDens outperforms the temporal-only baselines in VUS-PR and NAB score on the `5xx count` subset. In the main setting, the best configuration, **ClouDens-BigST-ctx\***, reaches a **Low-FN NAB score of 22.95**, more than twice the **11.05** of the strongest temporal-only baseline, and detects 7 instead of 5 anomaly windows under the same alarm budget.
- Operational-context modeling, sparsity imputation and the choice of forecasting backbone have *telemetry-dependent* effects: no single STGNN backbone dominates across subsets.
- Subset-level ensembling broadens anomaly coverage at the cost of additional false positives.

### What this repository contains

- Pre-processing of the IBM Cloud dataset into per-HTTP-status-code / per-aggregation telemetry subsets, operational-context graph construction, sparsity imputation
- Forecasting models behind one train/predict interface: the STGNN backbones **A3T-GCN** and **BigST** (with or without the operational-context graph and the sparsity indicator), the temporal-only baselines **GRU** and **Anomaly Transformer**, and further models explored during development (GDN, TranAD, OmniAnomaly, USAD, MTAD-GAT, GST-Pro, STGformer, STformer, MAGE)
- Anomaly scoring (mean forecasting error, Likelihood Function, Mahalanobis distance), a grid search over the scoring parameters, and subset-level ensembling
- Evaluation with AUC-PR, VUS-PR, NAB scores (Standard and Reward Low FN profiles) and the confusion matrix
- Slurm scripts for the HPC runs, and a Streamlit results explorer that produces the figures of the paper

---

## 1 Requirements

- **Python**: 3.11 or 3.12 (the paper's experiments ran with Python 3.11.6, PyTorch 2.12.1 and CUDA 12.6 on an NVIDIA A100 80 GB GPU; Python 3.12.2 is used for the analysis)
- **Operating System**: Linux (HPC cluster with Slurm for training), Windows or macOS for the analysis and the results explorer
- **Tools**: Python, `pip`, a terminal

## 2 Setup Instructions

### 2.1 Clone the Repository
```bash
git clone https://github.com/doanthihoaithu/cloudens.git
cd cloudens
```

### 2.2 Create and Activate a Virtual Environment
```bash
python -m venv venv
```
- **Windows**: `venv\Scripts\activate`
- **macOS/Linux**: `source venv/bin/activate`

### 2.3 Install Dependencies
```bash
pip install -r requirements.txt
```
Key dependencies: `torch`, `torch_geometric`, `torch-geometric-temporal` (STGNN models), `tensorflow`/`keras` (GRU baseline), `hydra-core`/`omegaconf` (configuration), `pandas`/`pyarrow`/`fastparquet` (data I/O), `scikit-learn`/`scipy` (scaling, Mahalanobis distance), `matplotlib` (figures), `streamlit`/`altair`/`vl-convert-python` (results explorer and its PDF / PNG exports).

### 2.4 Create Your Local Config
`conf/config.yaml` is git-ignored (it's the file you'll edit for your own runs). Seed it from the tracked example:
```bash
cp conf/config.yaml.example conf/config.yaml   # or conf/paper.yaml: the settings of the paper (§9)
```

### 2.5 Directory Structure
```plaintext
cloudens/
├── conf/                         # config.yaml.example (tracked) + your local config.yaml (git-ignored)
├── paper/                        # accepted manuscript (PDF)
├── src/                          # source code (see §4)
│   ├── model_wrappers/           # forecasting models behind one train/predict interface
│   ├── plotting/                 # figure scripts (plot_figures, plot_fpr, plot_imputation_*)
│   └── metrics/                  # VUS-PR / range-based metrics
├── streamlit_result_visualization/  # results explorer + merging of grid-search results (see §6.6)
├── data/                         # git-ignored — populate as described in §3
│   ├── massaged/                 # pivoted input data (pivoted_data_all.parquet), extracted subsets
│   └── labels/                   # anomaly window labels (anomaly_windows.csv)
├── experimental_results/         # result CSVs of an earlier version of the paper (not used by the current one)
├── figures/                      # generated figures; figures/readme/ holds the figures of this README
├── slurm/                        # Slurm wrappers of the commands of §6 (see §8)
├── trained_models[_log1p]/       # git-ignored — models, scores and grid-search outputs (see §7)
└── merged_results/               # git-ignored — merged grid-search tables, ensembles, analyses
```

## 3 Data Source
The data required for this project is provided in the following dataset:
> Islam, M. S., Rakha, M. S., Pourmajidi, W., Sivaloganathan, J., Steinbacher, J., & Miranskyy, A. (2024).
> Dataset for the paper "Anomaly Detection in Large-Scale Cloud Systems: An Industry Case and Dataset" (v1.0) [Data set].
> Zenodo. https://doi.org/10.5281/zenodo.14062900

Download the pivoted data and anomaly labels into `data/`:
```bash
mkdir -p data/labels data/massaged
curl -L -o data/labels/anomaly_windows.csv https://zenodo.org/records/14062900/files/anomaly_windows.csv?download=1
curl -L -o data/massaged/pivoted_data_all.parquet https://zenodo.org/records/14062900/files/pivoted_data_all.parquet?download=1
```

Following the protocol of Islam *et al.*, January 26 – February 29, 2024 is used for training (30% of it for validation) and March 1 – May 31, 2024 for testing. The test period contains 19 ground-truth anomaly windows (967 of 26,488 timestamps, ≈3.65%) from three sources: Issue Tracker, Instant Messenger and Test Log. Each `5xx` subset has 2,406 features (99.02% sparsity), each `4xx` subset 4,085 features (94.74% sparsity).

![Aggregated 5xx count telemetry over the test period](figures/readme/time_series_5xx_count_zero_6.5in_anomalies_7_12_15.png)

*Aggregated (normalized) `5xx count` telemetry over the test period, with the ground-truth anomaly windows colored by source.*

## 4 Source Code (`src/`)

### 4.1 Data pipeline
- **`preprocessing.py`** — core data preparation: loads a telemetry subset, builds the operational-context adjacency matrix, and filters the training/testing anomaly windows.
- **`ibm_dataset_loader.py`** — `IBMDatasetLoader`: loads a subset's parquet/labels, builds the train/valid/test tensors, imputes and scales the features (optional `log1p` of the counts), adds the sparsity indicator, and exposes the metadata (node ids, test index, test labels) used by every downstream script.
- **`run_preprocessing.py`** — Hydra entrypoint. Extracts one or many telemetry subsets to `data/massaged/extracted/<subset>/` according to `data_preparation_pipeline`.
- **`time_graph_construction.py`** — times the construction of the operational-context graph of every subset (naive vs. grouped implementation; cost analysis, EQ3).

### 4.2 Models (`src/model_wrappers/`)
Each file wraps one forecasting model behind a common train/predict interface. The models evaluated in the paper:

| Paper name | Wrapper | Results folder |
|---|---|---|
| GRU | `GRUWrapper.py` | `GRU/` |
| Anom.Trans. | `AnomalyTransformerWrapper.py` (with a one-step forecasting head) | `AnomalyTransformer/` |
| ClouDens-A3T / ClouDens-A3T\* | `A3TGCNWrapper.py` | `A3TGCN/`, `A3TGCN_null_padding_feature/` |
| ClouDens-BigST / ClouDens-BigST\* | `BigSTWrapper.py` (`use_spatial: false`, learned graph only) | `BigST/`, `BigST_null_padding_feature/` |
| ClouDens-BigST-ctx / ClouDens-BigST-ctx\* | `BigSTWrapper.py` (`use_spatial: true`, operational-context graph) | `BigST_spatial/`, `BigST_null_padding_feature_spatial/` |

`*` = with the sparsity indicator (`null_padding_feature: true`). Further wrappers explored during development: `GDNWrapper.py`, `TranADWrapper.py`, `OmniAnomalyWrapper.py`, `USADWrapper.py`, `MTADGATWrapper.py`, `GSTPROWrapper.py`, `STGformerWrapper.py`, `STformerWrapper.py`, `MAGEWrapper.py`.

### 4.3 Training, scoring & ensembling
- **`run_training_single_model.py`** — Hydra entrypoint. Trains the model selected by `evaluation.use_model` on the subset selected by `data_preparation_pipeline.features_prep.filter`, saves its forecasts and errors on all splits (`model_outputs.py`), computes the anomaly scores, and runs the grid search over the scoring parameters.
- **`run_training_multiple_models.py`** — sweeps `multiple_evaluation` (models × sliding windows × subsets × imputation strategies × sparsity-indicator options) through the same path.
- **`rerun_grid_search.py`** — re-runs the grid search of some scoring strategies from the saved anomaly scores, without retraining; `--likelihood-pr` adds AUC-PR / VUS-PR of the likelihood scores.
- **`ensemble_subsets.py`** — subset-level ensembles from a merged grid-search table: per model, window and score normalization, the setting of each subset is chosen on the test NAB score or on the train + valid splits only (no test labels), and combinations of subsets are evaluated with one-vote (OR) and majority voting.
- **`run_ensemble_approach.py`**, **`run_ensemble_approach_new.py`** — earlier ensembling scripts (combinations of trained base models / of their optimal configurations).
- **`anomaly_likelihood.py`** — the Likelihood Function (short/long rolling windows W′ and W) on the anomaly scores.
- **`nab_scoring.py`** — NAB scoring under the Standard and Reward Low FN (`reward_fn`) profiles.
- **`metrics/`** — `Metric` base class and the VUS-PR implementation (`metrics/ffvus/`).
- **`utils.py`** — shared helpers: random seeds, Mahalanobis distance, adjacency-matrix construction, project-root resolution, etc.
- **`convert_anomaly_scores.py`**, **`convert_predictions_for_assembles.py`** — convert result files written as CSV by earlier versions to the smaller parquet files written now.

### 4.4 Analysis & figures
- **`analysis_results.py`** — merges grid-search and computation-time results across models and sliding windows and extracts each model's optimal scoring parameters.
- **`contribution_analysis.py`** — evidence for the contributions of the paper from a merged grid-search file (per experiment cell, best configuration of every model).
- **`compare_forecast_baselines.py`** — compares the forecasting errors of the models with naive forecasts (persistence, mean) of the same data.
- **`plotting/plot_figures.py`** — time-series and detected-anomaly figures for a chosen model / subset / window.
- **`pack_results.py`** — packs the result files behind the tables and figures of the paper into `cloudens_results.tar.gz`, to rebuild them without retraining (§9).
- **`plotting/plot_imputation_*.py`** — imputation-strategy figures (zero / mean / median) from a merged grid-search file, e.g. `python src/plotting/plot_imputation_heatmap_windows.py merged_results/hpc.csv.gz out.pdf`.
- **`plotting/plot_fpr.py`** — false-positive-rate comparison figure (earlier version of the paper).
- **`figure_style.py`** — figure sizes and font sizes of the paper, shared by the matplotlib figures and the results explorer.
- **`generate_latex_data.py`**, **`plotting_module.py`** — LaTeX tables and plotting helpers.
- **`test_model_implementation.py`** — "overfit-a-single-batch" sanity test of every model wrapper: run with `python src/test_model_implementation.py`.

## 5 Configuration (`conf/config.yaml`)

Everything is driven by one Hydra config (seed your own from `conf/config.yaml.example`, see §2.4). Key sections:

- **`modeling.random_seed`** — global random seed.
- **`evaluation`** — single-model settings: `use_model` (e.g. `GRU`, `AnomalyTransformer`, `A3TGCN`, `BigST`), `slide_win`, `fill_nan` strategy, `null_padding_feature` (sparsity indicator), batch size, epochs, `post_processing_strategies` (e.g. `likelihood`, `mahalanobis`), thresholds, `model_save_path`.
- **`data_preparation_pipeline`** — subset selection (`features_prep.filter.http_codes`/`aggregations`, or `feature_subsets` with `multiple_preprocessing: true`), `log_transform` (results then go to `<model_save_path>_log1p/`), paths to the input parquet / labels, train/test dates.
- **`multiple_evaluation`** — the sweep grid (`models`, `slide_wins`, `subsets`, `fill_nan_values`, `null_padding_feature`) of `run_training_multiple_models.py`.
- **`model_configs`** — per-model settings, e.g. `BigST.use_spatial` (operational-context graph as spatial regularizer, weight 0.3) and the hyperparameters of the paper (A3T-GCN: 32 hidden channels; GRU: 3 layers × 64 units; Anomaly Transformer: 3 layers, d = 64, 4 heads; BigST: 3 layers, 32 hidden / node dimensions, 64 random features, τ = 0.25).
- **`plotting`** — output directory and the model / subset combination to plot.

Paper settings: sliding window 30 (main setting) and {6, 12, 18, 24, 30} for the window analyses, one-step horizon, batch size 16, Adam (lr 0.001), MSE loss, zero imputation in the main setting; percentile threshold p = 99.7 of the likelihood scores; W ∈ {30, 40, …, 70}, W′ ∈ {2, …, 6}.

## 6 Execution

Every Hydra script accepts config overrides on the command line, e.g. `python src/run_training_single_model.py evaluation.use_model=BigST evaluation.slide_win=30`.

### 6.1 Preprocess the telemetry subsets
```bash
python src/run_preprocessing.py
```
Output: `data/massaged/extracted/<subset>/` (`adjacency_matrix.npy`, `filtered_raw_data.parquet`, `meta_data.json`).

### 6.2 Train and score one model on one subset
```bash
python src/run_training_single_model.py
```

### 6.3 Sweep models / subsets / sliding windows
```bash
python src/run_training_multiple_models.py
```
This is what the paper's full grid of results was generated from — expect a long run (on the HPC, see §8).

### 6.4 Merge the grid-search results
```bash
python streamlit_result_visualization/grid_results.py trained_models_log1p -o merged_results/hpc.csv.gz
```
One table of every grid-search row, tagged with its experiment, plus the deployment costs (`hpc_costs.csv`). The merged file can be copied from the HPC to a PC: the analyses below need no results folder.

### 6.5 Ensembles and analyses
```bash
python src/ensemble_subsets.py --hpc-csv merged_results/hpc.csv.gz --workers 8   # subset-level ensembles
python src/contribution_analysis.py merged_results/hpc.csv.gz
python src/compare_forecast_baselines.py trained_models_log1p
python src/time_graph_construction.py                                             # graph construction time
```

### 6.6 Results explorer and figures of the paper
```bash
streamlit run streamlit_result_visualization/results_explorer_app.py
```
The explorer reads a results folder or a merged file and renders the figures of the paper with *Export as PNG / PDF* buttons; the exported file names are those used in the manuscript:

| Figure of the paper | Produced by |
|---|---|
| `overview_revised.pdf`, `graph_with_weights.pdf`, `api_signals_to_mtsad.pdf` | diagrams drawn in draw.io: [source file](https://drive.google.com/file/d/1ClFqHe5A872l8bP3foXVqs2-thTvJ_F4/view?usp=sharing) (Google Drive) |
| `time_series_5xx_count_zero_6.5in_anomalies_7_12_15.pdf` | explorer, *Time series* page |
| `anomaly_periods_5xx_count_zero_w30_per_node_7_12_15.pdf` | explorer, *Time series* page (anomaly periods) |
| `results_by_window_VUS-PR.pdf`, `results_by_window_AUC-PR.pdf` | explorer, results by window size |
| `imputation_heatmap_windows_column.pdf` | explorer, imputation heatmap (one-column export); `src/plotting/plot_imputation_heatmap_windows.py` for the two-column version |
| `subset_detections_BigST_null_padding_feature_spatial.pdf` | explorer, subset ensembles |
| `subset_ensembles_detected_vs_reward_fn_normalized_test_per_node_any+majority.pdf` | explorer, subset ensembles |
| `deployment_graph_construction_time_and_inference_per_timestamp.pdf` | explorer, deployment costs |

### 6.7 Sanity-check the model implementations
```bash
python src/test_model_implementation.py
```

## 7 Output Layout (`trained_models[_log1p]/`)

```plaintext
trained_models_log1p/
├── window_<w>/                                    # one folder per sliding window (6, 12, 18, 24, 30)
│   └── no_group_<http_code>_<aggregation>/         # one folder per subset, e.g. no_group_5xx_count
│       └── fill_nan_with_<zero|mean|median>/
│           └── <model folder>/                     # e.g. GRU, A3TGCN_null_padding_feature, BigST_null_padding_feature_spatial
│               ├── <Model>_model.pt                # checkpoint
│               ├── scaled_actual_data.parquet, predicted_data.parquet, reconstruction_error.parquet
│               ├── <Model>_anomaly_scores_<global|per_node>.parquet (+ _settings.json)
│               ├── <Model>_grid_search_<global|per_node>.csv          # NAB / AUC-PR / VUS-PR / confusion matrix per setting
│               ├── <Model>_predictions_for_assembles_<global|per_node>.parquet   # test decisions, used by the ensembles
│               ├── <Model>_training_history.csv, <Model>_training_time.csv, inference_time.csv
│               └── mse_error.txt
├── multiple_training_runs.csv
└── forecast_baseline_comparison.csv
```
`merged_results/` holds the merged tables (`hpc.csv.gz`, `*_costs.csv`) and the outputs of §6.5 (`ensemble_subsets*/`, `contribution_analysis/`, `graph_construction/`).

## 8 Running on a Cluster (Slurm)

Slurm scripts in `slurm/` wrap the commands of §6 (update the partition / GPU flags, `--mail-user` and the virtual-environment path for your cluster). Submit them from the project root, e.g. `sbatch slurm/slurm_script_multiple_training.sh`:

| Script | Runs |
|---|---|
| `slurm_script_new.sh` | `src/run_training_single_model.py` |
| `slurm_script_multiple_training.sh` | `src/run_training_multiple_models.py` |
| `slurm_script_train_combined_subset.sh` | training on a combined subset (`5xx 4xx count`, ablation EQ2) |
| `slurm_script_rerun_grid_search.sh`, `slurm_script_likelihood_pr.sh` | `src/rerun_grid_search.py` (AUC-PR / VUS-PR of the likelihood with the latter) |
| `slurm_script_merge_results.sh`, `slurm_script_merge_combined_subsets.sh` | `streamlit_result_visualization/grid_results.py` |
| `slurm_script_ensemble_subsets.sh` | `src/ensemble_subsets.py` |
| `slurm_script_convert_scores.sh` | `src/convert_anomaly_scores.py` |
| `slurm_script_essembles.sh`, `slurm_script_plot.sh`, `slurm_script_latex_tables.sh` | earlier ensembling, FPR figure, LaTeX tables |

`slurm/collect_likelihood_scores.sh` (plain `bash`, no Slurm) gathers the likelihood scores of GRU, ClouDens-A3T\* and ClouDens-BigST-ctx\* into one archive for the *Time series* page of the explorer.

## 9 Reproducing the Paper

The settings of the paper are in `conf/paper.yaml`. Every step below runs from the project root; steps 1–5 on a GPU cluster (§8), steps 6–7 on any machine with the merged files.

**1. Configuration and data**
```bash
cp conf/paper.yaml conf/config.yaml      # settings of the paper
# download the dataset into data/ (§3)
python src/run_preprocessing.py          # extracts the eight subsets {5xx, 4xx} × {count, avg, min, max}
```

**2. Training and scoring sweep** (GRU, Anomaly Transformer, A3T-GCN, BigST-ctx × windows 6–30 × eight subsets × zero / mean / median imputation × sparsity indicator on / off; then plain BigST)
```bash
sbatch slurm/slurm_script_multiple_training.sh
sbatch slurm/slurm_script_multiple_training.sh 'multiple_evaluation.models=[BigST]' model_configs.BigST.use_spatial=false
```
Results go to `trained_models_log1p/`, the status of every combination to `trained_models_log1p/multiple_training_runs.csv`; a model already saved is loaded instead of trained again (`evaluation.retrain: false`), so an interrupted sweep can be submitted again.

**3. Combined `5xx 4xx count` subset** (feature-decomposition ablation, EQ2): one job per model, window and sparsity-indicator option, e.g.
```bash
for w in 6 12 18 24 30; do
  sbatch slurm/slurm_script_train_combined_subset.sh GRU $w zero false count
  sbatch slurm/slurm_script_train_combined_subset.sh AnomalyTransformer $w zero false count
  sbatch slurm/slurm_script_train_combined_subset.sh A3TGCN $w zero true count
  sbatch slurm/slurm_script_train_combined_subset.sh BigST $w zero true count model_configs.BigST.use_spatial=true
done
```

**4. Merge the results**
```bash
sbatch slurm/slurm_script_merge_results.sh trained_models_log1p merged_results/hpc.csv.gz --exclude-combined-subsets
sbatch slurm/slurm_script_merge_combined_subsets.sh trained_models_log1p merged_results/hpc_combined.csv.gz
```
`hpc.csv.gz` holds every grid-search row (one per model, subset, window, imputation and scoring setting); `hpc_combined.csv.gz` the runs on `4xx count`, `5xx count` and the combined `5xx 4xx count`. Next to each merged file, `<merged file>_costs.csv` (e.g. `hpc_combined_costs.csv`) holds the training / inference times and model sizes of its runs.

**5. Ensembles, graph construction times, scores for the time-series figure**
```bash
sbatch slurm/slurm_script_ensemble_subsets.sh --fixed-topk mean --fixed-percentile 99.7   # -> merged_results/ensemble_subsets_topk_mean_p99.7/
python src/time_graph_construction.py                                                     # -> merged_results/graph_construction/
bash slurm/collect_likelihood_scores.sh trained_models_log1p likelihood_scores           # -> likelihood_scores.tar.gz (extract on the analysis machine)
```

**6. Tables and figures** — copy `merged_results/`, `likelihood_scores/` and `data/` to the analysis machine and run the explorer (§6.6).

*Without retraining:* the result files of steps 4–5 (merged tables, ensembles, graph construction times, likelihood scores) are in `cloudens_results.tar.gz` (~515 MB, with `RESULTS_README.md` and `SHA256SUMS`), attached to the release [v1.0-tnsm](https://github.com/doanthihoaithu/cloudens/releases/tag/v1.0-tnsm) (packed by `python src/pack_results.py`); download it into the project root, check it with `sha256sum -c cloudens_results.tar.gz.sha256`, extract it there and skip steps 1–5 (the time-series page still needs the dataset, §3, preprocessed with `python src/run_preprocessing.py`). `--trim` leaves out the `global` score files, `--check` lists the files only.

```bash
streamlit run streamlit_result_visualization/results_explorer_app.py
```

| Result of the paper | Where (explorer page → tab, settings) |
|---|---|
| Table of the main results (`tab:graph_improve`) | *Merged file* `hpc.csv.gz` → *Results table* → "Comparison on one configuration": window 30, `5xx count` / `4xx count`, zero imputation, likelihood strategy, percentile thresholds (p = 99.7), score normalization `per_node`, top-k mean over all nodes, setting picked by `reward_fn_normalized` (test); *Download as LaTeX* |
| NAB scores with W, W′ selected without test labels (22.95 / 11.78 / 6.64) | same table, setting picked by `train_valid_reward_fn_normalized` |
| Fig. VUS-PR by window size (`results_by_window_VUS-PR.pdf`) | *Merged file* `hpc.csv.gz` → *Results table* → "By window size", measure VUS-PR |
| Fig. feature decomposition (`results_by_window_AUC-PR.pdf`) | *Merged file* `hpc_combined.csv.gz` → *Results table* → "By window size" |
| Fig. imputation heatmap (`imputation_heatmap_windows_column.pdf`) | *Merged file* `hpc.csv.gz` → *Imputation heatmap*, one-column export |
| Fig. subset detections, Fig. ensemble sizes vs NAB | *Merged file* `hpc.csv.gz` → *Subset ensembles* (folder `ensemble_subsets_topk_mean_p99.7`, selection *test*, score normalization `per_node`, LF · percentile, window 30, models ClouDens-A3T* and ClouDens-BigST-ctx*) |
| Fig. graph construction and inference time (EQ3) | *Merged file* `hpc_combined.csv.gz` → *Deployment cost* (costs from `hpc_combined_costs.csv`, graph times from `graph_construction/graph_construction_times.csv`) |
| Fig. test time series, Fig. anomaly periods (#7, #12, #15) | *Time series* page (`data/` and `likelihood_scores/`) |
| Ground-truth anomaly table (`tab:anomaly_summary`) | `data/labels/anomaly_windows.csv`, test period (§3) |
| Related-work table, Figs. 1–3 (diagrams) | written by hand / draw.io (§6.6) |

The export buttons save each figure under the file name used in the manuscript (§6.6).

**Score normalization (not stated in the paper).** Every result of the paper (tables, window / imputation / ensemble figures, anomaly periods) uses `score_normalization: per_node`: before the node errors are aggregated into one score per timestamp, the error of each node (and feature) is scaled with the median and IQR of that node's own errors on the training windows without anomalies (`src/utils.py`, `src/model_outputs.py`); the aggregated score is the mean over all nodes (`topk: null`), and the threshold the 99.7th percentile. The grid search also stores `global` (one median / IQR over all nodes), which the paper does not use — filter on `per_node` when comparing with the paper. For example, ClouDens-BigST-ctx* on `5xx count` (w = 30, zero imputation, {W, W′} = {30, 6}) gives the paper's 16.00 / 22.95 (Standard / Low-FN) only with `per_node`.

**7. Exactness.** The random seed is fixed (`modeling.random_seed: 42`, reset before building every model), but GPU training is not bit-wise deterministic: retrained models give slightly different errors, hence possibly different settings selected by the grid search. The conclusions of the paper should hold; individual values can differ in the last digits. The results of the paper come from data scaled after `log1p` of the counts (`data_preparation_pipeline.log_transform: true`, results in `trained_models_log1p/`) and a chronological 80/20 train/validation split of the training period (`train_valid_ratio: 0.8`).

## Notes for Replicability

- To reproduce the paper, follow §9 with `conf/paper.yaml`.
- `conf/config.yaml`, `data/`, `trained_models*/` and `merged_results/` are git-ignored — set them up per §2.4 / §3 rather than expecting them from a fresh clone.
- The NAB results of the paper use, for each model, the Likelihood-Function windows W, W′ with the best test Low-FN NAB score under an identical tuning budget (best achievable performance); the paper also reports a selection on the train + valid splits only, without test labels (`selection: train_valid` in `ensemble_subsets.py`). AUC-PR and VUS-PR are threshold-free.
- All results of the paper use the `per_node` score normalization (median / IQR of each node on the anomaly-free training windows), top-k = mean over all nodes and p = 99.7 (§9, step 6).
- Train all models / subsets you intend to ensemble before running the ensemble scripts.


## License

The code is released under the [MIT License](LICENSE). The IBM Cloud Telemetry Dataset is distributed separately on [Zenodo](https://doi.org/10.5281/zenodo.14062900) under its own terms.

## Citation

If you use ClouDens or this replication package in your research, please cite our paper in IEEE TNSM ([doi:10.1109/TNSM.2026.3761553](https://doi.org/10.1109/TNSM.2026.3761553)); GitHub's *Cite this repository* button gives the same entry from [`CITATION.cff`](CITATION.cff):

```bibtex
@article{Doan_2027,
   title={ClouDens: Operational Context-Aware Anomaly Detection for Large-Scale Cloud System Monitoring},
   volume={24},
   ISSN={2373-7379},
   url={http://dx.doi.org/10.1109/TNSM.2026.3761553},
   DOI={10.1109/tnsm.2026.3761553},
   journal={IEEE Transactions on Network and Service Management},
   publisher={Institute of Electrical and Electronics Engineers (IEEE)},
   author={Doan, Thu T. H. and Islam, Mohammad Saiful and Miranskyy, Andriy and Nguyen, Ngoc-Thanh and Heldal, Rogardt and Pelliccione, Patrizio},
   year={2027},
   pages={741--757}
}
```

The preprint is also available on arXiv:

```bibtex
@misc{doan2026cloudensoperationalcontextawareanomaly,
      title={ClouDens: Operational Context-Aware Anomaly Detection for Large-scale Cloud System Monitoring}, 
      author={Thu T. H. Doan and Mohammad Saiful Islam and Andriy Miranskyy and Ngoc-Thanh Nguyen and Rogardt Heldal and Patrizio Pelliccione},
      year={2026},
      eprint={2607.18127},
      archivePrefix={arXiv},
      primaryClass={cs.NI},
      url={https://arxiv.org/abs/2607.18127}, 
}
```