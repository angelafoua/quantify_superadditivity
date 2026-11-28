# Experiment Workflow

This document explains the end-to-end workflow for running superadditivity experiments in this repository — from environment setup through data collection, analysis, and figure generation.

## Overview

The codebase measures **superadditive interaction effects** between data heterogeneity and network topology in decentralized federated learning (D-SGD). The central quantity is the interaction term:

```
I = Drift(D) - Drift(B) - Drift(C) + Drift(A)
```

where A/B/C/D are the four cells of a 2×2 factorial (IID/Non-IID × Dense/Community), and Drift is measured via layer-wise CKA on a fixed probe set.

The pipeline has five stages:

```
Setup → Configure → Run experiments → Analyze → Visualize
```

---

## Stage 1: Environment Setup

Before running any experiment, validate that all dependencies are installed and the package is importable:

```bash
python scripts/validate_setup.py
```

**File:** [`scripts/validate_setup.py`](../scripts/validate_setup.py)

This script checks:
- Core Python packages (PyTorch, NumPy, SciPy, NetworkX, h5py, Hydra, statsmodels, matplotlib)
- GPU / CUDA availability
- All `superadditivity.*` subpackage imports
- Config file presence under `configs/`
- Seeding utilities

A passing run prints `ALL CHECKS PASSED`. Fix any `[FAIL]` lines before proceeding.

**Dependencies** are declared in:
- [`requirements.txt`](../requirements.txt) — pip-installable list
- [`pyproject.toml`](../pyproject.toml) — package metadata and optional extras

---

## Stage 2: Configuration

All experiments are configured through **Hydra** composition. The root config is [`configs/config.yaml`](../configs/config.yaml), which pulls in four override groups:

```yaml
# configs/config.yaml
defaults:
  - data: moderate_noniid
  - graph: sbm_medium
  - model: resnet18
  - training: default
  - _self_

experiment_name: superadditivity_experiment
output_dir: outputs/${experiment_name}

n_clients: 16
n_communities: 4

run_seed: 42
graph_seed: 100
```

> **Note:** `n_clients` defaults to **16** (with `n_communities: 4`, i.e. 4
> clients per community). `n_clients` must be a multiple of `n_communities`,
> validated at startup. Sweeps and older notes may reference other client
> counts, but 16 is the current default.

### Config groups

| Group | Directory | Purpose |
|-------|-----------|---------|
| `data` | [`configs/data/`](../configs/data/) | Dataset and partition method |
| `graph` | [`configs/graph/`](../configs/graph/) | Network topology and parameters |
| `model` | [`configs/model/`](../configs/model/) | Neural network architecture |
| `training` | [`configs/training/`](../configs/training/) | Optimizer, LR schedule, rounds |
| `experiment` | [`configs/experiment/`](../configs/experiment/) | Sweep definitions |

### Data configs

Seven datasets are supported: **CIFAR-100** (primary), **CIFAR-10**,
**Federated EMNIST**, **DomainNet-126** (clipart, 126 classes, loaded from a
local `DomainNet-126` folder at `data/DomainNet-126`; never downloaded),
**iNaturalist** (200-class subset), **PathMNIST**, and **Google Speech Commands**. The full registry lives
in [`superadditivity/datasets/dataset_loader.py`](../superadditivity/datasets/dataset_loader.py).

**CIFAR-100 (primary):**

| File | Partition method | Description |
|------|-----------------|-------------|
| [`configs/data/iid.yaml`](../configs/data/iid.yaml) | `iid` | Uniform random assignment |
| [`configs/data/mild_noniid.yaml`](../configs/data/mild_noniid.yaml) | `dirichlet` | Dirichlet α=10 label skew |
| [`configs/data/moderate_noniid.yaml`](../configs/data/moderate_noniid.yaml) | `dirichlet` | Dirichlet α=0.5 label skew |
| [`configs/data/severe_noniid.yaml`](../configs/data/severe_noniid.yaml) | `dirichlet` | Dirichlet α=0.1 label skew |
| [`configs/data/quantity_skew.yaml`](../configs/data/quantity_skew.yaml) | `quantity_skew` | IID labels, skewed sample counts (negative control) |

**Other datasets (robustness checks):**

| File | Partition method | Description |
|------|-----------------|-------------|
| [`configs/data/cifar10_iid.yaml`](../configs/data/cifar10_iid.yaml) | `iid` | CIFAR-10, IID |
| [`configs/data/cifar10_mild_noniid.yaml`](../configs/data/cifar10_mild_noniid.yaml) | `dirichlet` | CIFAR-10, mild Non-IID |
| [`configs/data/cifar10_noniid.yaml`](../configs/data/cifar10_noniid.yaml) | `dirichlet` | CIFAR-10, moderate Non-IID |
| [`configs/data/cifar10_severe_noniid.yaml`](../configs/data/cifar10_severe_noniid.yaml) | `dirichlet` | CIFAR-10, severe Non-IID |
| [`configs/data/emnist_iid.yaml`](../configs/data/emnist_iid.yaml) | `iid` | Federated EMNIST, IID |
| [`configs/data/emnist_mild_noniid.yaml`](../configs/data/emnist_mild_noniid.yaml) | `dirichlet` | Federated EMNIST, mild Non-IID |
| [`configs/data/emnist_noniid.yaml`](../configs/data/emnist_noniid.yaml) | `dirichlet` | Federated EMNIST, moderate Non-IID |
| [`configs/data/emnist_severe_noniid.yaml`](../configs/data/emnist_severe_noniid.yaml) | `dirichlet` | Federated EMNIST, severe Non-IID |
| [`configs/data/domainnet126_iid.yaml`](../configs/data/domainnet126_iid.yaml) | `iid` | DomainNet-126 (clipart), IID |
| [`configs/data/domainnet126_mild_noniid.yaml`](../configs/data/domainnet126_mild_noniid.yaml) | `dirichlet` | DomainNet-126, mild Non-IID |
| [`configs/data/domainnet126_noniid.yaml`](../configs/data/domainnet126_noniid.yaml) | `dirichlet` | DomainNet-126, moderate Non-IID |
| [`configs/data/domainnet126_severe_noniid.yaml`](../configs/data/domainnet126_severe_noniid.yaml) | `dirichlet` | DomainNet-126, severe Non-IID |
| [`configs/data/inaturalist_iid.yaml`](../configs/data/inaturalist_iid.yaml) | `iid` | iNaturalist (200-class subset), IID |
| [`configs/data/inaturalist_noniid.yaml`](../configs/data/inaturalist_noniid.yaml) | `dirichlet` | iNaturalist, Non-IID |
| [`configs/data/pathmnist_iid.yaml`](../configs/data/pathmnist_iid.yaml) | `iid` | PathMNIST, IID |
| [`configs/data/pathmnist_mild_noniid.yaml`](../configs/data/pathmnist_mild_noniid.yaml) | `dirichlet` | PathMNIST, mild Non-IID |
| [`configs/data/pathmnist_noniid.yaml`](../configs/data/pathmnist_noniid.yaml) | `dirichlet` | PathMNIST, moderate Non-IID |
| [`configs/data/pathmnist_severe_noniid.yaml`](../configs/data/pathmnist_severe_noniid.yaml) | `dirichlet` | PathMNIST, severe Non-IID |
| [`configs/data/speech_commands_iid.yaml`](../configs/data/speech_commands_iid.yaml) | `iid` | Google Speech Commands, IID |
| [`configs/data/speech_commands_noniid.yaml`](../configs/data/speech_commands_noniid.yaml) | `dirichlet` | Google Speech Commands, Non-IID |

### Graph configs

| File | Topology | Description |
|------|----------|-------------|
| [`configs/graph/erdos_renyi.yaml`](../configs/graph/erdos_renyi.yaml) | `erdos_renyi` | Dense baseline |
| [`configs/graph/sbm_weak.yaml`](../configs/graph/sbm_weak.yaml) | `sbm` | Weak community structure |
| [`configs/graph/sbm_medium.yaml`](../configs/graph/sbm_medium.yaml) | `sbm` | Medium community structure (primary) |
| [`configs/graph/sbm_strong.yaml`](../configs/graph/sbm_strong.yaml) | `sbm` | Strong community structure |
| [`configs/graph/watts_strogatz.yaml`](../configs/graph/watts_strogatz.yaml) | `watts_strogatz` | Small-world topology |
| [`configs/graph/ring_of_cliques.yaml`](../configs/graph/ring_of_cliques.yaml) | `ring_of_cliques` | Deterministic community structure |
| [`configs/graph/exponential.yaml`](../configs/graph/exponential.yaml) | `exponential` | Degree-heterogeneous topology |

### Model configs

| File | Architecture |
|------|-------------|
| [`configs/model/resnet18.yaml`](../configs/model/resnet18.yaml) | ResNet-18 (CIFAR variant, primary) |
| [`configs/model/convnet.yaml`](../configs/model/convnet.yaml) | SimpleConvNet (4-layer, robustness check) |
| [`configs/model/wide_resnet.yaml`](../configs/model/wide_resnet.yaml) | WideResNet-28-2 (robustness check) |
| [`configs/model/vit_tiny.yaml`](../configs/model/vit_tiny.yaml) | ViT-Tiny (Vision Transformer, robustness check) |

The model registry in [`scripts/run_experiment.py`](../scripts/run_experiment.py)
(`MODEL_REGISTRY`) also exposes a `resnet34_cifar` architecture (deeper ResNet,
same interface), which can be selected via `model.architecture=resnet34_cifar`.

### Training config

[`configs/training/default.yaml`](../configs/training/default.yaml) — D-SGD with 500 rounds, SGD optimizer (lr=0.1, momentum=0.9), cosine LR decay, and evaluation every 10 rounds.

---

## Stage 3: Running Experiments

### Single experiment

**File:** [`scripts/run_experiment.py`](../scripts/run_experiment.py)

```bash
# Using default config with overrides
python scripts/run_experiment.py data=moderate_noniid graph=sbm_medium

# Override any config key directly
python scripts/run_experiment.py data=iid graph=erdos_renyi run_seed=123
```

The `run()` function executes these steps in order:

1. **Seed everything** — calls `set_all_seeds(run_seed)` from [`superadditivity/utils/seed.py`](../superadditivity/utils/seed.py). The probe set is always seeded with the fixed constant `PROBE_SEED=999`, independent of `run_seed`.

2. **Load dataset** — [`superadditivity/datasets/dataset_loader.py`](../superadditivity/datasets/dataset_loader.py) downloads/caches one of the seven supported datasets (CIFAR-100, CIFAR-10, EMNIST, DomainNet-126, iNaturalist, PathMNIST, Speech Commands) and exposes `get_semantic_clusters()` and `get_probe_set()`.

3. **Build graph** — [`superadditivity/graphs/graph_manager.py`](../superadditivity/graphs/graph_manager.py) constructs the adjacency graph via the appropriate generator:
   - [`superadditivity/graphs/sbm_generator.py`](../superadditivity/graphs/sbm_generator.py) — Stochastic Block Model
   - [`superadditivity/graphs/erdos_renyi_generator.py`](../superadditivity/graphs/erdos_renyi_generator.py) — Erdős-Rényi
   - [`superadditivity/graphs/watts_strogatz_generator.py`](../superadditivity/graphs/watts_strogatz_generator.py) — Watts-Strogatz
   - [`superadditivity/graphs/special_topologies.py`](../superadditivity/graphs/special_topologies.py) — ring-of-cliques, exponential
   - [`superadditivity/graphs/mixing_matrix.py`](../superadditivity/graphs/mixing_matrix.py) — produces the doubly-stochastic symmetric mixing matrix W
   - [`superadditivity/graphs/graph_metrics.py`](../superadditivity/graphs/graph_metrics.py) — spectral gap, conductance, etc.

4. **Partition data** — assigns training samples to the `n_clients` clients (16 by default):
   - [`superadditivity/datasets/semantic_partitioner.py`](../superadditivity/datasets/semantic_partitioner.py) — Dirichlet label skew (IID or non-IID modes). With `between_community: dirichlet` (default), each class's samples are split across communities by a sorted `Dir(α)` draw whose largest shares go to the class's home community (its semantic cluster). Each community's samples are then split IID across its clients (equal sizes, same label mix), so α controls only how different the communities are. Each sample goes to exactly one client. Setting `alpha_within` adds a separate within-community skew, `Dir(alpha_within)` per class. Summaries record `community_label_tv` and `within_community_label_tv`, the mean total-variation distances between label distributions of communities and of clients within a community. `between_community: disjoint` reproduces the legacy split.
   - [`superadditivity/datasets/quantity_skew_partitioner.py`](../superadditivity/datasets/quantity_skew_partitioner.py) — IID labels with skewed sample counts
   - [`superadditivity/datasets/client_dataset.py`](../superadditivity/datasets/client_dataset.py) — wraps indices into per-client `Dataset` objects

5. **Initialise model** — all clients start from the same weights. The model is built by `build_model()` in [`scripts/run_experiment.py`](../scripts/run_experiment.py) and weight-initialised via [`superadditivity/models/model_utils.py`](../superadditivity/models/model_utils.py):
   - [`superadditivity/models/resnet.py`](../superadditivity/models/resnet.py) — CIFAR-adapted ResNet-18/34 with 3×3 stride-1 stem
   - [`superadditivity/models/convnet.py`](../superadditivity/models/convnet.py) — lightweight 4-layer ConvNet
   - [`superadditivity/models/wide_resnet.py`](../superadditivity/models/wide_resnet.py) — WideResNet-28-2
   - [`superadditivity/models/vit.py`](../superadditivity/models/vit.py) — ViT-Tiny

6. **Create clients** — `n_clients` [`superadditivity/training/decentralized_client.py`](../superadditivity/training/decentralized_client.py) instances (16 by default), each holding a model copy, local dataset, and SGD optimizer.

7. **Run D-SGD** — the coordinator drives the training loop. The algorithm is selected by `cfg.training.algorithm`:
   - `dsgd` (default): [`superadditivity/training/dsgd_coordinator.py`](../superadditivity/training/dsgd_coordinator.py) — local SGD followed by gossip mixing via [`superadditivity/communication/gossip_mixer.py`](../superadditivity/communication/gossip_mixer.py)
   - `fedavg`: [`superadditivity/training/fedavg_coordinator.py`](../superadditivity/training/fedavg_coordinator.py)
   - `local_only`: [`superadditivity/training/local_only_coordinator.py`](../superadditivity/training/local_only_coordinator.py)

   Within each D-SGD round:
   - Every client runs `local_steps` SGD steps on its local data ([`superadditivity/training/local_trainer.py`](../superadditivity/training/local_trainer.py))
   - Gossip mixer computes `new_params[i] = Σ_j W[i,j] · params[j]` exactly
   - LR is updated via [`superadditivity/training/lr_schedule.py`](../superadditivity/training/lr_schedule.py) (cosine decay with warmup)

8. **Evaluate drift** — every `eval_every` rounds, [`superadditivity/evaluation/experiment_evaluator.py`](../superadditivity/evaluation/experiment_evaluator.py) runs:
   - [`superadditivity/evaluation/representation_extractor.py`](../superadditivity/evaluation/representation_extractor.py) — extract layer activations on the probe set (float64)
   - [`superadditivity/evaluation/cka_analyzer.py`](../superadditivity/evaluation/cka_analyzer.py) — layer-wise CKA (primary drift metric)
   - [`superadditivity/evaluation/rsa_analyzer.py`](../superadditivity/evaluation/rsa_analyzer.py) — Representational Similarity Analysis
   - [`superadditivity/evaluation/paired_mmd_analyzer.py`](../superadditivity/evaluation/paired_mmd_analyzer.py) — client-level paired MMD (between-minus-within community drift, bandwidth sensitivity; settings under `evaluation.paired_mmd` in `configs/config.yaml`)
   - [`superadditivity/evaluation/mmd_analyzer.py`](../superadditivity/evaluation/mmd_analyzer.py) — legacy community-level MMD, off by default (`evaluation.legacy_community_mmd`), kept for comparison only
   - [`superadditivity/evaluation/fisher_analyzer.py`](../superadditivity/evaluation/fisher_analyzer.py) — Fisher divergence
   - [`superadditivity/evaluation/centroid_analyzer.py`](../superadditivity/evaluation/centroid_analyzer.py) — centroid distance
   - [`superadditivity/evaluation/drift_tracker.py`](../superadditivity/evaluation/drift_tracker.py) — accumulates metrics and writes to HDF5

9. **Log and checkpoint** — [`superadditivity/logging/csv_logger.py`](../superadditivity/logging/csv_logger.py), [`superadditivity/logging/checkpoint_manager.py`](../superadditivity/logging/checkpoint_manager.py), [`superadditivity/logging/metadata_store.py`](../superadditivity/logging/metadata_store.py), and optionally [`superadditivity/logging/wandb_logger.py`](../superadditivity/logging/wandb_logger.py).

**Outputs** (written to `outputs/<experiment_name>/seed_<run_seed>_graph_<graph_seed>/`):

| File | Contents |
|------|----------|
| `summary.json` | Final metrics and graph statistics |
| `metadata.json` | Full resolved config |
| `metrics.csv` | Per-round training metrics |
| `drift_metrics.h5` | Layer-wise drift values across all rounds |
| `checkpoints/` | Model checkpoints every 50 rounds |
| `run.log` | Full log output |

---

### Sweep experiments

**File:** [`scripts/run_sweep.py`](../scripts/run_sweep.py)

Runs all cells of a named experiment, iterating over seeds:

```bash
# Core 2×2 factorial (60 runs: 4 cells × 5 run_seeds × 3 graph_seeds)
python scripts/run_sweep.py --experiment core_factorial

# Extended 4×4 grid
python scripts/run_sweep.py --experiment extended_grid

# Parametric p_out sweep (for I(α,β) surface)
python scripts/run_sweep.py --experiment pout_sweep

# Per-dataset p_out sweeps (same runner, different dataset)
python scripts/run_sweep.py --experiment pout_sweep_cifar10
python scripts/run_sweep.py --experiment pout_sweep_emnist

# Robustness checks (different datasets, models, topologies)
python scripts/run_sweep.py --experiment robustness_check
# Each check is its own 2x2 under outputs/robustness_<check>/; analyse one at a time:
python scripts/run_analysis.py --results_dir outputs/robustness_quantity_skew_control
```

**Experiment configs** (under [`configs/experiment/`](../configs/experiment/)):

| File | Description |
|------|-------------|
| [`core_factorial.yaml`](../configs/experiment/core_factorial.yaml) | 4 cells (A/B/C/D), 5 run_seeds × 3 graph_seeds each |
| [`extended_grid.yaml`](../configs/experiment/extended_grid.yaml) | 4 data levels × 4 network levels |
| [`pout_sweep.yaml`](../configs/experiment/pout_sweep.yaml) | Varying p_out for I(α,β) surface fit (CIFAR-100) |
| [`pout_sweep_cifar10.yaml`](../configs/experiment/pout_sweep_cifar10.yaml) | p_out sweep on CIFAR-10 |
| [`pout_sweep_emnist.yaml`](../configs/experiment/pout_sweep_emnist.yaml) | p_out sweep on Federated EMNIST |
| [`pout_sweep_pathmnist.yaml`](../configs/experiment/pout_sweep_pathmnist.yaml) | p_out sweep on PathMNIST |
| [`pout_sweep_domainnet126.yaml`](../configs/experiment/pout_sweep_domainnet126.yaml) | p_out sweep on DomainNet-126 (clipart) |
| [`robustness_check.yaml`](../configs/experiment/robustness_check.yaml) | Alternative datasets (CIFAR-10, EMNIST), models (ConvNet), heterogeneity (quantity skew), and topologies (Watts-Strogatz) |

Any experiment whose name starts with `pout_sweep` (e.g. `pout_sweep_cifar10`)
is dispatched through the parametric p_out sweep runner, so the per-dataset
variants run with the same driver as `pout_sweep`.

#### Core factorial design

The primary experiment tests superadditivity in a 2×2 design:

|  | Dense (ER) | Community (SBM) |
|--|-----------|----------------|
| **IID** | Cell A — baseline | Cell C — network effect only |
| **Non-IID** | Cell B — data effect only | Cell D — both effects |

`I = Drift(D) - Drift(B) - Drift(C) + Drift(A) > 0` is the superadditivity hypothesis.

---

## Stage 4: Statistical Analysis

**File:** [`scripts/run_analysis.py`](../scripts/run_analysis.py)

```bash
# Factorial analysis (2×2 ANOVA + seed-paired interaction test)
python scripts/run_analysis.py --results_dir outputs/core_factorial

# Interaction surface fit (for p_out sweep data)
python scripts/run_analysis.py --results_dir outputs/pout_sweep --analysis surface

# Both
python scripts/run_analysis.py --results_dir outputs/pout_sweep --analysis both

# Same analyses on paired MMD instead of CKA (output: <results_dir>/analysis_mmd/)
python scripts/run_analysis.py --results_dir outputs/core_factorial --metric mmd

# Any summary column, e.g. an MMD bandwidth-sensitivity variant
python scripts/run_analysis.py --results_dir outputs/core_factorial \
    --metric final_mmd_paired_layer4_drift_bw0p5 --orientation distance
```

**Statistics.**
- *Primary I > 0 test:* runs that share `run_seed` share initial weights and the data partition in all four cells, so they're paired. Each seed's I is computed (averaging over graph seeds), then a one-sided t-test is run across seeds. An independent-cells bootstrap is reported as secondary.
- *Interaction F:* tested with Freedman–Lane permutation (residuals of the main-effects model), which stays valid when main effects are present.
- *Resampling p-values:* computed as (count + 1) / (B + 1) and reported as "< 1/B" at the floor.
- *p_out surface:* IID runs are the reference level (α = ∞). Points on the reference row or column (I = 0 by construction) are excluded from the fit.

**Scale robustness.** `--transform log|logit` applies a monotone transform to drift before the analysis (e.g. `--metric cka --transform logit`). An interaction can appear or vanish under such rescaling, so report the conclusion on more than one scale. Outputs go to `analysis_<metric>_<transform>/`.

**Metrics (`--metric`).** All are primary-layer, client-level unless noted:

| Name | Drift | Notes |
|---|---|---|
| `cka` (default) | 1 − mean CKA over client pairs in different communities | Primary; proposal's "CKA divergence between clients" |
| `cka_bw` | (1 − CKA_between) − (1 − CKA_within) | Is drift aligned with the communities? |
| `cka_community` | 1 − CKA between community-averaged embeddings | Legacy, for comparison with older runs |
| `mmd` | Paired MMD² averaged over client pairs in different communities | Distribution-level, coordinate-sensitive |
| `mmd_bw` | MMD² between − within communities | |
| `<name>_window` | Same, averaged over the evaluations in the last `evaluation.summary_window_rounds` rounds | Less noisy than the final evaluation |

Any other summary column can be analysed with `--metric <column> --orientation similarity|distance`.

**Design checks.** A results folder must be a clean 2×2. Runs labelled with different `dirichlet_alpha` values (non-IID) or `p_out` values (community-structured) stop the analysis with an error instead of being pooled. Summaries record `p_in` / `p_out` for this.

**Drift orientation.** Every analysis runs on *drift* (higher = more drift),
so that I = Drift(D) − Drift(B) − Drift(C) + Drift(A) > 0 means superadditive
drift. CKA is a similarity and is analysed as `1 − CKA` (CKA divergence); MMD
is a distance and is used as is. Metrics are defined in
[`drift_metrics.py`](../superadditivity/analysis/drift_metrics.py).

**Factorial cells.** Runs are assigned to A/B/C/D from `data_regime`
(`iid` vs any non-IID label) and `network_regime` (`erdos_renyi` = dense,
`sbm`/`ring_of_cliques` = community). A results directory that is not exactly
2×2 raises an error, and the interaction test is never skipped silently.

**Analysis modules** (under [`superadditivity/analysis/`](../superadditivity/analysis/)):

| File | Purpose |
|------|---------|
| [`aggregator.py`](../superadditivity/analysis/aggregator.py) | Load and aggregate `summary.json` files into a DataFrame |
| [`drift_metrics.py`](../superadditivity/analysis/drift_metrics.py) | Metrics selectable with `--metric`, drift orientation, factorial cell assignment |
| [`anova.py`](../superadditivity/analysis/anova.py) | Two-way ANOVA and Freedman–Lane permutation test of the interaction F (10,000 permutations) |
| [`interaction_analyzer.py`](../superadditivity/analysis/interaction_analyzer.py) | Seed-paired I > 0 test (primary), independent-cells bootstrap (secondary), p_out sweep I per point with CI, surface fitting |
| [`effect_sizes.py`](../superadditivity/analysis/effect_sizes.py) | Bootstrap confidence intervals |
| [`multiple_comparisons.py`](../superadditivity/analysis/multiple_comparisons.py) | Pairwise t-tests with correction |
| [`mixed_effects.py`](../superadditivity/analysis/mixed_effects.py) | Linear mixed-effects model, crossed random intercepts for `run_seed` and `graph_seed` |
| [`statistical_report.py`](../superadditivity/analysis/statistical_report.py) | Generates a Markdown report |

**Outputs** (written to `outputs/<experiment_name>/analysis/` for CKA, `analysis_<metric>/` otherwise):

| File | Contents |
|------|----------|
| `statistical_report.md` | Full analysis report |
| `interaction_test.json` | I with t CI and one-sided p from the seed-paired test, per-seed I values, bootstrap CI over seeds, the independent-cells bootstrap as secondary, metric/orientation/transform used, per-cell run counts and means |
| `interaction_surface.json` | α/β grid values and surface fit parameters |
| `surface_report.md` | Surface fit summary |

---

## Stage 5: Visualization

**File:** [`scripts/run_visualization.py`](../scripts/run_visualization.py)

```bash
python scripts/run_visualization.py --results_dir outputs/core_factorial

# Same figures for paired MMD (output: <results_dir>/figures_mmd/)
python scripts/run_visualization.py --results_dir outputs/core_factorial --metric mmd
```

Figures show drift (higher = more drift): CKA as `1 − CKA`, MMD as is, matching
the analysis. `--metric` and `--orientation` work as in `run_analysis.py`, and
`--layer` picks the trajectory layer (default `layer4`). Run `run_analysis.py`
with the same `--metric` first so that the interaction bar chart can show the
bootstrap CI and p-value. Without it the chart shows only I.

**Visualization modules** (under [`superadditivity/visualization/`](../superadditivity/visualization/)):

| File | Figure |
|------|--------|
| [`interaction_plots.py`](../superadditivity/visualization/interaction_plots.py) | Factorial grid of mean drift; 2×2 bar chart with additive prediction and I |
| [`drift_trajectories.py`](../superadditivity/visualization/drift_trajectories.py) | Drift over training rounds, per factorial cell |
| [`interaction_surface.py`](../superadditivity/visualization/interaction_surface.py) | 3-D surface of I(α,β) |
| [`cka_heatmaps.py`](../superadditivity/visualization/cka_heatmaps.py) | Layer-wise CKA heatmaps |
| [`topology_plots.py`](../superadditivity/visualization/topology_plots.py) | Graph topology diagrams |
| [`embedding_projections.py`](../superadditivity/visualization/embedding_projections.py) | UMAP/t-SNE of learned representations |
| [`pout_sweep_plots.py`](../superadditivity/visualization/pout_sweep_plots.py) | I vs p_out line plots |
| [`figure_style.py`](../superadditivity/visualization/figure_style.py) | Publication-quality matplotlib style |

**Outputs** (written to `outputs/<experiment_name>/figures/` for CKA, `figures_<metric>/` otherwise):

| File | Contents |
|------|----------|
| `factorial_grid.pdf` | Mean drift for every data × network combination |
| `interaction_bar.pdf` | 2×2 cells (mean ± 95% CI), additive prediction B + C − A over cell D, I with bootstrap CI and p (2×2 results only) |
| `drift_trajectories.pdf` | Mean drift per cell over training rounds (± 95% CI across runs) |
| `interaction_surface.pdf` | I(α,β) surface (if surface data for the same metric exists) |

---

## Tests

```bash
pytest tests/ -q
```

Tests run on CPU without downloading datasets (synthetic fixtures in [`tests/conftest.py`](../tests/conftest.py)):

| File | What it tests |
|------|--------------|
| [`tests/test_mixing_matrix.py`](../tests/test_mixing_matrix.py) | W is doubly stochastic and symmetric |
| [`tests/test_gossip_mixer.py`](../tests/test_gossip_mixer.py) | Gossip step computes Σ_j W[i,j]·params[j] exactly |
| [`tests/test_cka.py`](../tests/test_cka.py) | CKA values and symmetry properties |
| [`tests/test_mmd.py`](../tests/test_mmd.py) | Legacy MMD estimator |
| [`tests/test_paired_mmd.py`](../tests/test_paired_mmd.py) | Paired MMD: matches a naive loop, unbiased under pairing, scale invariance, detects rotations CKA ignores, calibrated permutation test, evaluator wiring |
| [`tests/test_partitioner.py`](../tests/test_partitioner.py) | IID and Dirichlet partitioning correctness |
| [`tests/test_sbm_generator.py`](../tests/test_sbm_generator.py) | SBM graph properties |
| [`tests/test_interaction_analyzer.py`](../tests/test_interaction_analyzer.py) | Interaction term I and bootstrap test |
| [`tests/test_dsgd_coordinator.py`](../tests/test_dsgd_coordinator.py) | D-SGD coordinator round logic |
| [`tests/test_representation_extractor.py`](../tests/test_representation_extractor.py) | Layer extraction and float64 precision |
| [`tests/test_integration.py`](../tests/test_integration.py) | End-to-end mini-experiment smoke test |

---

## Complete Workflow Example

```bash
# 1. Validate environment
python scripts/validate_setup.py

# 2. Run the core 2×2 factorial sweep (60 runs)
python scripts/run_sweep.py --experiment core_factorial

# 3. Analyze results
python scripts/run_analysis.py --results_dir outputs/core_factorial

# 4. Generate figures
python scripts/run_visualization.py --results_dir outputs/core_factorial

# 5. (Optional) Run p_out sweep for interaction surface
python scripts/run_sweep.py --experiment pout_sweep
python scripts/run_analysis.py --results_dir outputs/pout_sweep --analysis surface
python scripts/run_visualization.py --results_dir outputs/pout_sweep
```

---

## Key Invariants

The following must never be broken:

1. **Mixing matrix W** is doubly stochastic and symmetric. Tested in [`tests/test_mixing_matrix.py`](../tests/test_mixing_matrix.py).
2. **Gossip mixing** computes `new[i] = Σ_j W[i,j] · params[j]` exactly. Tested in [`tests/test_gossip_mixer.py`](../tests/test_gossip_mixer.py).
3. **Probe set** uses the fixed seed `PROBE_SEED=999` in [`superadditivity/utils/seed.py`](../superadditivity/utils/seed.py) and never depends on `run_seed`.
4. **All clients** start from identical model weights (seeded by `run_seed`); `n_clients` must be a multiple of `n_communities`.
5. **All drift metrics** are computed in float64 for numerical stability.
