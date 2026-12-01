<div align="center">

# Latent Trajectory Dynamics in FHIR-based Patient Graph Embeddings

**What does a step in a patient's latent trajectory actually mean?**
Not *where* a patient sits in latent space, but *how the state moves*.

[![Project page](https://img.shields.io/badge/project%20page-open-fde725?style=for-the-badge&labelColor=0d0a1c)](https://mibah.github.io/latent_trajectory_dynamics_in_fhir/)
[![Paper](https://img.shields.io/badge/JMIR-preprint-2bb3a6?style=for-the-badge&labelColor=0d0a1c)](https://preprints.jmir.org/preprint/108742)
[![DOI](https://img.shields.io/badge/DOI-10.2196%2F108742-7c4dd6?style=for-the-badge&labelColor=0d0a1c)](https://doi.org/10.2196/108742)
[![License: MIT](https://img.shields.io/badge/code-MIT-5ec962?style=for-the-badge&labelColor=0d0a1c)](LICENSE)

<img src="docs/fig1.webp" alt="Latent clinical state landscape with drift field and an example patient trajectory" width="720">

<sub>Latent state landscape (free energy) with drift field and one patient trajectory. Region labels are descriptive only; the paper shows they are not validated clinical regimes.</sub>

</div>

---

## TL;DR

Recurrent graph embeddings of electronic health records produce beautiful latent maps with clusters, basins and flow. It is tempting to read them as clinical regimes. This study tests that reading against **identically conditioned controls** and finds:

| | Finding | Evidence |
|---|---|---|
| 🗺️ | **Static "regimes" are a prior, not a discovery.** Intrinsic dimensionality, silhouette and dwell-like occupancy are matched or exceeded by untrained encoders. | ID 8.0 vs 11.0; silhouette 0.367 vs 0.449 |
| 📏 | **Content calibrates step size.** How far the state moves tracks how much the *code set* changed between encounters. | Spearman ρ = 0.278 (untrained: 0.023); β = 0.229 |
| 🧾 | **Large steps are not documentation volume.** They carry *fewer* codes but a *different* set of codes. | Jaccard 0.632 vs 0.561 |
| ⏳ | **Recurrent history sets persistence.** Displacement after large updates lingers longer than in untrained or shuffled controls, also in held-out patients. | Cohen d = 1.01 vs 0.35 / 0.49 |
| 🌪️ | **Divergence is learned.** Lyapunov-style divergence exceeds both references. | λ = 0.100 vs 0.071 / 0.000 |

> **Takeaway:** interpret latent patient trajectories through *updates*, not static clusters, and always against matched null models. Latent states encode learned, content-calibrated and temporally persistent dynamics of **coded documentation**, not validated clinical events.

<div align="center">
<img src="docs/fig3.webp" alt="Code change measures across latent-step deciles" width="640">
<br><sub>Code-change measures rise across latent-step deciles.</sub>
</div>

## Approach

```mermaid
flowchart LR
    A["FHIR patient graph<br/>Encounter ↔ Condition (ICD-10-GM)<br/>Encounter ↔ Procedure (OPS)"] --> B["Graph attention<br/>2 GAT layers, 4 heads<br/>attention pooling per encounter"]
    B --> C["GRU across encounters<br/>history-conditioned state"]
    C --> D["Trajectory z₁ … z_T<br/>256-dim, deterministic"]
    D --> E["Per-transition measures<br/>step size · Jaccard · persistence<br/>direction · Lyapunov"]
    E --> F["Controls<br/>untrained ×5 · shuffles ×200<br/>held-out · bootstrap · ablations"]
```

- **Cohort:** 2,990 melanoma patients, 51,538 encounter states, 48,548 transitions (University Hospital Essen, retrospective, anonymized).
- **Model:** graph variational autoencoder with a recurrent encounter module (80/20 patient split).
- **Controls:** 5 untrained encoders, global and within-patient temporal shuffles under identical update-size conditioning, patient-level bootstrap, held-out patients, and separately trained matched component ablations (recurrence removed; unordered bag-of-codes model).

Full results, figures and the control table are on the **[project page](https://mibah.github.io/latent_trajectory_dynamics_in_fhir/)**.

## Where to find things

```
.
├── src/
│   ├── paris_pyg_loss_skip.py        # training entry point
│   ├── nn_models/
│   │   └── GVAE_paris_experi_loss_skip.py   # graph VAE: GAT encoder, attention pooling,
│   │                                        # recurrent encounter module, decoders, losses
│   ├── configurations/               # config loading, hetero-graph config
│   ├── utils/
│   │   ├── pyg_loader.py             # FHIR-style JSON graphs → PyG HeteroData dataset
│   │   ├── graph_utils.py            # supervised-training helpers
│   │   ├── svd_code_embeddings.py    # SVD (PPMI) code embeddings
│   │   └── generation_utils.py       # graph cleaning / generation from latent states
│   └── analysis/                     # everything behind the paper's numbers (see below)
├── example_patient_graph.json        # synthetic example of the input format
├── docs/                             # GitHub Pages source (project page)
├── CITATION.cff
└── requirements.txt
```

### Analysis scripts, by question

| Question | Scripts in `src/analysis/` |
|---|---|
| Does the latent landscape (phase space, drift field, basins) show regimes? | `dynamics_of_semantic_patient_networks_extended_ci.py`, `dynamics_metastability_controls_09jul.py` |
| Is static structure robust or prior-driven? (cluster count, PCA dim, KDE smoothing) | `meta_review_control_oa.py`, `meta_review_controll_fix.py` |
| Does step size track code-set change? Context-conditioned transitions | `dynamics_context_conditioned_transition_analysis_09jul.py`, `reviewer_response_validation_analysis.py` |
| Persistence, post-update direction, Lyapunov-style divergence | `dynamics_reviewer_response_analyses_2.py`, `reviewer_response_analyses.py` |
| Which component matters? Recurrent and non-graph (bag-of-codes) ablations | `recurrent_and_nongraph_ablation_controls.py` |
| Second review round analyses | `review_2/jmir_review2_analyses.py`, `run_review_2.py` |
| Cohort description (Table 1) | `calculate_jmir_cohort_table1.py` |
| What do code-embedding axes mean? (SVD + LLM interpretation via Ollama) | `analyze_code_svd_ollama.py` |

### Input format

`example_patient_graph.json` shows one patient graph: encounter nodes plus condition (ICD-10-GM) and procedure (OPS) nodes, each with a code and a timestamp, connected by typed edges. All values are synthetic.

## Getting started

```bash
git clone https://github.com/mibah/latent_trajectory_dynamics_in_fhir.git
cd latent_trajectory_dynamics_in_fhir
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # install torch / torch_geometric matching your CUDA or CPU setup
```

Scripts expect paths relative to the repository root (e.g. `data/`); adjust the `CONFIG` block at the top of the analysis scripts to your layout.

> **Scope note.** This repository is a curated subset of the full research pipeline. It covers the model, the data loading and the analyses behind the main results, but it is **not a turnkey reproduction**: the training configuration YAML and a few auxiliary modules are not included, and the clinical data cannot be shared.

## Data availability

The clinical data cannot be released for legal and data-protection reasons. Researchers may request access from the University Hospital Essen data governance office. The example graph is a synthetic illustration of the format only.

## Cite

```bibtex
@article{bahn2025latent,
  title   = {Latent Trajectory Dynamics in FHIR-based Patient Graph Embeddings},
  author  = {Bahn, Mikel and Eryilmaz, Bahadir and Chu, Bohao and Elfert, Kilian and Borys, Katarzyna and Friedrich, Christoph M and Nensa, Felix},
  journal = {JMIR Preprints},
  doi     = {10.2196/108742}
}
```

GitHub's "Cite this repository" button uses `CITATION.cff`.

## License and funding

Code: [MIT](LICENSE). Funded by a PhD grant from the DFG Research Training Group 2535 *Knowledge- and Data-Based Personalisation of Medicine at the Point of Care* (WisPerMed). Conflicts of interest: none declared. Ethics approval 2024Q354, informed consent waived.
