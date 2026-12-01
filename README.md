# Latent Trajectory Dynamics in FHIR-based Patient Graph Embeddings

Code accompanying the JMIR preprint on what encounter-to-encounter movement in recurrent graph embeddings of electronic health records actually represents.

**Project page:** https://mibah.github.io/latent_trajectory_dynamics_in_fhir/ · **Preprint:** https://preprints.jmir.org/preprint/108742 · **DOI:** https://doi.org/10.2196/108742

## What this is about

Patient histories were represented as FHIR-based longitudinal graphs (encounters linked to ICD-10-GM diagnoses, OPS procedures and encounter-type tokens). A graph variational autoencoder with graph-attention message passing and a recurrent encounter module produces 256-dimensional patient-state trajectories (51,538 encounter states, 2,990 melanoma patients, 48,548 transitions).

A large latent step could mean documented clinical change, documentation volume, patient identity, architecture, or recurrent temporal structure. The paper separates these explanations with identically conditioned controls: untrained encoders, global and within-patient temporal shuffles, held-out patients, and matched component ablations.

**Key findings**

- Static latent "regimes" (intrinsic dimensionality, silhouette structure, dwell-like occupancy) are prior-sensitive and **not** validated clinical states.
- **Content calibrates step size:** code-set Jaccard distance tracks update magnitude (Spearman ρ = 0.278 vs 0.023 for untrained encoders).
- **Recurrent history sets persistence:** displacement after large updates persists beyond untrained and shuffled controls (Cohen d = 1.01 vs 0.35 / 0.49), also in held-out patients.
- An unordered bag-of-codes model reproduces the content calibration; removing recurrence reduces persistence.

## Repository layout

| Path | Content |
|---|---|
| `src/nn_models/` | Graph VAE with recurrent encounter module |
| `src/paris_pyg_loss_skip.py` | Training entry point |
| `src/utils/` | Graph construction, PyG loader, code-embedding (SVD), generation utilities |
| `src/configurations/` | Config handling |
| `src/analysis/` | Analyses for the paper: dynamics, controls, shuffles, ablations, cohort table |
| `example_patient_graph.json` | Synthetic example of the patient-graph format |
| `docs/` | Source of the GitHub Pages project page |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # torch / torch_geometric: install the build matching your CUDA/CPU setup
```

Paths in the scripts are relative to the repository root (`data/`, `src/...`); adjust the `CONFIG` blocks at the top of the analysis scripts to your setup.

## Data availability

The clinical data cannot be released for legal and data-protection reasons. Researchers may request access from the University Hospital Essen data governance office. `example_patient_graph.json` is a synthetic illustration of the input format only.

## License

Code: MIT (see `LICENSE`). The code is a curated subset of the full analysis pipeline covering the main components of the paper; the training configuration YAML is not included.

## Citation

See `CITATION.cff` or cite the paper: Bahn M, Eryilmaz B, Chu B, Elfert K, Borys K, Friedrich CM, Nensa F. JMIR Preprints, doi:10.2196/108742.

## Funding

DFG Research Training Group 2535 "Knowledge- and Data-Based Personalisation of Medicine at the Point of Care" (WisPerMed).
