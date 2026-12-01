import os
import sys
import json
import traceback
import warnings
from collections import defaultdict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)


CONFIG = {
    "project_root": ".",

    "checkpoint_subdir": "skip_experi_sup_graph_gat_read",

    "model_type": "skip",

    "config_yaml":
        "src/configurations/sup_graph_gat_config.yaml",
    "config_yaml_name": "sup_graph_gat_config.yaml",

    "data_path_fallback": "data/paris",

    "force_fresh_processing": False,

    "init_feature_dim": 64,

    "output_dir":   "dynamics_analysis_output",

    "max_patients":          None,
    "min_encounters":        3,
    "max_trajectory_length": 80,

    "n_pca_components":      10,
    "n_attractors":          6,
    "lyapunov_max_tau":      10,
    "noise_sweep_sigmas":    [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0],
    "noise_sweep_samples":   200,
}


class Tee:
    def __init__(self, path):
        self.file = open(path, "w")
        self.stdout = sys.stdout
    def write(self, s):
        self.file.write(s)
        self.stdout.write(s)
    def flush(self):
        self.file.flush()
        self.stdout.flush()
    def close(self):
        self.file.close()


def banner(title, char="="):
    line = char * 78
    print(f"\n{line}\n  {title}\n{line}")

def subbanner(title):
    print(f"\n--- {title} ---")


def build_model_for_type(model_type, model_cfg, device):
    """Branches by model_type just like run_PAPER_analyses.build_model()."""
    if model_type == "skip":
        from src.nn_models.GVAE_paris_experi_loss_skip import (
            VariationalGCNEncoder as Encoder,
            ConditionalVGAE as Model,
        )
    elif model_type == "vanilla":
        from src.nn_models.GVAE_paris_experi import (
            VariationalGCNEncoder as Encoder,
            ConditionalVGAE as Model,
        )
    elif model_type == "attention":
        from src.nn_models.GVAE_paris_experi_attention_full import (
            VariationalGCNEncoder as Encoder,
            ConditionalVGAE as Model,
        )
    elif model_type == "augmented_z":
        from src.nn_models.GVAE_paris_experi_loss_z_augmented import (
            VariationalGCNEncoder as Encoder,
            ConditionalVGAE as Model,
        )
    elif model_type == "no_edge_clean":
        from src.nn_models.GVAE_paris_experi_loss_no_edge_clean import (
            VariationalGCNEncoder as Encoder,
            ConditionalVGAE as Model,
        )
    elif model_type == "no_edge_clean_end_plain":
        from src.nn_models.GVAE_paris_experi_loss_no_edge_clean_end import (
            VariationalGCNEncoder as Encoder,
            ConditionalVGAE as Model,
        )
    else:
        raise ValueError(
            f"Unsupported model_type {model_type!r}. "
            f"Add a branch in build_model_for_type() for it."
        )

    encoder = Encoder(
        model_cfg["in_channels"],
        model_cfg["latent_dim"],
        context_dim=model_cfg["context_dim"],
        num_labels=model_cfg["classes"],
    ).to(device)
    model = Model(
        encoder,
        model_cfg["in_channels"],
        model_cfg["latent_dim"],
        model_cfg["classes"],
        largest_encounter_size=model_cfg["largest_encounter_size"],
    ).to(device)
    return model


def load_model_and_data(cfg):
    banner("STEP 1 · LOADING MODEL AND DATA")

    project_root = os.path.abspath(cfg["project_root"])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device:                {device}")
    print(f"  project_root:          {project_root}")
    print(f"  checkpoint_subdir:     {cfg['checkpoint_subdir']}")
    print(f"  model_type:            {cfg['model_type']}")

    ckpt_dir   = os.path.join(project_root, "src/checkpoints", cfg["checkpoint_subdir"])
    ckpt_path  = os.path.join(ckpt_dir, "best_model.pt")
    config_path = os.path.join(ckpt_dir, "best_model_config.json")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Model config not found: {config_path}")

    with open(config_path, "r") as f:
        model_config = json.load(f)
    print(f"  model config:          {config_path}")
    print(f"    in_channels       = {model_config['in_channels']}")
    print(f"    latent_dim        = {model_config['latent_dim']}")
    print(f"    context_dim       = {model_config['context_dim']}")
    print(f"    classes           = {model_config['classes']}")
    print(f"    largest_enc_size  = {model_config['largest_encounter_size']}")

    from src.utils.pyg_loader import HeteroJSONDataset
    from src.utils.generation_utils import analyze_dataset

    data_path = None
    main_context = None
    if cfg.get("config_yaml"):
        try:
            from src.configurations.configurator import Configurator
            configurator = Configurator()
            _ = configurator.get_config(cfg["config_yaml"], cfg["config_yaml_name"])
            main_context = configurator.get_main_context(None)
            data_path = main_context["data_file_path"]
            print(f"  data path (yaml):      {data_path}")
        except Exception as e:
            print(f"  ⚠ Configurator failed ({e}); falling back to data_path_fallback")

    if data_path is None:
        data_path = cfg["data_path_fallback"]
        print(f"  data path (fallback):  {data_path}")

    if cfg.get("force_fresh_processing"):
        import shutil
        processed = os.path.join(data_path, "processed")
        if os.path.isdir(processed):
            shutil.rmtree(processed)
            print(f"  ✓ deleted {processed}")

    print(f"\n  analysing dataset folder: {data_path}")
    data_meta = analyze_dataset(os.path.join(data_path, "raw"))

    label_codes  = main_context["icd_codes"]     if main_context else None
    context_drop = main_context["context_drop"]  if main_context else []
    embedding_t  = main_context["embedding_type"] if main_context else "svd"

    dataset = HeteroJSONDataset(
        root=data_path,
        label_codes=label_codes,
        context_drop=context_drop,
        super_node=False,
        embedding_type=embedding_t,
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True,
        init_feature_dim=cfg["init_feature_dim"],
    )
    if not getattr(dataset, "meta", None):
        meta_p = os.path.join(dataset.processed_dir, "meta.pt")
        dataset.meta = torch.load(meta_p)
    if not dataset.id_to_labels_map:
        all_codes = set()
        for meta in dataset.meta.values():
            for code in meta.get("node_content_list", []):
                if code not in ["None", "End", "Encounter"]:
                    all_codes.add(code)
        dataset.id_to_labels_map = {i: c for i, c in enumerate(sorted(all_codes))}

    print(f"  dataset size:          {len(dataset)} patients")
    print(f"  vocabulary:            {len(dataset.id_to_labels_map)} codes (tokens)")

    model = build_model_for_type(cfg["model_type"], model_config, device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"  checkpoint:            {ckpt_path}  (loaded OK)")

    return model, dataset, device, model_config


def extract_per_encounter_embeddings(model, dataset, device, cfg):
    banner("STEP 2 · EXTRACTING PER-ENCOUNTER LATENT TRAJECTORIES")

    from torch_geometric.loader import DataLoader

    trajectories = []
    patient_ids   = []
    enc_to_node_counts = []
    all_node_embs = []
    all_node_codes = []

    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    skipped = 0
    n_seen  = 0

    with torch.no_grad():
        for batch_idx, data in enumerate(loader):
            if cfg["max_patients"] is not None and n_seen >= cfg["max_patients"]:
                break
            try:
                data = data.to(device)
                meta_idx = data.meta_id.item()
                meta = dataset.meta[meta_idx]
                pid  = meta["id"]

                mu_pool, logstd_pool, mu_local, logstd_local = model.encoder(
                    data.x, data.edge_index, data, data.batch,
                    context=None, dataset=dataset,
                )
                z_nodes = mu_local.detach().cpu().numpy()

                node_content = meta.get("node_content_list", [])
                for n_idx in range(min(len(node_content), z_nodes.shape[0])):
                    code = node_content[n_idx]
                    if code not in ["None", "End", "Encounter"]:
                        all_node_embs.append(z_nodes[n_idx])
                        all_node_codes.append(code)

                enc_dict = meta["encounter_to_nodes_idx"]
                z_encounters = []
                for enc_name, node_tuples in enc_dict.items():
                    if not node_tuples:
                        continue
                    idxs = [idx for idx, _ in node_tuples]
                    idxs = [i for i in idxs if i < z_nodes.shape[0]]
                    if not idxs:
                        continue
                    enc_emb = z_nodes[idxs].mean(axis=0)
                    z_encounters.append(enc_emb)

                if len(z_encounters) < cfg["min_encounters"]:
                    skipped += 1
                    continue

                Z = np.array(z_encounters)
                if Z.shape[0] > cfg["max_trajectory_length"]:
                    Z = Z[: cfg["max_trajectory_length"]]

                trajectories.append(Z)
                patient_ids.append(pid)
                enc_to_node_counts.append(Z.shape[0])
                n_seen += 1
            except Exception as e:
                skipped += 1
                continue

    print(f"  patients processed:        {n_seen}")
    print(f"  patients skipped:          {skipped}")
    print(f"  encounters per patient:    "
          f"mean={np.mean(enc_to_node_counts):.1f}  "
          f"median={np.median(enc_to_node_counts):.1f}  "
          f"max={np.max(enc_to_node_counts) if enc_to_node_counts else 0}  "
          f"min={np.min(enc_to_node_counts) if enc_to_node_counts else 0}")
    total_pts = sum(t.shape[0] for t in trajectories)
    print(f"  total (encounter, patient) points: {total_pts}")
    print(f"  total tokens with embeddings:      {len(all_node_embs)}")

    if trajectories:
        D = trajectories[0].shape[1]
        print(f"  latent dimensionality:     {D}")

    token_data = None
    if all_node_embs:
        token_data = {
            "embeddings": np.array(all_node_embs),
            "codes": all_node_codes,
        }
    return trajectories, patient_ids, token_data


def analysis_phasespace(trajectories, output_dir, cfg):
    banner("ANALYSIS A · PHASE-SPACE PROJECTION (PCA)")
    from sklearn.decomposition import PCA

    Z_all = np.vstack(trajectories)
    pos   = np.concatenate([np.arange(t.shape[0]) for t in trajectories])
    print(f"  fitting PCA on {Z_all.shape[0]} points × {Z_all.shape[1]} dims")

    n_comp = min(cfg["n_pca_components"], Z_all.shape[1], Z_all.shape[0])
    pca = PCA(n_components=n_comp)
    Z_pca = pca.fit_transform(Z_all)
    print(f"  retained {n_comp} components")
    print(f"  explained-variance ratio (top 10): "
          f"{np.round(pca.explained_variance_ratio_[:10], 4)}")
    print(f"  cumulative variance @ 2 PCs: {pca.explained_variance_ratio_[:2].sum():.3f}")
    print(f"  cumulative variance @ 5 PCs: {pca.explained_variance_ratio_[:5].sum():.3f}")
    print(f"  cumulative variance @ 10 PCs: {pca.explained_variance_ratio_[:10].sum():.3f}")

    pdf_path = os.path.join(output_dir, "A_phasespace_projection.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(Z_pca[:, 0], Z_pca[:, 1], c=pos, cmap="viridis",
                        s=8, alpha=0.5, edgecolors="none")
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("Encounter index (time)")
        ax.set_xlabel(f"PC 1  ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        ax.set_ylabel(f"PC 2  ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        ax.set_title("Phase space of patient trajectories (color = time)")
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 6))
        n_show = min(20, len(trajectories))
        rng = np.random.default_rng(0)
        idxs = rng.choice(len(trajectories), size=n_show, replace=False)
        offset = 0
        lengths = [t.shape[0] for t in trajectories]
        starts = np.cumsum([0] + lengths[:-1])
        for k, i in enumerate(idxs):
            s = starts[i]; e = s + lengths[i]
            traj = Z_pca[s:e]
            ax.plot(traj[:, 0], traj[:, 1], "-", alpha=0.55, linewidth=1.2,
                    color=plt.cm.tab20(k % 20))
            ax.scatter(traj[0, 0], traj[0, 1], marker="o", s=40,
                       color=plt.cm.tab20(k % 20), edgecolors="black", linewidths=0.6)
            ax.scatter(traj[-1, 0], traj[-1, 1], marker="X", s=60,
                       color=plt.cm.tab20(k % 20), edgecolors="black", linewidths=0.6)
        ax.set_xlabel(f"PC 1  ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        ax.set_ylabel(f"PC 2  ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        ax.set_title(f"Sample trajectories (◯ = start, ✕ = end)")
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(range(1, n_comp + 1), pca.explained_variance_ratio_,
               color="#3b6863", alpha=0.8)
        ax.plot(range(1, n_comp + 1),
                np.cumsum(pca.explained_variance_ratio_),
                "o-", color="#b9522e", label="cumulative")
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Explained variance ratio")
        ax.set_title("Scree plot")
        ax.legend()
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)

    print(f"  saved: {pdf_path}")
    return pca, Z_pca, starts, lengths


def analysis_driftfield(trajectories, pca, Z_pca, output_dir):
    banner("ANALYSIS B · DRIFT FIELD IN PHASE SPACE")

    starts = np.cumsum([0] + [t.shape[0] for t in trajectories[:-1]])
    pts, drifts = [], []
    for i, t in enumerate(trajectories):
        if t.shape[0] < 2:
            continue
        s = starts[i] if i < len(starts) else 0
        z = Z_pca[s:s + t.shape[0], :2]
        dz = np.diff(z, axis=0)
        pts.append(z[:-1])
        drifts.append(dz)
    pts    = np.vstack(pts)
    drifts = np.vstack(drifts)
    print(f"  number of (z_t, dz_t) pairs: {pts.shape[0]}")
    print(f"  mean |dz|:                   {np.linalg.norm(drifts, axis=1).mean():.4f}")
    print(f"  median |dz|:                 {np.median(np.linalg.norm(drifts, axis=1)):.4f}")

    xmin, xmax = pts[:, 0].min(), pts[:, 0].max()
    ymin, ymax = pts[:, 1].min(), pts[:, 1].max()
    nbin = 12
    xb = np.linspace(xmin, xmax, nbin + 1)
    yb = np.linspace(ymin, ymax, nbin + 1)
    grid_u = np.full((nbin, nbin), np.nan)
    grid_v = np.full((nbin, nbin), np.nan)
    grid_n = np.zeros((nbin, nbin))
    for (x, y), (du, dv) in zip(pts, drifts):
        ix = np.clip(np.searchsorted(xb, x) - 1, 0, nbin - 1)
        iy = np.clip(np.searchsorted(yb, y) - 1, 0, nbin - 1)
        if np.isnan(grid_u[iy, ix]):
            grid_u[iy, ix] = du; grid_v[iy, ix] = dv
        else:
            grid_u[iy, ix] += du; grid_v[iy, ix] += dv
        grid_n[iy, ix] += 1
    grid_u = grid_u / np.maximum(grid_n, 1)
    grid_v = grid_v / np.maximum(grid_n, 1)
    Xc, Yc = np.meshgrid((xb[:-1] + xb[1:]) / 2, (yb[:-1] + yb[1:]) / 2)

    pdf_path = os.path.join(output_dir, "B_drift_field.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(pts[:, 0], pts[:, 1], s=4, alpha=0.18, color="grey")
        mask = grid_n > 0
        ax.quiver(Xc[mask], Yc[mask], grid_u[mask], grid_v[mask],
                  scale_units="xy", angles="xy", scale=1.0,
                  color="#b9522e", width=0.0035)
        ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
        ax.set_title("Mean drift field  ⟨Δz | z⟩  in phase space")
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        norms = np.linalg.norm(drifts, axis=1)
        ax.hist(norms, bins=50, color="#3b6863", alpha=0.8)
        ax.set_xlabel("|Δz_t|  (step size in phase space)")
        ax.set_ylabel("count")
        ax.set_title("Distribution of step sizes")
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)
    print(f"  saved: {pdf_path}")


def analysis_eigenstructure(trajectories, output_dir):
    banner("ANALYSIS C · COVARIANCE EIGENSTRUCTURE")
    Z = np.vstack(trajectories)
    Z = Z - Z.mean(axis=0, keepdims=True)
    C = (Z.T @ Z) / max(Z.shape[0] - 1, 1)
    eigvals = np.linalg.eigvalsh(C)[::-1]
    eigvals = np.clip(eigvals, 0, None)
    total = eigvals.sum()
    ratio = eigvals / total if total > 0 else eigvals
    cum   = np.cumsum(ratio)

    pr = (eigvals.sum() ** 2) / (eigvals ** 2).sum() if (eigvals ** 2).sum() > 0 else np.nan
    n90 = int(np.searchsorted(cum, 0.9) + 1)
    n95 = int(np.searchsorted(cum, 0.95) + 1)

    print(f"  ambient latent dim:           {Z.shape[1]}")
    print(f"  participation ratio (D_eff):  {pr:.2f}")
    print(f"  components for 90% variance:  {n90}")
    print(f"  components for 95% variance:  {n95}")
    print(f"  top-5 eigenvalues:            "
          f"{np.round(eigvals[:5], 5).tolist()}")
    print(f"  top-5 variance ratio:         "
          f"{np.round(ratio[:5], 5).tolist()}")

    pdf_path = os.path.join(output_dir, "C_eigenstructure.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].semilogy(range(1, len(eigvals) + 1), eigvals,
                         "o-", color="#3b6863")
        axes[0].set_xlabel("Index")
        axes[0].set_ylabel("Eigenvalue (log)")
        axes[0].set_title("Covariance spectrum")
        axes[1].plot(range(1, len(cum) + 1), cum, "o-", color="#b9522e")
        axes[1].axhline(0.9, ls="--", color="grey", alpha=0.5, label="90 %")
        axes[1].axhline(0.95, ls=":", color="grey", alpha=0.5, label="95 %")
        axes[1].set_xlabel("Number of components")
        axes[1].set_ylabel("Cumulative variance")
        axes[1].set_title(f"Cumulative variance  (D_eff = {pr:.1f})")
        axes[1].legend()
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)
    print(f"  saved: {pdf_path}")
    return {"D_eff": pr, "n90": n90, "n95": n95, "eigvals": eigvals}


def _normalized_dotcorr(trajectories, max_tau, baseline="raw"):
    """
    baseline:
      'raw'        — leave traj as is
      'global'     — subtract global mean across all (patient, time) points
      'per_traj'   — subtract each trajectory's own mean
    Returns array of length max_tau+1.
    """
    if baseline == "global":
        Z = np.vstack(trajectories)
        mu_global = Z.mean(axis=0, keepdims=True)
    else:
        mu_global = None

    sums = np.zeros(max_tau + 1)
    counts = np.zeros(max_tau + 1)
    for traj in trajectories:
        T = traj.shape[0]
        if T < 2:
            continue
        if baseline == "raw":
            x = traj
        elif baseline == "global":
            x = traj - mu_global
        elif baseline == "per_traj":
            x = traj - traj.mean(axis=0, keepdims=True)
        else:
            raise ValueError(baseline)
        norms = np.linalg.norm(x, axis=1)
        denom = (norms ** 2).mean()
        if denom <= 1e-12:
            continue
        for tau in range(min(max_tau + 1, T)):
            a = x[: T - tau]
            b = x[tau:]
            c = (a * b).sum(axis=1).mean() / denom
            sums[tau] += c
            counts[tau] += 1
    return sums / np.maximum(counts, 1)


def _cosine_corr(trajectories, max_tau):
    """⟨cos(z_t, z_{t+τ})⟩  averaged over (patient, time)."""
    sums = np.zeros(max_tau + 1)
    counts = np.zeros(max_tau + 1)
    for traj in trajectories:
        T = traj.shape[0]
        if T < 2:
            continue
        norms = np.linalg.norm(traj, axis=1)
        for tau in range(min(max_tau + 1, T)):
            a = traj[: T - tau]
            b = traj[tau:]
            na = norms[: T - tau]
            nb = norms[tau:]
            denom = (na * nb)
            mask = denom > 1e-12
            if not mask.any():
                continue
            cos = (a * b).sum(axis=1)[mask] / denom[mask]
            sums[tau] += cos.mean()
            counts[tau] += 1
    return sums / np.maximum(counts, 1)


def _first_below(arr, threshold):
    """Smallest τ ≥ 1 with arr[τ] < threshold, else None."""
    for tau in range(1, len(arr)):
        if arr[tau] < threshold:
            return tau
    return None


def analysis_autocorrelation(trajectories, output_dir):
    banner("ANALYSIS D · TRAJECTORY AUTOCORRELATION  (4 baselines)")
    max_tau = 12

    raw   = _normalized_dotcorr(trajectories, max_tau, "raw")
    glob  = _normalized_dotcorr(trajectories, max_tau, "global")
    pertr = _normalized_dotcorr(trajectories, max_tau, "per_traj")
    cos   = _cosine_corr(trajectories, max_tau)

    target = 1.0 / np.e
    tau_raw   = _first_below(raw,   target)
    tau_glob  = _first_below(glob,  target)
    tau_pertr = _first_below(pertr, target)
    tau_cos   = _first_below(cos,   target)

    def fmt_row(label, c):
        return (f"  {label:<22}  C(0)={c[0]:+.4f}  C(1)={c[1]:+.4f}  "
                f"C(2)={c[2]:+.4f}  C(5)={c[min(5, len(c)-1)]:+.4f}  "
                f"C(10)={c[min(10, len(c)-1)]:+.4f}")
    print(fmt_row("RAW (no subtract)", raw))
    print(fmt_row("GLOBAL-MEAN sub.",  glob))
    print(fmt_row("PER-TRAJ MEAN sub.", pertr))
    print(fmt_row("COSINE-SIMILARITY",  cos))

    subbanner("Decorrelation times  (smallest τ with C(τ) < 1/e)")
    print(f"  raw:               τ* = {tau_raw}")
    print(f"  global-mean:       τ* = {tau_glob}")
    print(f"  per-trajectory:    τ* = {tau_pertr}")
    print(f"  cosine similarity: τ* = {tau_cos}")

    subbanner("Quick reading")
    drift_signal = max(raw[1], glob[1])
    fluct_signal = pertr[1]
    if drift_signal - fluct_signal > 0.2:
        print(f"  → strong patient-identity drift dominates over encounter-level")
        print(f"     fluctuations:  raw/global C(1)={drift_signal:+.3f} vs.")
        print(f"     per-traj C(1)={fluct_signal:+.3f}  (gap = {drift_signal - fluct_signal:.3f}).")
        print(f"  → trajectories ENCODE patient identity in position; the")
        print(f"     deviations around that position are nearly independent.")
    else:
        print(f"  → no large gap between raw and per-traj baselines; encounter-")
        print(f"     level fluctuations carry comparable signal to patient drift.")

    pdf_path = os.path.join(output_dir, "D_autocorrelation.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        taus = np.arange(max_tau + 1)
        axes[0].plot(taus, raw,   "o-", color="#1c2230", label=f"raw  (τ*={tau_raw})")
        axes[0].plot(taus, glob,  "s-", color="#3b6863", label=f"global-mean  (τ*={tau_glob})")
        axes[0].plot(taus, pertr, "^-", color="#b9522e", label=f"per-traj mean  (τ*={tau_pertr})")
        axes[0].axhline(1 / np.e, ls="--", color="grey", alpha=0.6, label="1/e")
        axes[0].axhline(0, ls="-", color="black", alpha=0.3, lw=0.5)
        axes[0].set_xlabel("Lag τ (encounters)")
        axes[0].set_ylabel("Normalized C(τ)")
        axes[0].set_title("Autocorrelation under three baselines")
        axes[0].legend(loc="best", fontsize=9)
        axes[0].grid(alpha=0.3)

        axes[1].plot(taus, cos, "o-", color="#7a4ea3",
                     label=f"⟨cos(z_t, z_{{t+τ}})⟩  (τ*={tau_cos})")
        axes[1].axhline(1 / np.e, ls="--", color="grey", alpha=0.6, label="1/e")
        axes[1].axhline(0, ls="-", color="black", alpha=0.3, lw=0.5)
        axes[1].set_xlabel("Lag τ (encounters)")
        axes[1].set_ylabel("Cosine similarity")
        axes[1].set_title("Embedding-geometric autocorrelation")
        axes[1].legend(loc="best", fontsize=9)
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)
    print(f"\n  saved: {pdf_path}")
    return {
        "raw":           raw,
        "global_mean":   glob,
        "per_traj_mean": pertr,
        "cosine":        cos,
        "tau_raw":       tau_raw,
        "tau_global":    tau_glob,
        "tau_per_traj":  tau_pertr,
        "tau_cosine":    tau_cos,
        "autocorr":      pertr,
        "tau_star":      tau_pertr,
    }


def analysis_attractors(trajectories, output_dir, cfg):
    banner("ANALYSIS E · ATTRACTOR DETECTION (clusters + local Jacobi)")
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    Z_all = np.vstack(trajectories)
    starts = np.cumsum([0] + [t.shape[0] for t in trajectories[:-1]])

    n_lin_dims = min(10, Z_all.shape[1])
    pca_lin = PCA(n_components=n_lin_dims).fit(Z_all)
    Z_lin   = pca_lin.transform(Z_all)
    print(f"  linearization subspace: top {n_lin_dims} PCs "
          f"(cum. variance = {pca_lin.explained_variance_ratio_.sum()*100:.1f}%)")

    K = cfg["n_attractors"]
    km = KMeans(n_clusters=K, n_init=10, random_state=0)
    labels = km.fit_predict(Z_all)
    centers_full = km.cluster_centers_
    centers_lin  = pca_lin.transform(centers_full)

    pts_lin, drifts_lin, lab_pairs = [], [], []
    for i, t in enumerate(trajectories):
        if t.shape[0] < 2:
            continue
        s = starts[i] if i < len(starts) else 0
        t_lin = pca_lin.transform(t)
        local_labels = labels[s:s + t.shape[0]]
        pts_lin.append(t_lin[:-1])
        drifts_lin.append(np.diff(t_lin, axis=0))
        lab_pairs.append(local_labels[:-1])
    pts_lin    = np.vstack(pts_lin)
    drifts_lin = np.vstack(drifts_lin)
    lab_pairs  = np.concatenate(lab_pairs)

    end_labels = []
    for i, t in enumerate(trajectories):
        s = starts[i] if i < len(starts) else 0
        end_labels.append(labels[s + t.shape[0] - 1])
    end_labels = np.array(end_labels)
    end_counts = np.bincount(end_labels, minlength=K)
    print(f"  cluster sizes (total):       {np.bincount(labels, minlength=K).tolist()}")
    print(f"  cluster sizes (end-points):  {end_counts.tolist()}")
    print(f"  cluster end-fraction:        "
          f"{np.round(end_counts / max(end_counts.sum(), 1), 3).tolist()}")

    subbanner(f"Per-cluster local linearization in top-{n_lin_dims} PC subspace")
    cluster_summary = []
    for k in range(K):
        mask = lab_pairs == k
        if mask.sum() < 5:
            print(f"  cluster {k}: too few samples ({mask.sum()}), skipped")
            cluster_summary.append({"k": k, "n": int(mask.sum()), "lambda_max": np.nan})
            continue
        X = pts_lin[mask] - centers_lin[k]
        Y = drifts_lin[mask]
        try:
            ridge = 1e-3
            G = X.T @ X + ridge * np.eye(X.shape[1])
            J_T = np.linalg.solve(G, X.T @ Y)
            J = J_T.T
            eigs = np.linalg.eigvals(J)
            re = eigs.real
            lam_max = float(re.max())
            lam_min = float(re.min())
            n_pos   = int((re > 0).sum())
            n_neg   = int((re < 0).sum())
            if n_pos == 0:
                kind = "sink   (stable / attractor)"
            elif n_neg == 0:
                kind = "source (unstable / repellor)"
            else:
                kind = f"saddle ({n_pos}+ / {n_neg}-)"
            mean_drift = float(np.linalg.norm(Y.mean(axis=0)))
            print(f"  cluster {k}:  n={mask.sum():5d}  "
                  f"Re(λ) ∈ [{lam_min:+.3f}, {lam_max:+.3f}]  "
                  f"|⟨Δz⟩|={mean_drift:.3f}   → {kind}")
            cluster_summary.append({
                "k": k, "n": int(mask.sum()),
                "lambda_max": lam_max, "lambda_min": lam_min,
                "n_pos": n_pos, "n_neg": n_neg,
                "mean_drift": mean_drift, "kind": kind,
                "end_fraction": float(end_counts[k] / max(end_counts.sum(), 1)),
            })
        except Exception as e:
            print(f"  cluster {k}: linearization failed: {e}")
            cluster_summary.append({"k": k, "n": int(mask.sum()), "lambda_max": np.nan})

    pca2 = PCA(n_components=2).fit(Z_all)
    Z2 = pca2.transform(Z_all)
    centers_2 = pca2.transform(centers_full)

    pdf_path = os.path.join(output_dir, "E_attractors.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(Z2[:, 0], Z2[:, 1], c=labels, cmap="tab10",
                   s=6, alpha=0.4, edgecolors="none")
        for k in range(K):
            info = cluster_summary[k]
            lam = info.get("lambda_max", np.nan)
            if not np.isnan(lam):
                if "sink" in info.get("kind", ""):
                    mark, mcolor = "X", "#3b6863"
                elif "source" in info.get("kind", ""):
                    mark, mcolor = "^", "#b9522e"
                else:
                    mark, mcolor = "o", "black"
            else:
                mark, mcolor = "s", "grey"
            ax.scatter(centers_2[k, 0], centers_2[k, 1],
                       marker=mark, s=200, color=mcolor,
                       edgecolors="white", linewidths=1.5)
            ax.annotate(f"{k}", (centers_2[k, 0], centers_2[k, 1]),
                        fontsize=11, ha="center", va="center",
                        color="white", weight="bold")
        ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
        ax.set_title(f"K-means clusters & local stability\n"
                     f"X = sink, ▲ = source, ● = saddle (analyzed in top-{n_lin_dims} PCs)")
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)
    print(f"  saved: {pdf_path}")
    return cluster_summary


def analysis_lyapunov(trajectories, output_dir, cfg):
    banner("ANALYSIS F · LYAPUNOV EXPONENT (Rosenstein-style)")
    """
    For each (patient, time) point in a trajectory, find its nearest neighbour
    in some *other* trajectory. Track how their futures diverge.  The slope of
    log(divergence) vs τ is the largest Lyapunov exponent.
    """
    max_tau = cfg["lyapunov_max_tau"]

    pool_z, pool_p, pool_t = [], [], []
    for pi, traj in enumerate(trajectories):
        for ti in range(traj.shape[0]):
            if ti + max_tau < traj.shape[0]:
                pool_z.append(traj[ti])
                pool_p.append(pi)
                pool_t.append(ti)
    pool_z = np.array(pool_z)
    pool_p = np.array(pool_p)
    pool_t = np.array(pool_t)
    N = pool_z.shape[0]
    if N < 100:
        print(f"  too few usable points ({N}) — skipping Lyapunov analysis")
        return {"lambda_max": None}
    print(f"  usable reference points (with future of length {max_tau}): {N}")

    rng = np.random.default_rng(0)
    n_query = min(2000, N)
    qry = rng.choice(N, size=n_query, replace=False)
    print(f"  using {n_query} reference points for divergence estimation")

    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=20).fit(pool_z)

    log_div_sum = np.zeros(max_tau + 1)
    log_div_cnt = np.zeros(max_tau + 1)
    for q in qry:
        z_q = pool_z[q:q+1]
        p_q = pool_p[q]; t_q = pool_t[q]
        d_q, ind_q = nn.kneighbors(z_q, n_neighbors=20)
        partner = None
        for cand_idx in ind_q[0][1:]:
            if pool_p[cand_idx] != p_q:
                partner = cand_idx
                break
        if partner is None:
            continue
        p_b = pool_p[partner]; t_b = pool_t[partner]
        traj_q = trajectories[p_q]
        traj_b = trajectories[p_b]
        for tau in range(max_tau + 1):
            if t_q + tau >= traj_q.shape[0] or t_b + tau >= traj_b.shape[0]:
                break
            d = np.linalg.norm(traj_q[t_q + tau] - traj_b[t_b + tau])
            if d <= 0:
                continue
            log_div_sum[tau] += np.log(d)
            log_div_cnt[tau] += 1
    log_div = log_div_sum / np.maximum(log_div_cnt, 1)

    valid = log_div_cnt > 0
    taus = np.arange(max_tau + 1)
    fit_lo, fit_hi = 1, min(6, max_tau)
    fit_mask = valid & (taus >= fit_lo) & (taus <= fit_hi)
    if fit_mask.sum() >= 2:
        slope, intercept = np.polyfit(taus[fit_mask], log_div[fit_mask], 1)
    else:
        slope, intercept = np.nan, np.nan
    print(f"  log⟨div(τ)⟩ at τ=0..{max_tau}:")
    for tau in taus:
        if valid[tau]:
            print(f"    τ={tau:2d}   log d = {log_div[tau]:+.4f}   "
                  f"(n={int(log_div_cnt[tau])})")
    print(f"\n  fit range:       τ ∈ [{fit_lo}, {fit_hi}]")
    print(f"  Lyapunov slope:  λ ≈ {slope:+.4f}   (nats per encounter)")
    if not np.isnan(slope):
        if slope > 0.02:
            interpretation = "POSITIVE  → expansive (chaotic-like)"
        elif slope < -0.02:
            interpretation = "NEGATIVE  → contractive (attractor-like)"
        else:
            interpretation = "≈ 0       → marginal / critical"
        print(f"  interpretation:  {interpretation}")

    pdf_path = os.path.join(output_dir, "F_lyapunov.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(taus[valid], log_div[valid], "o-", color="#3b6863",
                label="⟨log d(τ)⟩")
        if not np.isnan(slope):
            tx = taus[fit_mask]
            ax.plot(tx, slope * tx + intercept, "--", color="#b9522e",
                    label=f"linear fit  λ ≈ {slope:+.3f}")
        ax.set_xlabel("τ  (encounter steps)")
        ax.set_ylabel("⟨log d(τ)⟩")
        ax.set_title("Divergence of nearby trajectory pairs")
        ax.legend()
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)
    print(f"  saved: {pdf_path}")
    return {"lambda_max": float(slope) if not np.isnan(slope) else None,
            "log_div": log_div.tolist()}


def analysis_phase_diagrams(trajectories, output_dir, cfg):
    banner("ANALYSIS I · PHASE DIAGRAMS")
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans

    Z_all = np.vstack(trajectories)
    lengths = [t.shape[0] for t in trajectories]
    starts = np.cumsum([0] + lengths[:-1])

    pca = PCA(n_components=2).fit(Z_all)
    Z2 = pca.transform(Z_all)
    ev = pca.explained_variance_ratio_
    print(f"  2-D PCA basis: explained variance = "
          f"{ev[0]*100:.1f}% + {ev[1]*100:.1f}% = {ev.sum()*100:.1f}%")

    print("\n  [I.1] computing stream-plot grid …")
    nbin = 30
    xmin, xmax = np.percentile(Z2[:, 0], [1, 99])
    ymin, ymax = np.percentile(Z2[:, 1], [1, 99])
    xb = np.linspace(xmin, xmax, nbin + 1)
    yb = np.linspace(ymin, ymax, nbin + 1)
    Xc, Yc = np.meshgrid((xb[:-1] + xb[1:]) / 2, (yb[:-1] + yb[1:]) / 2)
    U = np.zeros((nbin, nbin))
    V = np.zeros((nbin, nbin))
    N = np.zeros((nbin, nbin))
    for i, traj in enumerate(trajectories):
        if traj.shape[0] < 2:
            continue
        s = starts[i]
        z = Z2[s:s + traj.shape[0]]
        dz = np.diff(z, axis=0)
        for (x, y), (du, dv) in zip(z[:-1], dz):
            ix = np.clip(np.searchsorted(xb, x) - 1, 0, nbin - 1)
            iy = np.clip(np.searchsorted(yb, y) - 1, 0, nbin - 1)
            U[iy, ix] += du
            V[iy, ix] += dv
            N[iy, ix] += 1
    U /= np.maximum(N, 1)
    V /= np.maximum(N, 1)
    valid = N > 5
    speed = np.sqrt(U ** 2 + V ** 2)
    print(f"        grid cells with > 5 samples: {int(valid.sum())} / {nbin*nbin}")
    print(f"        max  |⟨Δz⟩|  in grid:  {speed.max():.3f}")
    print(f"        mean |⟨Δz⟩|  in grid:  {speed[valid].mean():.3f}")

    km = KMeans(n_clusters=cfg["n_attractors"], n_init=10, random_state=0).fit(Z_all)
    centers_2 = pca.transform(km.cluster_centers_)

    print("\n  [I.2] computing free-energy landscape …")
    nh = 60
    H, hx, hy = np.histogram2d(
        Z2[:, 0], Z2[:, 1], bins=nh,
        range=[[xmin, xmax], [ymin, ymax]],
    )
    p = H / max(H.sum(), 1)
    eps = 1e-6
    F = -np.log(p + eps)
    F = F - F.min()
    F = np.clip(F, 0, 12)
    print(f"        free-energy range:  [0, {F.max():.2f}]  (clipped at 12 for display)")
    from scipy.ndimage import minimum_filter
    fmin = minimum_filter(F, size=11)
    minima_mask = (F == fmin) & (F < 2.5)
    miny, minx = np.where(minima_mask)
    n_min = int(minima_mask.sum())
    print(f"        local minima found: {n_min}")

    print("\n  [I.3] computing Hovmöller density …")
    max_enc = int(np.percentile(lengths, 95))
    max_enc = min(max_enc, 40)
    n_pc1bin = 50
    pc1_edges = np.linspace(xmin, xmax, n_pc1bin + 1)
    hov = np.zeros((max_enc, n_pc1bin))
    counts_t = np.zeros(max_enc)
    for i, traj in enumerate(trajectories):
        s = starts[i]
        z = Z2[s:s + traj.shape[0], 0]
        for t_idx, val in enumerate(z):
            if t_idx >= max_enc:
                break
            ib = np.clip(np.searchsorted(pc1_edges, val) - 1, 0, n_pc1bin - 1)
            hov[t_idx, ib] += 1
            counts_t[t_idx] += 1
    hov_norm = hov / np.maximum(counts_t[:, None], 1)
    print(f"        Hovmöller grid: {max_enc} time-bins × {n_pc1bin} PC1-bins")
    print(f"        coverage at t={max_enc-1}: n={int(counts_t[-1])} patients still alive")

    print("\n  [I.4] computing recurrence plots …")
    target_len = int(np.median(lengths))
    by_diff = sorted(range(len(trajectories)),
                     key=lambda i: abs(lengths[i] - target_len))
    chosen = by_diff[:3]
    rec_data = []
    for ci in chosen:
        traj = trajectories[ci]
        T = traj.shape[0]
        D = np.linalg.norm(traj[:, None] - traj[None, :], axis=-1)
        eps = np.percentile(D[D > 0], 10) if (D > 0).any() else 1.0
        R = (D < eps).astype(float)
        rec_data.append((ci, T, D, R, eps))
        print(f"        patient idx={ci} (T={T}):  ε={eps:.3f}  "
              f"recurrence rate={R.mean():.3f}")

    pdf_path = os.path.join(output_dir, "I_phase_diagrams.pdf")
    with PdfPages(pdf_path) as pdf:

        plot_energy_flow_field(
            Z2=Z2,
            trajectories=trajectories,
            starts=starts,
            output_dir=output_dir,
            cfg=cfg,
            pdf=pdf,
        )

        fig, ax = plt.subplots(figsize=(8.5, 7))
        ax.hexbin(Z2[:, 0], Z2[:, 1], gridsize=50, cmap="Greys",
                  mincnt=1, alpha=0.4, extent=[xmin, xmax, ymin, ymax])
        try:
            strm = ax.streamplot(Xc, Yc, U, V, color=speed,
                                 cmap="plasma", density=1.6,
                                 linewidth=1.2, arrowsize=1.0)
            cbar = plt.colorbar(strm.lines, ax=ax, shrink=0.85)
            cbar.set_label("local flow speed  |⟨Δz⟩|")
        except Exception as e:
            print(f"        [warn] streamplot failed: {e} — falling back to quiver")
            mask = valid
            ax.quiver(Xc[mask], Yc[mask], U[mask], V[mask],
                      speed[mask], cmap="plasma", scale_units="xy",
                      angles="xy", scale=1.0)
        for k in range(centers_2.shape[0]):
            ax.scatter(centers_2[k, 0], centers_2[k, 1], marker="X",
                       s=180, color="white", edgecolors="black", linewidths=1.5,
                       zorder=10)
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
        ax.set_xlabel(f"PC 1  ({ev[0]*100:.1f}%)")
        ax.set_ylabel(f"PC 2  ({ev[1]*100:.1f}%)")
        ax.set_title("I.1  Phase portrait — drift vector field + streamlines")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.5, 7))
        Hx, Hy = (hx[:-1] + hx[1:]) / 2, (hy[:-1] + hy[1:]) / 2
        Xg, Yg = np.meshgrid(Hx, Hy, indexing="ij")
        cf = ax.contourf(Xg, Yg, F, levels=20, cmap="viridis_r")
        cs = ax.contour(Xg, Yg, F, levels=10, colors="white",
                        linewidths=0.5, alpha=0.4)
        cbar = plt.colorbar(cf, ax=ax, shrink=0.85)
        cbar.set_label("F(z) = −log p(z)   [arb. units]")
        ax.set_xlabel(f"PC 1  ({ev[0]*100:.1f}%)")
        ax.set_ylabel(f"PC 2  ({ev[1]*100:.1f}%)")
        ax.set_title("I.2  Free-energy landscape")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5))
        im = ax.imshow(hov_norm.T, aspect="auto", origin="lower",
                       cmap="magma",
                       extent=[0, max_enc, xmin, xmax])
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("p(PC 1 | encounter index)")
        ax.set_xlabel("Encounter index  (trajectory time)")
        ax.set_ylabel(f"PC 1  ({ev[0]*100:.1f}%)")
        ax.set_title("I.3  Hovmöller — phase distribution along trajectories")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, axes = plt.subplots(1, len(rec_data), figsize=(5 * len(rec_data), 5))
        if len(rec_data) == 1:
            axes = [axes]
        for ax, (ci, T, D, R, eps) in zip(axes, rec_data):
            ax.imshow(R, cmap="binary", origin="lower",
                      extent=[0, T, 0, T])
            ax.set_xlabel("encounter index j")
            ax.set_ylabel("encounter index i")
            ax.set_title(f"Patient idx={ci}  T={T}  ε={eps:.2f}")
        fig.suptitle("I.4  Recurrence plots — three sample patients", y=1.02)
        plt.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

    print(f"\n  saved: {pdf_path}")
    return {
        "n_minima":   int(n_min),
        "max_speed":  float(speed.max()),
        "mean_speed": float(speed[valid].mean()) if valid.any() else None,
    }


def analysis_token_geometry(token_data, output_dir):
    banner("ANALYSIS G · TOKEN (CODE) GEOMETRY")
    """
    Each medical code is a "token" in our vocabulary; the encoder gives it a
    distributed embedding via its node representation.  Aggregate per code:
    compute centroid & geometric properties.
    """
    if token_data is None:
        print("  no token embeddings collected; skipping")
        return None

    embs = token_data["embeddings"]
    codes = np.array(token_data["codes"])
    unique, counts = np.unique(codes, return_counts=True)
    print(f"  unique codes (tokens):   {len(unique)}")
    print(f"  per-token occurrences:   "
          f"min={counts.min()}  median={int(np.median(counts))}  max={counts.max()}")

    centroids = []
    spreads = []
    freqs = []
    used = []
    for c in unique:
        idx = codes == c
        if idx.sum() < 2:
            continue
        E = embs[idx]
        mu = E.mean(axis=0)
        sp = np.linalg.norm(E - mu, axis=1).mean()
        centroids.append(mu)
        spreads.append(sp)
        freqs.append(idx.sum())
        used.append(c)
    centroids = np.array(centroids)
    spreads = np.array(spreads)
    freqs = np.array(freqs)
    print(f"  codes with ≥2 occurrences (analyzed): {centroids.shape[0]}")
    print(f"  mean per-token spread:   {spreads.mean():.4f}")
    print(f"  median spread:           {np.median(spreads):.4f}")

    sort_idx = np.argsort(-freqs)
    ranks = np.arange(1, len(freqs) + 1)
    print(f"\n  TOP-10 most frequent tokens:")
    for i in range(min(10, len(used))):
        ci = sort_idx[i]
        print(f"    rank {i+1:2d}  '{used[ci]}'   freq={int(freqs[ci])}   "
              f"spread={spreads[ci]:.3f}")
    print(f"\n  TAIL: 10 least frequent (with ≥2):")
    for i in range(min(10, len(used))):
        ci = sort_idx[-(i + 1)]
        print(f"    rank -{i+1:2d}  '{used[ci]}'   freq={int(freqs[ci])}   "
              f"spread={spreads[ci]:.3f}")

    log_f = np.log(freqs.astype(float))
    if log_f.std() > 0 and spreads.std() > 0:
        rho = float(np.corrcoef(log_f, spreads)[0, 1])
    else:
        rho = np.nan
    print(f"\n  Pearson r ( log freq , spread ):  {rho:+.4f}")
    print(f"    (negative = rare tokens are more spread out;")
    print(f"     positive = rare tokens are tightly clustered)")

    from sklearn.decomposition import PCA
    pca = PCA(n_components=2).fit(centroids)
    C2 = pca.transform(centroids)

    pdf_path = os.path.join(output_dir, "G_token_geometry.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(C2[:, 0], C2[:, 1], c=np.log10(freqs),
                        cmap="viridis", s=18, alpha=0.7, edgecolors="none")
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("log10(frequency)")
        ax.set_xlabel("PC 1 of token centroids")
        ax.set_ylabel("PC 2 of token centroids")
        ax.set_title("Vocabulary geometry — each point is a medical code")
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        sorted_f = np.sort(freqs)[::-1]
        axes[0].loglog(ranks, sorted_f, "o", color="#3b6863", markersize=3)
        axes[0].set_xlabel("Rank (log)")
        axes[0].set_ylabel("Frequency (log)")
        axes[0].set_title("Rank–frequency distribution (Zipf check)")

        axes[1].scatter(log_f, spreads, s=10, alpha=0.5, color="#b9522e")
        axes[1].set_xlabel("log frequency")
        axes[1].set_ylabel("Embedding spread")
        axes[1].set_title(f"Frequency × spread  (r = {rho:+.3f})")
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)
    print(f"  saved: {pdf_path}")
    return {
        "n_codes": int(centroids.shape[0]),
        "mean_spread": float(spreads.mean()),
        "freq_spread_corr": float(rho) if not np.isnan(rho) else None,
    }


def analysis_critical_sweep(model, dataset, device, cfg, output_dir):
    banner("ANALYSIS H · CRITICAL-POINT NOISE SWEEP")
    """
    Mirror the Nikolentzos Fig. 5 noise sweep, but read it as a phase-transition
    plot: as σ increases, the latent-perturbation magnitude crosses a critical
    threshold where reconstructed/perturbed trajectories qualitatively diverge.
    We measure the *response*: average displacement of perturbed encoder output
    per unit input perturbation.  If response diverges at some σ_c, that's the
    signature of a phase transition.
    """
    from torch_geometric.loader import DataLoader

    sigmas = cfg["noise_sweep_sigmas"]
    n_samples = cfg["noise_sweep_samples"]

    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    z_pools, mu_locals = [], []
    n_collected = 0
    for data in loader:
        if n_collected >= n_samples:
            break
        try:
            data = data.to(device)
            with torch.no_grad():
                mu_pool, logstd_pool, mu_local, logstd_local = model.encoder(
                    data.x, data.edge_index, data, data.batch,
                    context=None, dataset=dataset,
                )
            z_pools.append(mu_pool.detach().cpu().numpy())
            mu_locals.append(mu_local.detach().cpu().numpy())
            n_collected += 1
        except Exception:
            continue
    if not z_pools:
        print("  could not collect any patient samples; skipping")
        return None

    z_pools = np.vstack(z_pools)
    print(f"  collected {z_pools.shape[0]} patient pooled-embeddings, dim {z_pools.shape[1]}")
    base_norm = np.linalg.norm(z_pools, axis=1).mean()
    print(f"  baseline ⟨‖z_pool‖⟩ = {base_norm:.4f}")

    results = []
    rng = np.random.default_rng(0)
    for sigma in sigmas:
        if sigma == 0:
            results.append({"sigma": 0.0, "rel_displacement": 0.0,
                            "response": 0.0, "novelty_proxy": 0.0})
            continue
        rels, novelties = [], []
        for j in range(min(z_pools.shape[0], 300)):
            z0 = z_pools[j]
            for _ in range(5):
                eps = rng.standard_normal(z0.shape) * sigma
                z_new = z0 + eps
                dz = np.linalg.norm(eps)
                resp = np.linalg.norm(z_new - z0) / max(dz, 1e-8)
                ds = np.linalg.norm(z_pools - z_new, axis=1)
                ds_sorted = np.sort(ds)
                nearest_other = ds_sorted[1] if len(ds_sorted) > 1 else ds_sorted[0]
                ds_self = np.linalg.norm(z0 - z_new)
                novel = float(nearest_other < ds_self)
                rels.append(ds_self / base_norm)
                novelties.append(novel)
        rels = np.array(rels)
        novelties = np.array(novelties)
        results.append({
            "sigma": sigma,
            "rel_displacement": float(rels.mean()),
            "response": float(rels.mean() / max(sigma, 1e-8)),
            "novelty_proxy": float(novelties.mean()),
        })

    print(f"\n  σ        ⟨‖Δz‖/‖z‖⟩    response   P(closer to other)")
    print(f"  -----    -----------    --------   ------------------")
    for r in results:
        print(f"  {r['sigma']:>5.2f}    "
              f"{r['rel_displacement']:>10.4f}    "
              f"{r['response']:>8.4f}    "
              f"{r['novelty_proxy']:>10.4f}")

    novelties = np.array([r["novelty_proxy"] for r in results])
    sigmas_arr = np.array([r["sigma"] for r in results])
    sigma_c = None
    for k in range(len(sigmas_arr) - 1):
        if novelties[k] < 0.5 <= novelties[k + 1]:
            f = (0.5 - novelties[k]) / max(novelties[k + 1] - novelties[k], 1e-8)
            sigma_c = sigmas_arr[k] + f * (sigmas_arr[k + 1] - sigmas_arr[k])
            break
    if sigma_c is not None:
        print(f"\n  estimated critical σ_c (P=0.5):  {sigma_c:.4f}")
    else:
        print(f"\n  no σ_c found in tested range (try larger σ values)")

    pdf_path = os.path.join(output_dir, "H_critical_sweep.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(sigmas_arr, [r["rel_displacement"] for r in results],
                     "o-", color="#3b6863", label="⟨‖Δz‖/‖z‖⟩")
        axes[0].set_xlabel("σ  (input noise scale)")
        axes[0].set_ylabel("Relative displacement")
        axes[0].set_title("Linear response in latent space")
        axes[0].grid(alpha=0.3)

        axes[1].plot(sigmas_arr, novelties, "o-", color="#b9522e",
                     label="P(closer to other)")
        axes[1].axhline(0.5, ls="--", color="grey", alpha=0.6)
        if sigma_c is not None:
            axes[1].axvline(sigma_c, ls=":", color="black", alpha=0.6,
                            label=f"σ_c ≈ {sigma_c:.3f}")
        axes[1].set_xlabel("σ")
        axes[1].set_ylabel("Novelty proxy")
        axes[1].set_title("Phase-transition-style sweep")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)
    print(f"  saved: {pdf_path}")
    return {"results": results, "sigma_c": sigma_c}


def print_final_summary(results):
    banner("FINAL SUMMARY — paste this block back for interpretation", char="#")
    print("\n[META]")
    print(f"  n_patients_used  : {results.get('n_patients', '?')}")
    print(f"  latent_dim       : {results.get('latent_dim', '?')}")

    print("\n[PHASE SPACE]")
    print(f"  cum_var_top2     : {results.get('cum_var_top2', '?')}")
    print(f"  cum_var_top5     : {results.get('cum_var_top5', '?')}")

    print("\n[EIGENSTRUCTURE]")
    eg = results.get("eigenstructure", {})
    print(f"  D_eff (PR)       : {eg.get('D_eff', '?')}")
    print(f"  n_components_90% : {eg.get('n90', '?')}")
    print(f"  n_components_95% : {eg.get('n95', '?')}")

    print("\n[AUTOCORRELATION]")
    ac = results.get("autocorr", {})
    print(f"  tau_raw          : {ac.get('tau_raw', '?')}")
    print(f"  tau_global_mean  : {ac.get('tau_global', '?')}")
    print(f"  tau_per_traj     : {ac.get('tau_per_traj', '?')}")
    print(f"  tau_cosine       : {ac.get('tau_cosine', '?')}")
    for key, label in [("raw", "C_raw"), ("global_mean", "C_glob"),
                       ("per_traj_mean", "C_traj"), ("cosine", "C_cos")]:
        arr = ac.get(key)
        if isinstance(arr, np.ndarray):
            print(f"  {label} (0..5)     : {np.round(arr[:6], 4).tolist()}")

    print("\n[ATTRACTORS]   (linearized in top-10 PC subspace)")
    for entry in results.get("attractors", []):
        lam_max = entry.get("lambda_max", None)
        lam_min = entry.get("lambda_min", None)
        lam_s = (f"[{lam_min:+.3f}, {lam_max:+.3f}]"
                 if (lam_max is not None and lam_min is not None
                     and not np.isnan(lam_max))
                 else "n/a")
        kind = entry.get("kind", "n/a")
        n = entry.get("n", 0)
        endfrac = entry.get("end_fraction", 0.0)
        print(f"  cluster {entry['k']}  n={n:5d}  Re(λ) ∈ {lam_s}  "
              f"end_frac={endfrac:.3f}  → {kind}")

    print("\n[LYAPUNOV]")
    print(f"  lambda_max       : {results.get('lyapunov', {}).get('lambda_max', '?')}")

    print("\n[TOKEN GEOMETRY]")
    tg = results.get("tokens", {}) or {}
    print(f"  n_codes_analyzed : {tg.get('n_codes', '?')}")
    print(f"  mean_spread      : {tg.get('mean_spread', '?')}")
    print(f"  freq_spread_corr : {tg.get('freq_spread_corr', '?')}")

    print("\n[CRITICAL SWEEP]")
    cs = results.get("critical", {}) or {}
    print(f"  sigma_c (P=0.5)  : {cs.get('sigma_c', '?')}")

    print("\n[PHASE DIAGRAMS]")
    pd = results.get("phase_diagrams", {}) or {}
    print(f"  free-energy minima : {pd.get('n_minima', '?')}")
    print(f"  max flow speed     : {pd.get('max_speed', '?')}")
    print(f"  mean flow speed    : {pd.get('mean_speed', '?')}")


    print("\n[ROBUST ATTRACTORS]")
    for entry in results.get("attractors_robust", []):
        lam = entry.get("lambda_max", np.nan)
        lam_s = f"{lam:+.4f}" if not np.isnan(lam) else "n/a"
        print(
            f"  cluster {entry['k']}  "
            f"n={entry['n']:5d}  "
            f"max Re(lambda)={lam_s}  "
            f"kind={entry.get('kind', 'n/a')}"
        )

    print("\n[METASTABILITY]")
    td = results.get("transition_dwell", {})
    for entry in td.get("dwell_summary", []):
        print(
            f"  cluster {entry['cluster']}  "
            f"mean dwell={entry['mean']:.2f}  "
            f"median={entry['median']:.2f}  "
            f"p90={entry['p90']:.2f}  "
            f"max={entry['max']}"
        )

    print("\n[JUMP PERSISTENCE]")
    jp = results.get("jump_persistence", {})
    if jp:
        print(f"  median step : {jp.get('median_step')}")
        print(f"  q90 step    : {jp.get('q90_step')}")
        print(f"  large curve : {np.round(jp.get('large_jump_curve', []), 4).tolist()}")
        print(f"  small curve : {np.round(jp.get('small_jump_curve', []), 4).tolist()}")

    print("\n[TOKEN CONTEXT EXAMPLES]")
    tk = results.get("token_context_examples", {})
    if tk:
        print(f"  freq-spread corr: {tk.get('freq_spread_corr')}")
        print("  most context-dependent:")
        for r in tk.get("most_context_dependent", [])[:10]:
            print(f"    {r['code']} freq={r['freq']} spread={r['spread']:.4f}")
    print("\n#### END OF SUMMARY — copy from [META] above through here ####\n")

def analysis_attractors_robust(trajectories, output_dir, cfg):
    banner("ANALYSIS E2 · ROBUST ATTRACTORS (PCA + RIDGE LOCAL JACOBIAN)")

    Z_all = np.vstack(trajectories)
    starts = np.cumsum([0] + [t.shape[0] for t in trajectories[:-1]])

    K = cfg["n_attractors"]
    km = KMeans(n_clusters=K, n_init=20, random_state=0)
    labels = km.fit_predict(Z_all)
    centers = km.cluster_centers_

    pts_full, drifts_full, lab_pairs = [], [], []

    for i, traj in enumerate(trajectories):
        if traj.shape[0] < 2:
            continue
        s = starts[i]
        local_labels = labels[s:s + traj.shape[0]]
        pts_full.append(traj[:-1])
        drifts_full.append(np.diff(traj, axis=0))
        lab_pairs.append(local_labels[:-1])

    pts_full = np.vstack(pts_full)
    drifts_full = np.vstack(drifts_full)
    lab_pairs = np.concatenate(lab_pairs)

    end_labels = []
    for i, traj in enumerate(trajectories):
        s = starts[i]
        end_labels.append(labels[s + traj.shape[0] - 1])
    end_labels = np.array(end_labels)
    end_counts = np.bincount(end_labels, minlength=K)

    print(f"  robust clusters:        {K}")
    print(f"  cluster sizes total:    {np.bincount(labels, minlength=K).tolist()}")
    print(f"  cluster endpoint count: {end_counts.tolist()}")
    print(f"  endpoint fractions:     {np.round(end_counts / max(end_counts.sum(), 1), 3).tolist()}")

    cluster_summary = []

    print("\n--- Robust local linearization: PCA-reduced Δz ≈ J z + ridge ---")

    for k in range(K):
        mask = lab_pairs == k
        n = int(mask.sum())

        if n < 30:
            print(f"  cluster {k}: too few samples n={n}, skipped")
            cluster_summary.append({
                "k": k,
                "n": n,
                "lambda_max": np.nan,
                "spectral_radius": np.nan,
                "mean_drift": np.nan,
                "kind": "too small",
                "end_fraction": float(end_counts[k] / max(end_counts.sum(), 1)),
            })
            continue

        X = pts_full[mask] - centers[k]
        Y = drifts_full[mask]

        n_local_dim = min(10, X.shape[1], max(2, n - 1))

        pca_local = PCA(n_components=n_local_dim)
        Xr = pca_local.fit_transform(X)

        Yr = Y @ pca_local.components_.T

        ridge = Ridge(alpha=1.0, fit_intercept=False)
        ridge.fit(Xr, Yr)

        J = ridge.coef_
        eigs = np.linalg.eigvals(J)

        max_re = float(np.max(eigs.real))
        spectral_radius = float(np.max(np.abs(eigs)))
        mean_drift = float(np.linalg.norm(Y.mean(axis=0)))

        if max_re < -0.02:
            kind = "sink-like / locally contracting"
        elif max_re > 0.02:
            kind = "unstable / saddle-like"
        else:
            kind = "near-critical / weakly stable"

        print(
            f"  cluster {k}: n={n:5d}  "
            f"local_dim={n_local_dim:2d}  "
            f"max Re(lambda)={max_re:+.4f}  "
            f"spectral_radius={spectral_radius:.4f}  "
            f"|mean Δz|={mean_drift:.4f}  "
            f"→ {kind}"
        )

        cluster_summary.append({
            "k": k,
            "n": n,
            "lambda_max": max_re,
            "spectral_radius": spectral_radius,
            "mean_drift": mean_drift,
            "kind": kind,
            "end_fraction": float(end_counts[k] / max(end_counts.sum(), 1)),
            "local_dim": n_local_dim,
        })

    pca_plot = PCA(n_components=2).fit(Z_all)
    Z2 = pca_plot.transform(Z_all)
    C2 = pca_plot.transform(centers)

    pdf_path = os.path.join(output_dir, "E2_robust_attractors.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(Z2[:, 0], Z2[:, 1], c=labels, cmap="tab10", s=6, alpha=0.35, edgecolors="none")

        for entry in cluster_summary:
            k = entry["k"]
            lam = entry["lambda_max"]
            if np.isnan(lam):
                marker = "x"
            elif lam < -0.02:
                marker = "X"
            elif lam > 0.02:
                marker = "o"
            else:
                marker = "D"

            ax.scatter(C2[k, 0], C2[k, 1], marker=marker, s=220, color="black",
                       edgecolors="white", linewidths=1.5)
            ax.annotate(str(k), (C2[k, 0], C2[k, 1]), ha="center", va="center",
                        color="white", fontsize=11, weight="bold")

        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_title("Robust attractor analysis: PCA + Ridge local Jacobian")
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        xs = [e["k"] for e in cluster_summary]
        ys = [e["lambda_max"] for e in cluster_summary]
        ax.bar(xs, ys)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axhline(0.02, linestyle="--", color="grey", alpha=0.7)
        ax.axhline(-0.02, linestyle="--", color="grey", alpha=0.7)
        ax.set_xlabel("Cluster")
        ax.set_ylabel("max Re(lambda)")
        ax.set_title("Local stability per cluster")
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    print(f"  saved: {pdf_path}")
    return {
        "labels": labels,
        "centers": centers,
        "summary": cluster_summary,
    }

def analysis_transition_dwell(trajectories, labels, output_dir):
    banner("ANALYSIS I · TRANSITION MATRIX AND DWELL TIMES")

    lengths = [t.shape[0] for t in trajectories]
    starts = np.cumsum([0] + lengths[:-1])
    K = int(labels.max()) + 1

    Tmat = np.zeros((K, K), dtype=float)
    dwell_times = defaultdict(list)

    for i, traj in enumerate(trajectories):
        s = starts[i]
        lab = labels[s:s + traj.shape[0]]

        for a, b in zip(lab[:-1], lab[1:]):
            Tmat[a, b] += 1

        run_label = lab[0]
        run_len = 1
        for x in lab[1:]:
            if x == run_label:
                run_len += 1
            else:
                dwell_times[int(run_label)].append(run_len)
                run_label = x
                run_len = 1
        dwell_times[int(run_label)].append(run_len)

    row_sums = Tmat.sum(axis=1, keepdims=True)
    P = Tmat / np.maximum(row_sums, 1)

    print("  transition counts:")
    print(Tmat.astype(int))

    print("\n  transition probabilities:")
    print(np.round(P, 3))

    print("\n  dwell-time summary:")
    dwell_summary = []
    for k in range(K):
        d = np.array(dwell_times[k], dtype=float)
        if len(d) == 0:
            continue
        entry = {
            "cluster": k,
            "n_runs": int(len(d)),
            "mean": float(d.mean()),
            "median": float(np.median(d)),
            "max": int(d.max()),
            "p90": float(np.percentile(d, 90)),
        }
        dwell_summary.append(entry)
        print(
            f"  cluster {k}: runs={entry['n_runs']:5d}  "
            f"mean={entry['mean']:.2f}  median={entry['median']:.2f}  "
            f"p90={entry['p90']:.2f}  max={entry['max']}"
        )

    pdf_path = os.path.join(output_dir, "I_transition_dwell.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(P, aspect="auto")
        plt.colorbar(im, ax=ax, label="P(next cluster | current cluster)")
        ax.set_xlabel("Next cluster")
        ax.set_ylabel("Current cluster")
        ax.set_title("Cluster transition matrix")
        ax.set_xticks(range(K))
        ax.set_yticks(range(K))
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        data = [dwell_times[k] for k in range(K)]
        ax.boxplot(data, labels=[str(k) for k in range(K)], showfliers=False)
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Dwell time in encounters")
        ax.set_title("Dwell-time distribution per cluster")
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        means = [np.mean(dwell_times[k]) if len(dwell_times[k]) else 0 for k in range(K)]
        ax.bar(range(K), means)
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Mean dwell time")
        ax.set_title("Mean residence time per latent regime")
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    print(f"  saved: {pdf_path}")
    return {
        "transition_counts": Tmat,
        "transition_probabilities": P,
        "dwell_summary": dwell_summary,
    }

def analysis_jump_persistence(trajectories, output_dir, max_lag=8,
                              n_shuffle=20, ci_alpha=0.95, seed=0):
    """
    Persistence of encounter-induced latent state changes.

    Additions vs. the previous version:
      (1) Bootstrap CI bands around both mean curves           → uncertainty.
      (2) Shuffle baseline: per-patient temporal permutation   → null model.
      (3) Median-step reference line on the histogram          → visual scale.

    The shuffle baseline answers the key reviewer question:
       "Is the persistence real event-driven structure,
        or just trajectory geometry?"
    Shuffling encounter order *within each patient* destroys temporal
    structure while preserving the set of latent positions per patient.
    If the gap between large- and small-jump curves collapses under
    shuffling, the persistence effect is genuinely temporal.
    """
    banner("ANALYSIS J · ENCOUNTER JUMP PERSISTENCE")

    rng = np.random.default_rng(seed)

    def _compute_curves(trajs):
        all_steps_local = []
        records_local = []
        for pi, traj in enumerate(trajs):
            if traj.shape[0] < max_lag + 2:
                continue
            dz = np.diff(traj, axis=0)
            step_norms = np.linalg.norm(dz, axis=1)
            for t, step in enumerate(step_norms):
                all_steps_local.append(step)
                records_local.append((pi, t, step))
        all_steps_local = np.array(all_steps_local)

        if len(all_steps_local) == 0:
            return None

        q90_local = np.percentile(all_steps_local, 90)
        med_local = np.percentile(all_steps_local, 50)

        big, small = [], []
        for pi, t, step in records_local:
            traj = trajs[pi]
            if t + max_lag + 1 >= traj.shape[0]:
                continue
            z_before = traj[t]
            fut = [np.linalg.norm(traj[t + lag] - z_before)
                   for lag in range(1, max_lag + 1)]
            if step >= q90_local:
                big.append(fut)
            elif step <= med_local:
                small.append(fut)
        return (np.array(big), np.array(small), all_steps_local,
                q90_local, med_local)

    result = _compute_curves(trajectories)
    if result is None:
        print("  no usable trajectories; skipping")
        return None
    curves_big, curves_small, all_steps, q90, med_step = result
    q75 = np.percentile(all_steps, 75)

    mean_big = curves_big.mean(axis=0)
    mean_small = curves_small.mean(axis=0)

    print(f"  total transition steps: {len(all_steps)}")
    print(f"  step norm median:       {med_step:.4f}")
    print(f"  step norm q75:          {q75:.4f}")
    print(f"  step norm q90:          {q90:.4f}")
    print(f"  large jumps used:       {curves_big.shape[0]}")
    print(f"  small jumps used:       {curves_small.shape[0]}")

    def _bootstrap_ci(curves, n_boot=500, alpha=ci_alpha):
        n = curves.shape[0]
        if n == 0:
            return None, None
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = curves[idx].mean(axis=1)
        lo = np.percentile(boot_means, (1 - alpha) / 2 * 100, axis=0)
        hi = np.percentile(boot_means, (1 + alpha) / 2 * 100, axis=0)
        return lo, hi

    big_lo, big_hi = _bootstrap_ci(curves_big)
    small_lo, small_hi = _bootstrap_ci(curves_small)

    print(f"\n  running shuffle baseline (n_shuffle={n_shuffle}) …")
    shuf_big_curves = []
    shuf_small_curves = []
    for s in range(n_shuffle):
        shuffled = []
        for traj in trajectories:
            T = traj.shape[0]
            perm = rng.permutation(T)
            shuffled.append(traj[perm])
        sres = _compute_curves(shuffled)
        if sres is None:
            continue
        sb, ss, *_ = sres
        if sb.shape[0] > 0:
            shuf_big_curves.append(sb.mean(axis=0))
        if ss.shape[0] > 0:
            shuf_small_curves.append(ss.mean(axis=0))
    shuf_big_curves = np.array(shuf_big_curves)
    shuf_small_curves = np.array(shuf_small_curves)
    shuf_big_mean = shuf_big_curves.mean(axis=0) if len(shuf_big_curves) else None
    shuf_small_mean = shuf_small_curves.mean(axis=0) if len(shuf_small_curves) else None

    print("\n  mean future distance from pre-jump state:")
    for lag in range(1, max_lag + 1):
        line = (f"  lag={lag:2d}  "
                f"large={mean_big[lag-1]:.3f}  "
                f"small={mean_small[lag-1]:.3f}  "
                f"ratio={mean_big[lag-1] / max(mean_small[lag-1], 1e-8):.3f}")
        if shuf_big_mean is not None and shuf_small_mean is not None:
            line += (f"  | shuf_large={shuf_big_mean[lag-1]:.3f}  "
                     f"shuf_small={shuf_small_mean[lag-1]:.3f}")
        print(line)

    real_gap = mean_big - mean_small
    if shuf_big_curves.shape[0] > 0 and shuf_small_curves.shape[0] > 0:
        shuf_gaps = shuf_big_curves - shuf_small_curves
        shuf_gap_mean = shuf_gaps.mean(axis=0)
        shuf_gap_lo = np.percentile(shuf_gaps, 2.5, axis=0)
        shuf_gap_hi = np.percentile(shuf_gaps, 97.5, axis=0)
        print("\n  gap (large - small) at each lag — real vs. shuffle 95% CI:")
        for lag in range(1, max_lag + 1):
            outside = (real_gap[lag-1] < shuf_gap_lo[lag-1]
                       or real_gap[lag-1] > shuf_gap_hi[lag-1])
            mark = "  *" if outside else "   "
            print(f"  lag={lag:2d}  real={real_gap[lag-1]:+.3f}  "
                  f"shuffle 95% CI=[{shuf_gap_lo[lag-1]:+.3f}, "
                  f"{shuf_gap_hi[lag-1]:+.3f}]{mark}")
    else:
        shuf_gap_mean = shuf_gap_lo = shuf_gap_hi = None

    pdf_path = os.path.join(output_dir, "J_jump_persistence.pdf")
    xs = np.arange(1, max_lag + 1)
    with PdfPages(pdf_path) as pdf:

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(all_steps, bins=60, alpha=0.85, color="#3b6863")
        ax.axvline(med_step, linestyle="-", color="black", alpha=0.7,
                   label=f"median = {med_step:.2f}")
        ax.axvline(q75, linestyle="--", color="grey",
                   label=f"q75 = {q75:.2f}")
        ax.axvline(q90, linestyle=":", color="#b9522e",
                   label=f"q90 = {q90:.2f}  (large-jump threshold)")
        ax.set_xlabel(r"$\|z_{t+1} - z_t\|$")
        ax.set_ylabel("count")
        ax.set_title("Distribution of encounter jump sizes")
        ax.legend()
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(xs, mean_big, "o-", color="#b9522e",
                label=f"large jumps (top 10%, n={curves_big.shape[0]})")
        if big_lo is not None:
            ax.fill_between(xs, big_lo, big_hi, color="#b9522e", alpha=0.18)
        ax.plot(xs, mean_small, "o-", color="#3b6863",
                label=f"small jumps (bottom 50%, n={curves_small.shape[0]})")
        if small_lo is not None:
            ax.fill_between(xs, small_lo, small_hi, color="#3b6863", alpha=0.18)
        if shuf_big_mean is not None:
            ax.plot(xs, shuf_big_mean, "--", color="grey", linewidth=1.1,
                    alpha=0.85,
                    label=f"shuffle null (large), n_perm={n_shuffle}")
        if shuf_small_mean is not None:
            ax.plot(xs, shuf_small_mean, ":", color="grey", linewidth=1.1,
                    alpha=0.85,
                    label="shuffle null (small)")
        ax.axhline(med_step, color="black", linewidth=0.6, alpha=0.5,
                   linestyle="-.")
        ax.text(max_lag, med_step, "  median step",
                fontsize=8, color="black", alpha=0.7,
                va="center", ha="left")
        ax.set_xlabel("Lag after encounter transition")
        ax.set_ylabel(r"$\|z_{t+k} - z_t\|$")
        ax.set_title("Persistence of encounter-induced state changes\n"
                     "(shaded bands: 95% bootstrap CI)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(xs, real_gap, "o-", color="#1c2230",
                label="observed gap (large − small)")
        if shuf_gap_mean is not None:
            ax.plot(xs, shuf_gap_mean, "--", color="grey",
                    label="shuffle null gap")
            ax.fill_between(xs, shuf_gap_lo, shuf_gap_hi,
                            color="grey", alpha=0.25,
                            label="shuffle null 95% CI")
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_xlabel("Lag after encounter transition")
        ax.set_ylabel("Gap in mean future distance")
        ax.set_title("Event-driven persistence vs. trajectory-geometry null")
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)

    print(f"\n  saved: {pdf_path}")

    return {
        "median_step": float(med_step),
        "q75_step": float(q75),
        "q90_step": float(q90),
        "large_jump_curve": mean_big.tolist(),
        "small_jump_curve": mean_small.tolist(),
        "large_jump_ci_lo": big_lo.tolist() if big_lo is not None else None,
        "large_jump_ci_hi": big_hi.tolist() if big_hi is not None else None,
        "small_jump_ci_lo": small_lo.tolist() if small_lo is not None else None,
        "small_jump_ci_hi": small_hi.tolist() if small_hi is not None else None,
        "shuffle_large_curve": shuf_big_mean.tolist() if shuf_big_mean is not None else None,
        "shuffle_small_curve": shuf_small_mean.tolist() if shuf_small_mean is not None else None,
        "shuffle_gap_ci_lo": shuf_gap_lo.tolist() if shuf_gap_lo is not None else None,
        "shuffle_gap_ci_hi": shuf_gap_hi.tolist() if shuf_gap_hi is not None else None,
    }

def analysis_token_context_examples(token_data, output_dir, top_n=20):
    banner("ANALYSIS K · TOKEN CONTEXT EXAMPLES")

    if token_data is None:
        print("  no token data available; skipping")
        return None

    embs = token_data["embeddings"]
    codes = np.array(token_data["codes"])

    unique, counts = np.unique(codes, return_counts=True)

    rows = []

    for c, freq in zip(unique, counts):
        idx = codes == c
        if idx.sum() < 2:
            continue

        E = embs[idx]
        mu = E.mean(axis=0)
        spread = float(np.linalg.norm(E - mu, axis=1).mean())

        rows.append({
            "code": str(c),
            "freq": int(freq),
            "spread": spread,
            "log_freq": float(np.log(freq)),
        })

    rows = sorted(rows, key=lambda x: x["spread"], reverse=True)

    print("\n  Most context-dependent tokens:")
    for r in rows[:top_n]:
        print(f"  {r['code']:15s} freq={r['freq']:6d} spread={r['spread']:.4f}")

    print("\n  Most semantically precise frequent tokens:")
    frequent = [r for r in rows if r["freq"] >= 20]
    precise = sorted(frequent, key=lambda x: x["spread"])

    for r in precise[:top_n]:
        print(f"  {r['code']:15s} freq={r['freq']:6d} spread={r['spread']:.4f}")

    spreads = np.array([r["spread"] for r in rows])
    freqs = np.array([r["freq"] for r in rows])
    log_freq = np.log(freqs)

    rho = float(np.corrcoef(log_freq, spreads)[0, 1]) if spreads.std() > 0 else np.nan

    print(f"\n  Pearson corr(log frequency, spread): {rho:+.4f}")

    pdf_path = os.path.join(output_dir, "K_token_context_examples.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(log_freq, spreads, s=12, alpha=0.5)
        ax.set_xlabel("log token frequency")
        ax.set_ylabel("context spread")
        ax.set_title(f"Token frequency vs context-dependence, r={rho:+.3f}")
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        top_context = rows[:top_n]
        fig, ax = plt.subplots(figsize=(9, 5))
        labels = [r["code"] for r in reversed(top_context)]
        values = [r["spread"] for r in reversed(top_context)]
        ax.barh(labels, values)
        ax.set_xlabel("context spread")
        ax.set_title("Most context-dependent tokens")
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        top_precise = precise[:top_n]
        fig, ax = plt.subplots(figsize=(9, 5))
        labels = [r["code"] for r in reversed(top_precise)]
        values = [r["spread"] for r in reversed(top_precise)]
        ax.barh(labels, values)
        ax.set_xlabel("context spread")
        ax.set_title("Most semantically precise frequent tokens")
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    print(f"  saved: {pdf_path}")

    return {
        "freq_spread_corr": rho,
        "most_context_dependent": rows[:top_n],
        "most_precise_frequent": precise[:top_n],
    }

def plot_energy_flow_field(
    Z2,
    trajectories,
    starts,
    output_dir,
    cfg,
    pdf,
):
    """
    Combined free-energy landscape + drift flow field.

    Shows:
      - free-energy basins      (background contours)
      - dominant flow dynamics  (streamlines)
      - attractor centers
      - metastable basins

    Much more informative than separate plots.
    """

    from sklearn.cluster import KMeans
    from scipy.ndimage import minimum_filter

    xmin, xmax = np.percentile(Z2[:, 0], [1, 99])
    ymin, ymax = np.percentile(Z2[:, 1], [1, 99])

    nbin = 30

    xb = np.linspace(xmin, xmax, nbin + 1)
    yb = np.linspace(ymin, ymax, nbin + 1)

    Xc, Yc = np.meshgrid(
        (xb[:-1] + xb[1:]) / 2,
        (yb[:-1] + yb[1:]) / 2
    )

    U = np.zeros((nbin, nbin))
    V = np.zeros((nbin, nbin))
    N = np.zeros((nbin, nbin))

    for i, traj in enumerate(trajectories):

        if traj.shape[0] < 2:
            continue

        s = starts[i]
        z = Z2[s:s + traj.shape[0]]

        dz = np.diff(z, axis=0)

        for (x, y), (du, dv) in zip(z[:-1], dz):

            ix = np.clip(np.searchsorted(xb, x) - 1, 0, nbin - 1)
            iy = np.clip(np.searchsorted(yb, y) - 1, 0, nbin - 1)

            U[iy, ix] += du
            V[iy, ix] += dv
            N[iy, ix] += 1

    mask = N > 5

    U = U / np.maximum(N, 1)
    V = V / np.maximum(N, 1)

    speed = np.sqrt(U ** 2 + V ** 2)

    nh = 60

    H, hx, hy = np.histogram2d(
        Z2[:, 0],
        Z2[:, 1],
        bins=nh,
        range=[[xmin, xmax], [ymin, ymax]],
    )

    P = H / np.maximum(H.sum(), 1)

    F = -np.log(P + 1e-6)
    F = F - F.min()

    F_plot = np.clip(F, 0, 12)

    fmin = minimum_filter(F, size=11)

    minima_mask = (
        (F == fmin) &
        (F < 2.5)
    )

    miny, minx = np.where(minima_mask)

    km = KMeans(
        n_clusters=cfg["n_attractors"],
        n_init=10,
        random_state=0
    ).fit(Z2)

    centers = km.cluster_centers_

    fig, ax = plt.subplots(figsize=(9, 7))

    Hx = (hx[:-1] + hx[1:]) / 2
    Hy = (hy[:-1] + hy[1:]) / 2

    Xg, Yg = np.meshgrid(Hx, Hy, indexing="ij")

    cf = ax.contourf(
        Xg,
        Yg,
        F_plot,
        levels=25,
        cmap="viridis_r",
        alpha=0.92,
    )

    ax.contour(
        Xg,
        Yg,
        F_plot,
        levels=12,
        colors="white",
        linewidths=0.35,
        alpha=0.25,
    )

    strm = ax.streamplot(
        Xc,
        Yc,
        U,
        V,
        color=speed,
        cmap="plasma",
        density=1.3,
        linewidth=1.1,
        arrowsize=1.0,
    )


    for k, (cx, cy) in enumerate(centers):

        ax.scatter(
            cx,
            cy,
            marker="X",
            s=220,
            color="white",
            edgecolors="black",
            linewidths=1.5,
            zorder=12,
        )

        ax.text(
            cx,
            cy,
            str(k),
            fontsize=10,
            weight="bold",
            ha="center",
            va="center",
            color="black",
            zorder=13,
        )

    cbar1 = plt.colorbar(cf, ax=ax, shrink=0.82)
    cbar1.set_label("Free energy  F(z) = -log p(z)")

    cbar2 = fig.colorbar(
        strm.lines,
        ax=ax,
        orientation="horizontal",
        pad=0.12,
        fraction=0.06,
    )

    cbar2.set_label("Flow speed  |⟨Δz⟩|")

    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")

    ax.set_title(
        "Latent clinical state landscape:\n"
        "free-energy basins + encounter-driven flow dynamics"
    )

    plt.tight_layout()

    pdf.savefig(fig)
    plt.close(fig)

def main():
    cfg = CONFIG
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    tee = Tee(os.path.join(out_dir, "results_summary.txt"))
    sys.stdout = tee

    banner("DYNAMICS OF SEMANTIC PATIENT NETWORKS", char="#")
    print("  An analysis of the medical code vocabulary as a dynamical system")
    print(f"  output → {os.path.abspath(out_dir)}")

    results = {}
    try:
        model, dataset, device, mcfg = load_model_and_data(cfg)
        results["latent_dim"] = mcfg["latent_dim"]

        trajectories, patient_ids, token_data = extract_per_encounter_embeddings(
            model, dataset, device, cfg)
        results["n_patients"] = len(trajectories)
        if not trajectories:
            print("ERROR: no trajectories extracted.")
            return

        try:
            pca, Z_pca, starts, lengths = analysis_phasespace(
                trajectories, out_dir, cfg)
            results["cum_var_top2"] = float(pca.explained_variance_ratio_[:2].sum())
            results["cum_var_top5"] = float(pca.explained_variance_ratio_[:5].sum())
        except Exception as e:
            print(f"  [A] failed: {e}")
            traceback.print_exc()

        try:
            analysis_driftfield(trajectories, pca, Z_pca, out_dir)
        except Exception as e:
            print(f"  [B] failed: {e}")
            traceback.print_exc()

        try:
            results["eigenstructure"] = analysis_eigenstructure(trajectories, out_dir)
        except Exception as e:
            print(f"  [C] failed: {e}")
            traceback.print_exc()

        try:
            results["autocorr"] = analysis_autocorrelation(trajectories, out_dir)
        except Exception as e:
            print(f"  [D] failed: {e}")
            traceback.print_exc()

        try:
            results["attractors"] = analysis_attractors(trajectories, out_dir, cfg)
        except Exception as e:
            print(f"  [E] failed: {e}")
            traceback.print_exc()

        try:
            robust = analysis_attractors_robust(trajectories, out_dir, cfg)
            results["attractors_robust"] = robust["summary"]
            results["_robust_labels"] = robust["labels"]
        except Exception as e:
            print(f"  [E2] failed: {e}")
            traceback.print_exc()

        try:
            if "_robust_labels" in results:
                results["transition_dwell"] = analysis_transition_dwell(
                    trajectories,
                    results["_robust_labels"],
                    out_dir,
                )
        except Exception as e:
            print(f"  [I] failed: {e}")
            traceback.print_exc()

        try:
            results["jump_persistence"] = analysis_jump_persistence(
                trajectories,
                out_dir,
                max_lag=8,
            )
        except Exception as e:
            print(f"  [J] failed: {e}")
            traceback.print_exc()

        try:
            results["lyapunov"] = analysis_lyapunov(trajectories, out_dir, cfg)
        except Exception as e:
            print(f"  [F] failed: {e}")
            traceback.print_exc()

        try:
            results["tokens"] = analysis_token_geometry(token_data, out_dir)
        except Exception as e:
            print(f"  [G] failed: {e}")
            traceback.print_exc()

        try:
            results["token_context_examples"] = analysis_token_context_examples(
                token_data,
                out_dir,
                top_n=20,
            )
        except Exception as e:
            print(f"  [K] failed: {e}")
            traceback.print_exc()

        try:
            results["critical"] = analysis_critical_sweep(
                model, dataset, device, cfg, out_dir)
        except Exception as e:
            print(f"  [H] failed: {e}")
            traceback.print_exc()

        try:
            results["phase_diagrams"] = analysis_phase_diagrams(
                trajectories, out_dir, cfg)
        except Exception as e:
            print(f"  [I] failed: {e}")
            traceback.print_exc()

        print_final_summary(results)

    finally:
        sys.stdout = tee.stdout
        tee.close()
        print(f"\nAll output written to: {os.path.abspath(out_dir)}")
        print(f"  PDFs:           A_*.pdf .. I_*.pdf")
        print(f"  Text summary:   results_summary.txt")


if __name__ == "__main__":
    main()