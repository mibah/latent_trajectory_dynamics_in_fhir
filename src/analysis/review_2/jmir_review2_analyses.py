"""Code for the review (JMIR AI, review round 2)."""

import os
import sys
import json
import gzip
import copy
import time
import pickle
import random
import hashlib
import tempfile
import warnings
import traceback
import contextlib
import importlib.util
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ANALYSIS_DIR = HERE.parent


CONFIG = {
    "analysis_dir": str(ANALYSIS_DIR),
    "output_dir": str(HERE / "output"),
    "cache_dir": str(HERE / "output" / "cache"),
    "force_reextract": False,

    "raw_json_dir": None,
    "max_patients": None,

    "untrained_seeds": [0, 1, 2, 3, 4],
    "untrained_method": "reset_parameters",
    "verify_untrained_equivalence": True,

    "source_override": {},

    "max_lag": 8,
    "n_boot": 1000,
    "n_boot_attribution_untrained": 200,
    "n_boot_attribution_models": 1000,
    "n_boot_attribution_subsets": 500,
    "n_boot_paired": 500,
    "n_within_shuffles": 200,
    "n_within_shuffles_lyapunov": 20,
    "n_perm_prototypes": 1000,
    "min_transition_count": 50,
    "run_mixed_models": True,
    "seed": 20261123,

    "era_edges": [1900, 2005, 2010, 2015, 2020, 2100],
    "n_gap_strata": 5,

    "train_quantile": 0.8,

    "aw6_beta_eval": 0.005,
    "aw6_lambda_feat": 5.0,
    "aw6_topk": 10,
    "aw6_max_patients": None,

    "aw7_sample_size": 50,
    "aw8_age_threshold": 18,

    "exclude_minors": True,
    "min_age_years": 18,

    "component_feature_cache": None,

    "run": {
        "R": True, "AW1": True, "AW2": True, "AW3": True, "AW4": True,
        "AW5": True, "AW6": True, "AW7": True, "AW8": True, "P": True, "P2": False, "PU": False, "C": True,
    },
}

ORIGINAL_FILES = {
    "rrv": "reviewer_response_validation_analysis.py",
    "pipe": "dynamics_of_semantic_patient_networks_extended_ci.py",
    "ctx": "dynamics_context_conditioned_transition_analysis_09jul.py",
    "rr1": "reviewer_response_analyses.py",
    "rr2": "dynamics_reviewer_response_analyses_2.py",
    "meta": "dynamics_metastability_controls_09jul.py",
    "oa": "meta_review_control_oa.py",
}
OPTIONAL_FILES = {
    "t1": "calculate_jmir_cohort_table1.py",
    "fix": "meta_review_controll_fix.py",
    "cc": "recurrent_and_nongraph_ablation_controls.py",
}

MANUSCRIPT = {
    "n_patients": 2997, "n_states": 51702, "n_transitions": 48705,
    "rho_jaccard": 0.2798, "rho_retained": -0.2895, "rho_new": 0.1620,
    "beta_jaccard": 0.229, "logor_jaccard": 0.105,
    "large_n_codes_target": 4.362, "small_n_codes_target": 4.896,
    "large_n_proc_target": 1.463, "small_n_proc_target": 1.652,
    "large_n_diag_target": 1.899, "small_n_diag_target": 2.244,
    "large_documentation_delta": 0.031, "small_documentation_delta": 0.118,
    "large_code_jaccard_distance": 0.630, "small_code_jaccard_distance": 0.560,
    "p_change_large": 0.305, "p_change_small": 0.309, "or_change": 0.99,
    "matched_latent_step": 0.543, "matched_future_disp_lag": -0.810,
    "proto_norm_AMB→PRENC": 1.037, "proto_norm_EMER→AMB": 0.994, "proto_norm_AMB→IMP": 0.440,
    "proto_align_AMB→PRENC": 0.066, "proto_align_EMER→AMB": 0.065, "proto_align_AMB→IMP": 0.021,
    "persistence_d": 0.435, "cos_large": -0.614, "cos_small": -0.280, "cos_p_value": 0.005,
    "lyapunov": 0.10,
    "intrinsic_dim": 8.0, "silhouette": 0.368,
    "untrained_intrinsic_dim": 11.0, "untrained_silhouette": 0.450, "untrained_silhouette_sd": 0.020,
    "dwell_k5_untrained": 2.346,
    "ctrl_heldout_patients": 599, "ctrl_heldout_transitions": 9390,
    "E1_rho_jaccard": 0.007, "E1_persistence_d": 0.232, "E1_direction_difference": -0.319,
    "added_OPS_5_89_large": 0.261, "added_OPS_5_89_rest": 0.066,
    "added_OPS_5_90_large": 0.192, "added_OPS_5_90_rest": 0.042,
    "cumvar2": 0.389, "cumvar5": 0.563, "cumvar10": 0.668, "D_eff": 9.92, "n90": 68,
    "n_minima": 9, "mean_speed": 1.47, "max_speed": 7.32, "dwell_k5": 2.156,
    "n_unique_tokens": 948, "mean_encounter_entropy": 1.941,
    "age_mean": 66.2, "age_sd": 16.6, "n_male": 1572, "n_female": 1425,
    "graph_nodes": 253262, "graph_edges": 201607, "encounter_nodes": 52905,
}

TOLERANCE = {
    "n_patients": 0, "n_states": 0, "n_transitions": 0,
    "rho_jaccard": 6e-4, "rho_retained": 6e-4, "rho_new": 6e-4,
    "beta_jaccard": 1.5e-3, "logor_jaccard": 1.5e-3,
    "or_change": 6e-3, "lyapunov": 5.1e-3, "intrinsic_dim": 0, "silhouette": 1.5e-3,
    "cos_p_value": 5e-4,
    "cumvar2": 6e-4, "cumvar5": 6e-4, "cumvar10": 6e-4, "D_eff": 6e-3, "n90": 0,
    "n_minima": 0, "mean_speed": 6e-3, "max_speed": 6e-3, "dwell_k5": 6e-4,
    "n_unique_tokens": 0, "mean_encounter_entropy": 6e-4, "age_mean": 0.06, "age_sd": 0.06,
    "n_male": 0, "n_female": 0, "graph_nodes": 0, "graph_edges": 0, "encounter_nodes": 0,
}
DEFAULT_TOL = 1.5e-3

FAMILIES = {
    "spearman": {"anchors": ["rho_jaccard", "rho_retained", "rho_new"],
                 "sources": ["rrv/rrv", "rrv/ctx", "pipe/ctx"], "default": "rrv/rrv"},
    "attribution": {"anchors": ["beta_jaccard", "logor_jaccard"],
                    "sources": ["rrv/ctx", "pipe/ctx"], "default": "pipe/ctx"},
    "density": {"anchors": ["large_n_codes_target", "small_n_codes_target",
                            "large_code_jaccard_distance", "small_code_jaccard_distance"],
                "sources": ["rrv/ctx", "pipe/ctx"], "default": "pipe/ctx"},
    "class_change": {"anchors": ["p_change_large", "p_change_small", "or_change"],
                     "sources": ["rrv/rr2", "pipe/rr2"], "default": "pipe/rr2"},
    "matched": {"anchors": ["matched_latent_step", "matched_future_disp_lag"],
                "sources": ["rrv/ctx", "pipe/ctx"], "default": "pipe/ctx"},
    "prototypes": {"anchors": ["proto_norm_AMB→PRENC", "proto_norm_EMER→AMB", "proto_norm_AMB→IMP"],
                   "sources": ["rrv/ctx", "pipe/ctx"], "default": "pipe/ctx"},
    "persistence": {"anchors": ["persistence_d"],
                    "sources": ["rrv/pp", "pipe/pp", "rrv/global", "pipe/global"],
                    "default": "pipe/pp"},
    "direction": {"anchors": ["cos_large", "cos_small"],
                  "sources": ["rrv/w2pp", "pipe/w2pp", "rrv/consec_pp", "pipe/consec_pp",
                              "rrv/consec_global", "pipe/consec_global"],
                  "default": "pipe/w2pp"},
    "lyapunov": {"anchors": ["lyapunov"],
                 "sources": ["rrv/pipe_rosenstein", "pipe/pipe_rosenstein",
                             "rrv/oa_rosenstein", "pipe/oa_rosenstein",
                             "rrv/logratio", "pipe/logratio"],
                 "default": "pipe/pipe_rosenstein"},
    "enrichment": {"anchors": ["added_OPS_5_89_large", "added_OPS_5_89_rest",
                               "added_OPS_5_90_large", "added_OPS_5_90_rest"],
                   "sources": ["rrv/rrv"], "default": "rrv/rrv"},
    "geometry": {"anchors": ["intrinsic_dim", "silhouette"],
                 "sources": ["rrv/rr1_core", "pipe/rr1_core"], "default": "pipe/rr1_core"},
}
P_FAMILIES = {
    "phasespace": ["cumvar2", "cumvar5", "cumvar10", "D_eff", "n90"],
    "phasediag": ["n_minima", "mean_speed", "max_speed"],
    "dwell": ["dwell_k5"],
}

TEMPORAL_KEYS = {
    "pp": ("pp_D_big", "pp_D_small", "pp_d"),
    "global": ("g_D_big", "g_D_small", "g_d"),
    "w2pp": ("w2_cos_big", "w2_cos_small", "w2_diff"),
    "consec_pp": ("ppc_cos_big", "ppc_cos_small", "ppc_diff"),
    "consec_global": ("gc_cos_big", "gc_cos_small", "gc_diff"),
}

W5_BASE_PREDICTORS = [
    "code_jaccard_distance", "n_new_codes", "n_new_icd", "n_new_ops",
    "n_dropped_codes", "n_retained_codes", "class_change", "n_codes_prev",
    "n_codes_target", "documentation_delta", "n_proc_target", "n_diag_target",
    "log_time_gap_days", "t",
]
DENSITY_VARS = ["n_codes_target", "n_codes_prev", "documentation_delta", "n_proc_target",
                "n_diag_target", "code_jaccard_distance", "class_change"]


class Tee:
    """NEW: duplicate console output into the run log."""
    def __init__(self, path):
        self.file = open(path, "a", encoding="utf-8")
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
    print("\n" + char * 86 + f"\n  [NEW · review 2]  {title}\n" + char * 86, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, (pd.DataFrame,)):
        return to_builtin(obj.to_dict(orient="records"))
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def cache_save(path, obj):
    with gzip.open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def cache_load(path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def load_original(key, analysis_dir):
    """NEW: import one original script read-only (file is never written)."""
    path = Path(analysis_dir) / ORIGINAL_FILES[key]
    if not path.is_file():
        raise FileNotFoundError(
            f"Original script not found: {path}. review_2/ must sit inside the "
            f"folder that contains the original analysis scripts.")
    spec = importlib.util.spec_from_file_location(f"orig_{key}", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, str(path)


def load_original_any(fname, analysis_dir, modname):
    """NEW: import an optional original script read-only (blocks P, C)."""
    path = Path(analysis_dir) / fname
    if not path.is_file():
        raise FileNotFoundError(f"Original script not found: {path}")
    spec = importlib.util.spec_from_file_location(modname, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod, str(path)


def spearman(x, y):
    from scipy.stats import spearmanr
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return np.nan
    return float(spearmanr(x[m], y[m])[0])


def weighted_pearson(x, y, w):
    w = np.asarray(w, float) / np.sum(w)
    mx, my = np.sum(w * x), np.sum(w * y)
    cov = np.sum(w * (x - mx) * (y - my))
    vx, vy = np.sum(w * (x - mx) ** 2), np.sum(w * (y - my) ** 2)
    if vx <= 0 or vy <= 0:
        return np.nan
    return float(cov / np.sqrt(vx * vy))


def weighted_spearman(x, y, w):
    """NEW: patient-balanced Spearman = weighted Pearson of (unweighted) ranks."""
    from scipy.stats import rankdata
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
    if m.sum() < 3:
        return np.nan
    return weighted_pearson(rankdata(x[m]), rankdata(y[m]), w[m])


def balanced_weights(groups):
    """NEW: weight 1/n_i so that every patient contributes total weight 1."""
    groups = np.asarray(groups)
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / counts[inv]


class ClusterIndex:
    """NEW: row indices grouped by patient, for patient-level resampling."""
    def __init__(self, groups):
        groups = np.asarray([str(g) for g in groups])
        self.keys, inv = np.unique(groups, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        counts = np.bincount(inv, minlength=len(self.keys))
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.rows = [order[s:s + c] for s, c in zip(starts, counts)]
        self.n = len(self.keys)

    def sample(self, rng):
        pick = rng.integers(0, self.n, size=self.n)
        return np.concatenate([self.rows[p] for p in pick])


def cluster_bootstrap(groups, stat_fn, n_boot, seed):
    """
    NEW (AW4): patient-level (cluster) bootstrap. Patients are resampled with
    replacement; all transitions of a sampled patient enter together.
    stat_fn(idx) -> scalar or 1-D array. Returns (estimate, lo, hi, boot).
    """
    ci = ClusterIndex(groups)
    rng = np.random.default_rng(seed)
    est = np.atleast_1d(np.asarray(stat_fn(np.arange(len(groups))), float))
    boots = np.full((n_boot, est.size), np.nan)
    for b in range(n_boot):
        try:
            boots[b] = np.atleast_1d(np.asarray(stat_fn(ci.sample(rng)), float))
        except Exception:
            pass
    lo = np.nanpercentile(boots, 2.5, axis=0)
    hi = np.nanpercentile(boots, 97.5, axis=0)
    if est.size == 1:
        return float(est[0]), float(lo[0]), float(hi[0]), boots[:, 0]
    return est, lo, hi, boots


def fmt(v, d=3):
    try:
        if v is None or not np.isfinite(float(v)):
            return "NA"
        return f"{float(v):+.{d}f}"
    except Exception:
        return str(v)


def fmt_p(v):
    try:
        v = float(v)
        return "NA" if not np.isfinite(v) else (f"{v:.3f}" if v >= 0.001 else f"{v:.1e}")
    except Exception:
        return str(v)


def fmt_ci(est, lo, hi, d=3):
    return f"{fmt(est, d)} [{fmt(lo, d)}, {fmt(hi, d)}]"


def z_against(value, ref_values):
    ref = np.asarray([r for r in ref_values if r is not None and np.isfinite(r)], float)
    if ref.size < 2:
        return np.nan, np.nan, np.nan
    m, s = float(ref.mean()), float(ref.std())
    return m, s, (value - m) / (s + 1e-9)


def empirical_p_two_sided(obs, null):
    """Same two-sided rule as rr2.analysis_w2_directional."""
    null = np.asarray([v for v in null if np.isfinite(v)], float)
    if null.size == 0 or not np.isfinite(obs):
        return np.nan
    c = null.mean()
    return float((np.sum(np.abs(null - c) >= abs(obs - c)) + 1) / (null.size + 1))


def within_patient_shuffle(trajectories, rng):
    """Same operation as rr2 W1/W2: permute the rows of each trajectory."""
    return [t[rng.permutation(t.shape[0])] for t in trajectories]


def temporal_table(trajectories, keys, max_lag=8):
    """
    NEW (AW2/AW4/AW5). One row per consecutive transition with every field
    needed to evaluate the persistence / direction definitions that exist in
    the original code:

      pp      rr2.analysis_w1_persistence: per-patient thresholds (q90 / median
              of the patient's own steps), patients with T >= max_lag+2,
              t < len(steps)-max_lag, D = ||z_{t+lag} - z_t||, Cohen d with
              pooled population variance.
      w2pp    rr2.analysis_w2_directional: cos(dz_t, z_{t+lag} - z_{t+1}),
              same conditioning, pairs with denominator < 1e-9 dropped.
      consec_pp     cos(v_t, v_{t+1}) (manuscript formula), pp conditioning.
      global / consec_global   meta_review_control_oa.metrics_from_blocks:
              global q90 / q50 thresholds (small strictly < q50),
              persistence ||z_{t+lag}-z_t||, Cohen d with ddof=1.

    Equivalence with the original functions is asserted in block R.
    """
    out = defaultdict(list)
    for traj, key in zip(trajectories, keys):
        Z = np.asarray(traj)
        T = Z.shape[0]
        if T < 2:
            continue
        dz = np.diff(Z, axis=0)
        steps = np.linalg.norm(dz, axis=1)
        n = steps.shape[0]
        t = np.arange(n)

        D = np.full(n, np.nan)
        m = t + max_lag < T
        if m.any():
            D[m] = np.linalg.norm(Z[t[m] + max_lag] - Z[t[m]], axis=1)

        cos_consec = np.full(n, np.nan)
        if n >= 2:
            a, b = dz[:-1], dz[1:]
            den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            ok = den > 1e-12
            vals = np.full(n - 1, np.nan)
            vals[ok] = np.sum(a[ok] * b[ok], axis=1) / den[ok]
            cos_consec[:n - 1] = vals

        cos_w2 = np.full(n, np.nan)
        if m.any():
            net = Z[t[m] + max_lag] - Z[t[m] + 1]
            den = np.linalg.norm(dz[m], axis=1) * np.linalg.norm(net, axis=1)
            vals = np.full(den.shape[0], np.nan)
            ok = den >= 1e-9
            vals[ok] = np.sum(dz[m][ok] * net[ok], axis=1) / den[ok]
            cos_w2[m] = vals

        elig = np.zeros(n, bool)
        big = np.zeros(n, bool)
        small = np.zeros(n, bool)
        if T >= max_lag + 2:
            elig = t < (n - max_lag)
            q90 = np.percentile(steps, 90)
            med = np.percentile(steps, 50)
            big = elig & (steps >= q90)
            small = elig & ~big & (steps <= med)

        out["key"].extend([str(key)] * n)
        out["t"].append(t)
        out["T"].append(np.full(n, T))
        out["step"].append(steps)
        out["D"].append(D)
        out["cos_consec"].append(cos_consec)
        out["cos_w2"].append(cos_w2)
        out["pp_elig"].append(elig)
        out["pp_big"].append(big)
        out["pp_small"].append(small)

    tab = {"key": np.asarray(out["key"])}
    for k in ["t", "T", "step", "D", "cos_consec", "cos_w2", "pp_elig", "pp_big", "pp_small"]:
        tab[k] = np.concatenate(out[k]) if out[k] else np.array([])
    return tab


def _cohen_d_pop(a, b):
    return (a.mean() - b.mean()) / (np.sqrt((a.var() + b.var()) / 2) + 1e-9)


def _cohen_d_ddof1(a, b):
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pv = ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2)
    return float((a.mean() - b.mean()) / np.sqrt(pv)) if pv > 0 else np.nan


def temporal_metrics(tab, idx=None, weights=None):
    """NEW (AW2/AW4/AW5): every persistence/direction definition at once.
    weights: optional per-row weights (patient-balanced sensitivity)."""
    if idx is None:
        idx = np.arange(tab["step"].shape[0])
    g = {k: v[idx] for k, v in tab.items()}
    w = None if weights is None else np.asarray(weights)[idx]

    def mean(v, mask):
        mm = mask & np.isfinite(v)
        if mm.sum() == 0:
            return np.nan
        if w is None:
            return float(v[mm].mean())
        return float(np.sum(w[mm] * v[mm]) / np.sum(w[mm]))

    res = {}
    big, small = g["pp_big"], g["pp_small"]
    Db, Ds = g["D"][big], g["D"][small]
    res["pp_n_big"], res["pp_n_small"] = int(big.sum()), int(small.sum())
    res["pp_D_big"], res["pp_D_small"] = mean(g["D"], big), mean(g["D"], small)
    res["pp_gap"] = res["pp_D_big"] - res["pp_D_small"]
    res["pp_d"] = float(_cohen_d_pop(Db, Ds)) if (len(Db) and len(Ds) and w is None) else (
        (res["pp_gap"] / (np.sqrt((np.var(Db) + np.var(Ds)) / 2) + 1e-9)) if len(Db) and len(Ds) else np.nan)
    res["w2_cos_big"], res["w2_cos_small"] = mean(g["cos_w2"], big), mean(g["cos_w2"], small)
    res["w2_diff"] = res["w2_cos_big"] - res["w2_cos_small"]
    res["ppc_cos_big"], res["ppc_cos_small"] = mean(g["cos_consec"], big), mean(g["cos_consec"], small)
    res["ppc_diff"] = res["ppc_cos_big"] - res["ppc_cos_small"]

    step = g["step"]
    if step.size:
        ql, qs = np.quantile(step, 0.90), np.quantile(step, 0.50)
        gb, gs = step >= ql, step < qs
        pb = g["D"][gb & np.isfinite(g["D"])]
        ps = g["D"][gs & np.isfinite(g["D"])]
        res["g_D_big"], res["g_D_small"] = mean(g["D"], gb), mean(g["D"], gs)
        res["g_d"] = _cohen_d_ddof1(pb, ps) if w is None else (
            (res["g_D_big"] - res["g_D_small"]) / (np.sqrt((np.var(pb) + np.var(ps)) / 2) + 1e-9))
        res["gc_cos_big"], res["gc_cos_small"] = mean(g["cos_consec"], gb), mean(g["cos_consec"], gs)
        res["gc_diff"] = res["gc_cos_big"] - res["gc_cos_small"]
    return res


def lyapunov_logratio(trajectories, max_tau=8):
    """NEW: same estimator as rr2._core_geometry_stats['lyapunov'] (without the
    PCA/silhouette part, which is not needed here); equality asserted in R."""
    div = []
    for traj in trajectories:
        if traj.shape[0] < max_tau + 2:
            continue
        for t in range(traj.shape[0] - max_tau - 1):
            d0 = np.linalg.norm(traj[t + 1] - traj[t]) + 1e-9
            dT = np.linalg.norm(traj[t + max_tau] - traj[t]) + 1e-9
            div.append(np.log(dT / d0) / max_tau)
    return float(np.mean(div)) if div else 0.0


def prototype_within_patient_test(labels, D, groups, labs, n_perm, seed, align_fn):
    """
    NEW (AW4/AW5): patient-respecting test for transition prototypes. The
    transition-class labels are permuted WITHIN each patient (each patient keeps
    its own update vectors and its own mix of transition classes); the
    prototype norm ||mean dz|| and the mean cosine alignment are recomputed.
    p = (#null >= observed + 1) / (n_perm + 1). The original W6 null draws
    random transition subsets irrespective of patient.
    """
    labels = np.asarray(labels)
    cl = ClusterIndex(groups)
    rng = np.random.default_rng(seed)
    obs, null = {}, {lab: ([], []) for lab in labs}
    for lab in labs:
        ii = np.where(labels == lab)[0]
        pr = D[ii].mean(axis=0)
        obs[lab] = (float(np.linalg.norm(pr)), float(np.nanmean(align_fn(D[ii], pr))))
    for _ in range(n_perm):
        perm = labels.copy()
        for rows_i in cl.rows:
            if len(rows_i) > 1:
                perm[rows_i] = labels[rows_i[rng.permutation(len(rows_i))]]
        for lab in labs:
            ii = np.where(perm == lab)[0]
            if len(ii) == 0:
                continue
            pr = D[ii].mean(axis=0)
            null[lab][0].append(np.linalg.norm(pr))
            null[lab][1].append(np.nanmean(align_fn(D[ii], pr)))
    out = {}
    for lab in labs:
        nn, na = np.asarray(null[lab][0]), np.asarray(null[lab][1])
        out[lab] = {"norm": obs[lab][0], "align": obs[lab][1],
                    "null_norm_mean": float(nn.mean()) if nn.size else np.nan,
                    "p_norm": float((np.sum(nn >= obs[lab][0]) + 1) / (nn.size + 1)) if nn.size else np.nan,
                    "null_align_mean": float(na.mean()) if na.size else np.nan,
                    "p_align": float((np.sum(na >= obs[lab][1]) + 1) / (na.size + 1)) if na.size else np.nan}
    return out


def w5_design(df, extra_numeric=(), extra_frames=None):
    """
    NEW: builds exactly the predictor matrix of ctx.analysis_w5_attribution
    (14 base predictors + top-6 prev/target class dummies, numeric coercion,
    median imputation), optionally extended by extra columns (AW3).
    """
    work = df.copy()
    top_prev = set(work["prev_class"].value_counts().head(6).index)
    top_target = set(work["target_class"].value_counts().head(6).index)
    for c in sorted(top_prev):
        work[f"prev_class={c}"] = (work["prev_class"] == c).astype(int)
    for c in sorted(top_target):
        work[f"target_class={c}"] = (work["target_class"] == c).astype(int)
    cat = [c for c in work.columns if c.startswith("prev_class=") or c.startswith("target_class=")]
    extra = list(extra_numeric)
    if extra_frames is not None:
        for c in extra_frames.columns:
            work[c] = extra_frames[c].values
            extra.append(c)
    predictors = W5_BASE_PREDICTORS + cat + extra
    for c in predictors:
        work[c] = pd.to_numeric(work[c], errors="coerce")
        med = work[c].median(skipna=True)
        work[c] = work[c].fillna(0.0 if not np.isfinite(med) else med)
    return work, predictors


def weighted_std_coefs(work, predictors, y_col, kind, weights, zscore_matrix):
    """NEW (AW4): standardized coefficients with sample weights (patient-
    balanced). Same standardisation and solver settings as
    ctx.patient_block_bootstrap_coefficients.fit_one, plus sample_weight."""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    X = work[predictors].to_numpy(dtype=float)
    X, _, _ = zscore_matrix(X)
    if kind == "linear":
        y = work[y_col].to_numpy(dtype=float)
        y = (y - y.mean()) / (y.std() + 1e-12)
        return LinearRegression().fit(X, y, sample_weight=weights).coef_.astype(float)
    y = work[y_col].to_numpy(dtype=int)
    if len(np.unique(y)) < 2:
        return np.full(len(predictors), np.nan)
    m = LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs")
    m.fit(X, y, sample_weight=weights)
    return m.coef_[0].astype(float)


class Review2:
    """NEW: holds originals, configs, caches and results of review round 2."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.out = Path(cfg["output_dir"])
        self.cache = Path(cfg["cache_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.results = {}
        self.errors = {}
        self.timings = {}
        self.choice = {}
        self.provenance = {"originals": {}, "config": to_builtin(cfg),
                           "started": time.strftime("%Y-%m-%d %H:%M:%S")}

        banner("LOADING ORIGINAL SCRIPTS (read-only)")
        self.m = {}
        for key in ORIGINAL_FILES:
            mod, path = load_original(key, cfg["analysis_dir"])
            self.m[key] = mod
            self.provenance["originals"][key] = {"path": path, "sha256": sha256_file(path)}
            print(f"  {key:5s} {path}\n        sha256={self.provenance['originals'][key]['sha256']}")

        rrv, pipe = self.m["rrv"], self.m["pipe"]
        self.rrv_cfg = rrv.apply_active_model_to_config(copy.deepcopy(rrv.CONFIG))
        self.pipe_cfg = copy.deepcopy(pipe.CONFIG)
        if cfg["max_patients"] is not None:
            self.rrv_cfg["max_patients"] = cfg["max_patients"]
            self.pipe_cfg["max_patients"] = cfg["max_patients"]
        same = all(str(self.rrv_cfg.get(k)) == str(self.pipe_cfg.get(k))
                   for k in ["project_root", "checkpoint_subdir", "model_type"])
        self.same_checkpoint = same
        print(f"\n  rrv  checkpoint: {self.rrv_cfg.get('checkpoint_subdir')} ({self.rrv_cfg.get('model_type')})")
        print(f"  pipe checkpoint: {self.pipe_cfg.get('checkpoint_subdir')} ({self.pipe_cfg.get('model_type')})")
        print(f"  same checkpoint for both original pipelines: {same}")
        self.raw_dir_ctx = cfg["raw_json_dir"] or os.path.join(self.pipe_cfg.get("data_path_fallback", ""), "raw")
        print(f"  raw JSON dir (as W1-W8): {self.raw_dir_ctx}")

        self._bundles = {}
        self._untrained = {}
        self._payload_mem = {}
        self._ctx_mem = {}
        self._events = {}
        self._split = None
        self._split_clean = None
        self._demo = None
        self._opt = {}

    def bundle(self, rep="rrv"):
        """NEW: lazy load of model + dataset via the ORIGINAL loaders."""
        key = "rrv" if (rep == "rrv" or self.same_checkpoint) else "pipe"
        if key not in self._bundles:
            if key == "rrv":
                model, dataset, device, model_config, data_path = self.m["rrv"].load_model_and_data(self.rrv_cfg)
            else:
                model, dataset, device, model_config = self.m["pipe"].load_model_and_data(self.pipe_cfg)
                data_path = None
            self._bundles[key] = {"model": model, "dataset": dataset, "device": device,
                                  "model_config": model_config, "data_path": data_path}
        return self._bundles[key]

    def untrained_model(self, seed, rep="rrv"):
        """NEW (AW1/AW2): untrained encoder for one seed. Default method is the
        one of dynamics_metastability_controls_09jul.make_untrained_trajectories
        (deepcopy + reset_parameters + norm-gain revive), seeded."""
        import torch
        key = (seed, "rrv" if (rep == "rrv" or self.same_checkpoint) else "pipe")
        if key in self._untrained:
            return self._untrained[key]
        self._untrained.clear()
        b = self.bundle(rep)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if self.cfg["untrained_method"] == "fresh_build":
            m2 = self.m["rrv"].build_model_for_type(self.rrv_cfg["model_type"], b["model_config"], b["device"])
        else:
            m2 = copy.deepcopy(b["model"])

            def _reset(mod):
                if hasattr(mod, "reset_parameters"):
                    try:
                        mod.reset_parameters()
                    except Exception:
                        pass
            m2.apply(_reset)
            for name, p in m2.named_parameters():
                if p.dim() == 1 and ("norm" in name.lower() or "bn" in name.lower()):
                    with torch.no_grad():
                        if float(p.abs().sum()) == 0.0:
                            p.fill_(1.0)
        m2.eval()
        self._untrained[key] = m2
        return m2

    def _extract(self, rep, arm):
        """NEW: extraction through the ORIGINAL extractor of each pipeline."""
        b = self.bundle(rep)
        if arm == "trained":
            model = b["model"]
        elif arm.startswith("untrained_seed"):
            model = self.untrained_model(int(arm.replace("untrained_seed", "")), rep)
        else:
            raise ValueError(arm)
        if rep == "rrv":
            trajs, pids, _tok, recs, info = self.m["rrv"].extract_per_encounter_embeddings(
                model, b["dataset"], b["device"], self.rrv_cfg)
        elif rep == "pipe":
            trajs, pids, _tok = self.m["pipe"].extract_per_encounter_embeddings(
                model, b["dataset"], b["device"], self.pipe_cfg)
            recs, info = None, {"n_patients": len(pids)}
        else:
            raise ValueError(rep)
        return {"rep": rep, "arm": arm, "trajectories": [np.asarray(t) for t in trajs],
                "patient_ids": list(pids), "encounter_records": recs, "info": info}

    def payload(self, rep, arm="trained", filtered=None):
        """Trajectories of one representation/arm. The cache always holds the
        full extraction; patients younger than 18 are removed on return when
        filtered (default: CONFIG['exclude_minors'])."""
        if filtered is None:
            filtered = bool(self.cfg.get("exclude_minors", False))
        key = (rep, arm, filtered)
        if key in self._payload_mem:
            return self._payload_mem[key]
        path = self.cache / f"payload__{rep}__{arm}.pkl.gz"
        if path.is_file() and not self.cfg["force_reextract"]:
            print(f"  cache: {path.name}")
            P = cache_load(path)
        else:
            banner(f"EXTRACTION  rep={rep}  arm={arm}", "-")
            P = self._extract(rep, arm)
            cache_save(path, P)
        if filtered:
            P = self.drop_excluded(P)
        if arm == "trained":
            self._payload_mem[key] = P
        return P

    def demo_rows(self):
        """NEW: one row per raw JSON via the ORIGINAL rrv.validate_patient_json_obj
        (age, sex, state, graph counts) plus patient reference and date range.
        Cached; used for the exclusion of minors and for Table 1/2."""
        if self._demo is not None:
            return self._demo
        path = self.cache / "demographics_rows.pkl.gz"
        if path.is_file() and not self.cfg["force_reextract"]:
            self._demo = cache_load(path)
            return self._demo
        rrv = self.m["rrv"]
        rows = []
        raw_dir = self.raw_dir_ctx
        if not os.path.isdir(str(raw_dir)):
            raw_dir = os.path.join(self.bundle("rrv")["data_path"] or self.pipe_cfg["data_path_fallback"], "raw")
        print(f"  demographics from raw JSONs: {raw_dir}")
        for fp in rrv.iter_raw_json_files(raw_dir, None):
            with open(fp, "r", encoding="utf-8") as f:
                obj = json.load(f)
            res = rrv.validate_patient_json_obj(obj, os.path.basename(fp), self.rrv_cfg.get("setting_tokens", []))
            if not isinstance(res, tuple) or res[0] is None:
                continue
            row = res[0]
            attrs = obj.get("attributes", {}) or {}
            pref = attrs.get("patient_reference") or attrs.get("id") or os.path.basename(fp)
            dates = []
            for nd in obj.get("nodes", []) or []:
                dt = rrv.parse_date_maybe(((nd or {}).get("attributes", {}) or {}).get("time")) if isinstance(nd, dict) else None
                if dt is not None:
                    dates.append(dt)
            rows.append({k: row.get(k) for k in [
                "patient_hash", "age", "sex", "state", "n_nodes", "n_edges", "n_encounter_nodes",
                "n_condition_nodes", "n_procedure_nodes", "n_missing_codes", "n_invalid_edges",
                "schema_error_count"]} | {"patient_reference": str(pref), "source_file": os.path.basename(fp),
                                          "raw_first_date": min(dates).isoformat() if dates else None,
                                          "raw_last_date": max(dates).isoformat() if dates else None})
        self._demo = pd.DataFrame(rows)
        cache_save(path, self._demo)
        return self._demo

    def excluded(self):
        """NEW: patient hashes (rrv.stable_hash) with age < CONFIG['min_age_years']."""
        if not self.cfg.get("exclude_minors", False):
            return set()
        d = self.demo_rows()
        age = pd.to_numeric(d["age"], errors="coerce")
        return set(d.loc[age < self.cfg["min_age_years"], "patient_hash"].astype(str))

    def drop_excluded(self, P):
        ex = self.excluded()
        if not ex:
            return P
        h = self.m["rrv"].stable_hash
        keep = [str(pid) for pid in P["patient_ids"] if h(pid) not in ex]
        return self.subset_payload(P, keep)

    def opt(self, key):
        """NEW: lazy read-only import of an optional original (blocks P, C)."""
        if key not in self._opt:
            mod, path = load_original_any(OPTIONAL_FILES[key], self.cfg["analysis_dir"], f"orig_{key}")
            self._opt[key] = mod
            self.provenance["originals"][key] = {"path": path, "sha256": sha256_file(path)}
            print(f"  {key:5s} {path}  sha256={self.provenance['originals'][key]['sha256']}")
        return self._opt[key]

    @staticmethod
    def subset_payload(P, keep_keys):
        keep = set(keep_keys)
        idx = [i for i, pid in enumerate(P["patient_ids"]) if str(pid) in keep]
        Q = dict(P)
        Q["trajectories"] = [P["trajectories"][i] for i in idx]
        Q["patient_ids"] = [P["patient_ids"][i] for i in idx]
        if P.get("encounter_records") is not None:
            Q["encounter_records"] = [P["encounter_records"][i] for i in idx]
        return Q

    def events(self, which):
        """NEW: raw-JSON events via the ORIGINAL parsers (ctx for W5-W8,
        rr2 for W1-W3, as in the original mains)."""
        if which in self._events:
            return self._events[which]
        path = self.cache / f"events__{which}.pkl.gz"
        if path.is_file() and not self.cfg["force_reextract"]:
            ev = cache_load(path)
        else:
            mod = self.m["ctx"] if which == "ctx" else self.m["rr1"]
            ev = mod.parse_events_from_jsons(self.raw_dir_ctx)
            cache_save(path, ev)
        self._events[which] = ev
        return ev

    def ctx_table(self, P, keep_dir=None, memo=None):
        """NEW wrapper around the ORIGINAL ctx.build_transition_table."""
        if memo is not None and memo in self._ctx_mem:
            return self._ctx_mem[memo]
        ctx = self.m["ctx"]
        ev = self.events("ctx")
        if keep_dir is not None:
            Path(keep_dir).mkdir(parents=True, exist_ok=True)
            res = ctx.build_transition_table(P["trajectories"], P["patient_ids"], ev, str(keep_dir),
                                             max_lag=self.cfg["max_lag"])
        else:
            with tempfile.TemporaryDirectory(dir=str(self.cache)) as td:
                res = ctx.build_transition_table(P["trajectories"], P["patient_ids"], ev, td,
                                                 max_lag=self.cfg["max_lag"])
        if memo is not None:
            self._ctx_mem[memo] = res
        return res

    def rrv_table(self, P):
        """NEW wrapper around the ORIGINAL rrv.transition_rows_from_trajectories."""
        if P.get("encounter_records") is None:
            raise RuntimeError("rrv chain needs encounter_records (rrv representation only)")
        return self.m["rrv"].transition_rows_from_trajectories(
            P["trajectories"], P["encounter_records"], self.rrv_cfg)

    def rr2_records(self, P):
        """NEW wrapper around the ORIGINAL rr2.build_aligned_records; returns the
        records (for the original W3 function) and a light DataFrame."""
        recs, ql, qs = self.m["rr2"].build_aligned_records(P["trajectories"], P["patient_ids"], self.events("rr1"))
        light = pd.DataFrame({
            "pid": [str(r["pid"]) for r in recs],
            "step": [r["step"] for r in recs],
            "jump": [r["jump"] for r in recs],
            "class_change": [int(bool(r["class_change"])) for r in recs],
            "prev_class": [str(r["prev_class"]) for r in recs],
            "tgt_class": [str(r["tgt_class"]) for r in recs],
        })
        return recs, light, float(ql), float(qs)

    def split_map(self):
        """
        NEW (AW5): dataset index of every patient and the 80/20 split exactly as
        in paris_pyg_loss_skip.py: n=len(dataset), cutoff=int(np.quantile(
        np.arange(n), 0.8)), train = dataset[:cutoff], held-out = dataset[cutoff:].
        """
        if self._split is not None:
            return self._split
        path = self.cache / "split_map.json"
        if path.is_file() and not self.cfg["force_reextract"]:
            self._split = json.loads(path.read_text())
            return self._split
        ds = self.bundle("rrv")["dataset"]
        n = len(ds)
        cutoff = int(np.quantile(np.arange(n), self.cfg["train_quantile"]))
        index_by_pid = {}
        for i in range(n):
            d = ds[i]
            mid = int(d.meta_id.view(-1)[0].item()) if hasattr(d.meta_id, "view") else int(d.meta_id)
            meta = ds.meta[mid]
            pid = meta.get("id", meta.get("patient_id", mid))
            index_by_pid[str(pid)] = i
        self._split = {"n_dataset": n, "cutoff": cutoff, "index_by_pid": index_by_pid}
        path.write_text(json.dumps(self._split))
        return self._split

    def split_info(self):
        """NEW: split on the dataset as used for training. With the exclusion of
        minors, positions are counted among the remaining dataset entries
        (training used the cleaned dataset), then cutoff=int(np.quantile(
        np.arange(n), 0.8)) as in paris_pyg_loss_skip.py."""
        if self._split_clean is not None:
            return self._split_clean
        s = self.split_map()
        ex = self.excluded()
        h = self.m["rrv"].stable_hash
        order = sorted(s["index_by_pid"].items(), key=lambda kv: kv[1])
        kept = [pid for pid, _ in order if h(pid) not in ex]
        n = len(kept)
        cutoff = int(np.quantile(np.arange(n), self.cfg["train_quantile"]))
        self._split_clean = {"n_dataset": n, "cutoff": cutoff, "n_dataset_unfiltered": s["n_dataset"],
                             "pos": {pid: i for i, pid in enumerate(kept)}}
        return self._split_clean

    def split_of(self, pid):
        s = self.split_info()
        i = s["pos"].get(str(pid))
        if i is None:
            return "unmatched"
        return "train" if i < s["cutoff"] else "heldout"

    def source(self, family):
        """NEW: (rep, method) for a family. Order: explicit override > source
        that reproduced the manuscript in block R > default (original script)."""
        ov = self.cfg.get("source_override", {}).get(family)
        s = ov or self.choice.get(family) or FAMILIES[family]["default"]
        rep, method = s.split("/")
        return rep, method

    def lyapunov(self, trajs, method, out_dir):
        """NEW wrapper: the three Lyapunov estimators that exist in the code."""
        if method == "pipe_rosenstein":
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            r = self.m["pipe"].analysis_lyapunov(trajs, str(out_dir), self.pipe_cfg)
            return r.get("lambda_max") if r.get("lambda_max") is not None else np.nan
        if method == "oa_rosenstein":
            return float(self.m["oa"].lyapunov_slope(trajs)["lyapunov_slope"])
        if method == "logratio":
            return lyapunov_logratio(trajs, max_tau=self.cfg["max_lag"])
        raise ValueError(method)

    def dir(self, name):
        p = self.out / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def block_R(self):
        banner("BLOCK R · REPRODUCTION OF MANUSCRIPT VALUES WITH THE ORIGINAL FUNCTIONS")
        rows, checks = [], []
        R = {"cohort": {}, "values": {}}
        out = self.dir("R_reproduction")

        def add(family, anchor, source, value):
            ms = MANUSCRIPT.get(anchor)
            tol = TOLERANCE.get(anchor, DEFAULT_TOL)
            diff = (value - ms) if (ms is not None and value is not None and np.isfinite(value)) else np.nan
            rows.append({"family": family, "anchor": anchor, "source": source,
                         "reproduced": value, "manuscript": ms, "diff": diff,
                         "within_tolerance": bool(np.isfinite(diff) and abs(diff) <= tol + 1e-12),
                         "tolerance": tol})

        reps = ["rrv", "pipe"]
        tabs = {}
        for rep in reps:
            P = self.payload(rep, "trained", filtered=False)
            n_states = int(sum(len(t) for t in P["trajectories"]))
            n_tr = int(sum(len(t) - 1 for t in P["trajectories"]))
            R["cohort"][rep] = {"n_patients": len(P["patient_ids"]), "n_states": n_states, "n_transitions": n_tr}
            add("cohort", "n_patients", f"{rep}/extract", len(P["patient_ids"]))
            add("cohort", "n_states", f"{rep}/extract", n_states)
            add("cohort", "n_transitions", f"{rep}/extract", n_tr)

            df, deltas, ql, qs = self.ctx_table(P, keep_dir=out / f"ctx_{rep}", memo=(rep, "trained", "R"))
            for a, col in [("rho_jaccard", "code_jaccard_distance"), ("rho_retained", "n_retained_codes"),
                           ("rho_new", "n_new_codes")]:
                add("spearman", a, f"{rep}/ctx", spearman(df["latent_step"], df[col]))
            work, preds = w5_design(df)
            j = preds.index("code_jaccard_distance")
            lin = self.m["ctx"].patient_block_bootstrap_coefficients(work, preds, "latent_step", "linear", n_boot=2)
            log = self.m["ctx"].patient_block_bootstrap_coefficients(work, preds, "is_large_jump", "logistic", n_boot=2)
            add("attribution", "beta_jaccard", f"{rep}/ctx", lin[j]["coef"])
            add("attribution", "logor_jaccard", f"{rep}/ctx", log[j]["coef"])
            for c in ["n_codes_target", "n_proc_target", "n_diag_target", "documentation_delta",
                      "code_jaccard_distance"]:
                lv = pd.to_numeric(df.loc[df["is_large_jump"] == 1, c], errors="coerce").mean()
                sv = pd.to_numeric(df.loc[df["is_small_jump"] == 1, c], errors="coerce").mean()
                add("density", f"large_{c}", f"{rep}/ctx", float(lv))
                add("density", f"small_{c}", f"{rep}/ctx", float(sv))
            w7 = self.m["ctx"].analysis_w7_matching(df, str(out / f"ctx_{rep}"))
            eff = pd.read_csv(w7["effects_csv"])
            for _, r in eff.iterrows():
                if r["outcome"] in ("latent_step", "future_disp_lag"):
                    add("matched", f"matched_{r['outcome']}", f"{rep}/ctx", float(r["mean_diff"]))
            w6 = self.m["ctx"].analysis_w6_transition_vectors(df, deltas, str(out / f"ctx_{rep}"))
            proto = pd.read_csv(w6["csv"])
            for lab in ["AMB→PRENC", "EMER→AMB", "AMB→IMP"]:
                r = proto[proto["class_transition"] == lab]
                add("prototypes", f"proto_norm_{lab}", f"{rep}/ctx",
                    float(r["prototype_norm"].iloc[0]) if len(r) else np.nan)
                add("prototypes", f"proto_align_{lab}", f"{rep}/ctx",
                    float(r["mean_alignment"].iloc[0]) if len(r) else np.nan)

            recs, light, rql, rqs = self.rr2_records(P)
            w3 = self.m["rr2"].analysis_w3_context(recs, rql, rqs, str(out / f"rr2_{rep}"))
            del recs
            add("class_change", "p_change_large", f"{rep}/rr2", w3["p_change_large"])
            add("class_change", "p_change_small", f"{rep}/rr2", w3["p_change_small"])
            add("class_change", "or_change", f"{rep}/rr2", w3["odds"])

            tab = temporal_table(P["trajectories"], P["patient_ids"], self.cfg["max_lag"])
            tabs[rep] = tab
            tm = temporal_metrics(tab)
            R["values"][f"temporal_{rep}"] = tm
            add("persistence", "persistence_d", f"{rep}/pp", tm["pp_d"])
            add("persistence", "persistence_d", f"{rep}/global", tm["g_d"])
            for name, (kb, ks, _) in [("w2pp", TEMPORAL_KEYS["w2pp"]), ("consec_pp", TEMPORAL_KEYS["consec_pp"]),
                                      ("consec_global", TEMPORAL_KEYS["consec_global"])]:
                add("direction", "cos_large", f"{rep}/{name}", tm[kb])
                add("direction", "cos_small", f"{rep}/{name}", tm[ks])

            w1 = self.m["rr2"].analysis_w1_persistence(P["trajectories"], str(out / f"rr2_{rep}"))
            w2 = self.m["rr2"].analysis_w2_directional(P["trajectories"], str(out / f"rr2_{rep}"))
            checks += [
                {"check": f"{rep}: NEW pp_d == rr2.W1 cohens_d", "new": tm["pp_d"], "original": w1["cohens_d"]},
                {"check": f"{rep}: NEW pp_gap == rr2.W1 gap_final", "new": tm["pp_gap"], "original": w1["gap_final"]},
                {"check": f"{rep}: NEW w2_cos_big == rr2.W2 cos_large", "new": tm["w2_cos_big"], "original": w2["cos_large"]},
                {"check": f"{rep}: NEW w2_cos_small == rr2.W2 cos_small", "new": tm["w2_cos_small"], "original": w2["cos_small"]},
            ]
            R["values"][f"rr2_w1_{rep}"] = w1
            R["values"][f"rr2_w2_{rep}"] = w2
            add("direction", "cos_p_value", f"{rep}/w2pp(original W2 p)", w2["p_value"])

            for meth in ["pipe_rosenstein", "oa_rosenstein", "logratio"]:
                try:
                    add("lyapunov", "lyapunov", f"{rep}/{meth}",
                        self.lyapunov(P["trajectories"], meth, out / f"lyap_{rep}"))
                except Exception as e:
                    print(f"  ⚠ Lyapunov {meth} on {rep} failed: {e}")
            core = self.m["rr1"]._core_geometry_stats(P["trajectories"])
            R["values"][f"core_geometry_{rep}"] = core
            add("geometry", "intrinsic_dim", f"{rep}/rr1_core", core["intrinsic_dim"])
            add("geometry", "silhouette", f"{rep}/rr1_core", core["silhouette"])
            checks.append({"check": f"{rep}: NEW lyapunov_logratio == rr2._core_geometry_stats lyapunov",
                           "new": lyapunov_logratio(P["trajectories"], 8), "original": core["lyapunov"]})

            if rep == "rrv":
                dfr = self.rrv_table(P)
                corr = self.m["rrv"].compute_transition_correlations(dfr, self.rrv_cfg)
                for a, metric in [("rho_jaccard", "code_jaccard_distance"), ("rho_retained", "n_retained_codes"),
                                  ("rho_new", "n_new_codes")]:
                    r = corr[corr["metric"] == metric]
                    add("spearman", a, "rrv/rrv", float(r["spearman_r"].iloc[0]))
                    R["values"][f"rrv_{a}_transition_ci"] = [float(r["spearman_ci95_lo"].iloc[0]),
                                                            float(r["spearman_ci95_hi"].iloc[0])]
                sem = self.m["rrv"].analysis_large_jump_semantics(dfr, str(self.dir("R_reproduction/rrv_semantics")),
                                                                  self.rrv_cfg)
                added = pd.DataFrame(sem.get("added_enrichment_top20", []))
                for code in ["OPS_5_89", "OPS_5_90"]:
                    r = added[added["code"] == code] if len(added) else added
                    add("enrichment", f"added_{code}_large", "rrv/rrv", float(r["p_group"].iloc[0]) if len(r) else np.nan)
                    add("enrichment", f"added_{code}_rest", "rrv/rrv", float(r["p_rest"].iloc[0]) if len(r) else np.nan)
                blocks = self.m["oa"].build_patient_transition_blocks(P["trajectories"], P["encounter_records"],
                                                                      self.m["oa"].CONFIG["persistence_lag"])
                om = self.m["oa"].metrics_from_blocks(blocks)
                checks += [
                    {"check": "rrv: NEW g_d == oa.metrics_from_blocks persistence_d", "new": tm["g_d"], "original": om["persistence_d"]},
                    {"check": "rrv: NEW gc_cos_big == oa direction_large_mean", "new": tm["gc_cos_big"], "original": om["direction_large_mean"]},
                    {"check": "rrv: NEW gc_cos_small == oa direction_small_mean", "new": tm["gc_cos_small"], "original": om["direction_small_mean"]},
                ]

        if self.cfg["verify_untrained_equivalence"] and self.cfg["untrained_method"] == "reset_parameters":
            try:
                import torch
                s0 = self.cfg["untrained_seeds"][0]
                b = self.bundle("pipe")
                torch.manual_seed(s0); np.random.seed(s0); random.seed(s0)
                orig = self.m["meta"].make_untrained_trajectories(self.m["pipe"], b["model"], b["dataset"],
                                                                 b["device"], self.pipe_cfg)
                mine = self.payload("pipe", f"untrained_seed{s0}", filtered=False)["trajectories"]
                same = len(orig) == len(mine) and all(np.allclose(a, c, atol=1e-6) for a, c in zip(orig, mine))
                checks.append({"check": "untrained re-init == meta.make_untrained_trajectories (seeded)",
                               "new": float(same), "original": 1.0})
            except Exception as e:
                checks.append({"check": "untrained re-init equivalence", "new": np.nan, "original": np.nan,
                               "note": f"failed: {e}"})

        rep_df = pd.DataFrame(rows)
        chk_df = pd.DataFrame(checks)
        if len(chk_df):
            chk_df["abs_diff"] = (pd.to_numeric(chk_df["new"], errors="coerce")
                                  - pd.to_numeric(chk_df["original"], errors="coerce")).abs()
            chk_df["equal"] = chk_df["abs_diff"] <= 1e-4
        rep_df.to_csv(self.out / "R_reproduction_table.csv", index=False)
        chk_df.to_csv(self.out / "R_equivalence_checks.csv", index=False)

        fam_rows = []
        for fam, spec in FAMILIES.items():
            best, best_score = None, np.inf
            for src in spec["sources"]:
                sub = rep_df[(rep_df["family"] == fam) & (rep_df["source"] == src) &
                             (rep_df["anchor"].isin(spec["anchors"]))]
                if len(sub) < len(spec["anchors"]) or not sub["within_tolerance"].all():
                    continue
                score = float((sub["diff"].abs() / sub["tolerance"].clip(lower=1e-9)).mean())
                if score < best_score:
                    best, best_score = src, score
            if best is not None:
                self.choice[fam] = best
            fam_rows.append({"family": fam, "reproduced_by": best or "NONE",
                             "used_for_new_analyses": "/".join(self.source(fam)),
                             "default_if_none": spec["default"]})
        fam_df = pd.DataFrame(fam_rows)
        fam_df.to_csv(self.out / "R_source_per_family.csv", index=False)

        print("\n  reproduction (manuscript vs reproduced):")
        for _, r in rep_df.iterrows():
            flag = "✓" if r["within_tolerance"] else " "
            print(f"   {flag} {r['family']:12s} {r['anchor']:30s} {r['source']:26s} "
                  f"repro={fmt(r['reproduced'], 4)}  ms={fmt(r['manuscript'], 4)}")
        print("\n  source per family:")
        for _, r in fam_df.iterrows():
            print(f"    {r['family']:13s} reproduced_by={r['reproduced_by']:22s} used={r['used_for_new_analyses']}")
        if len(chk_df):
            print("\n  equivalence checks (NEW helper vs ORIGINAL function):")
            for _, r in chk_df.iterrows():
                print(f"    {'✓' if r.get('equal') else '✗'} {r['check']}  new={fmt(r['new'], 5)} orig={fmt(r['original'], 5)}")

        R["table"] = rep_df
        R["checks"] = chk_df
        R["families"] = fam_df
        self.results["R"] = R

    def block_AW1(self):
        banner("AW1 · JACCARD-UPDATE ASSOCIATION IN 5 UNTRAINED RE-INITIALISATIONS")
        rrv = self.m["rrv"]
        out = self.dir("AW1_untrained_calibration")
        sp_rep, sp_chain = self.source("spearman")
        at_rep, _ = self.source("attribution")
        arms = ["trained"] + [f"untrained_seed{s}" for s in self.cfg["untrained_seeds"]]
        rows = []
        for arm in arms:
            row = {"arm": arm}
            P = self.payload(sp_rep, arm)
            if sp_chain == "rrv":
                df = self.rrv_table(P)
            else:
                df = self.ctx_table(P, memo=(sp_rep, arm) if arm == "trained" else None)[0]
            groups = df["patient_hash"].astype(str).to_numpy()
            x = df["latent_step"].to_numpy(float)
            for name, col in [("jaccard", "code_jaccard_distance"), ("retained", "n_retained_codes"),
                              ("new", "n_new_codes")]:
                y = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
                est, lo, hi, _ = cluster_bootstrap(groups, lambda i: spearman(x[i], y[i]),
                                                   self.cfg["n_boot"], self.cfg["seed"])
                tlo, thi = rrv.bootstrap_corr_ci(x, y, method="spearman",
                                                 n_boot=self.rrv_cfg.get("n_bootstrap", 500),
                                                 seed=self.rrv_cfg.get("seed", 42))
                row.update({f"rho_{name}": est, f"rho_{name}_patient_ci_lo": lo, f"rho_{name}_patient_ci_hi": hi,
                            f"rho_{name}_transition_ci_lo": tlo, f"rho_{name}_transition_ci_hi": thi})
            row["n_transitions"] = int(len(df))
            row["n_patients"] = int(len(np.unique(groups)))

            P2 = self.payload(at_rep, arm)
            df2 = self.ctx_table(P2, memo=(at_rep, arm) if arm == "trained" else None)[0]
            work, preds = w5_design(df2)
            j = preds.index("code_jaccard_distance")
            nb = self.cfg["n_boot_attribution_untrained"]
            lin = self.m["ctx"].patient_block_bootstrap_coefficients(work, preds, "latent_step", "linear", n_boot=nb)
            log = self.m["ctx"].patient_block_bootstrap_coefficients(work, preds, "is_large_jump", "logistic", n_boot=nb)
            row.update({"beta_jaccard": lin[j]["coef"], "beta_jaccard_ci_lo": lin[j]["ci_lo"],
                        "beta_jaccard_ci_hi": lin[j]["ci_hi"], "logor_jaccard": log[j]["coef"],
                        "logor_jaccard_ci_lo": log[j]["ci_lo"], "logor_jaccard_ci_hi": log[j]["ci_hi"]})
            pd.DataFrame(lin).to_csv(out / f"AW1_{arm}_attribution_linear.csv", index=False)
            pd.DataFrame(log).to_csv(out / f"AW1_{arm}_attribution_logistic.csv", index=False)
            rows.append(row)
            print(f"  {arm:18s} rho_J={fmt(row['rho_jaccard'], 4)}  beta_J={fmt(row['beta_jaccard'])}  "
                  f"logOR_J={fmt(row['logor_jaccard'])}")

        arm_df = pd.DataFrame(rows)
        arm_df.to_csv(self.out / "AW1_arms.csv", index=False)
        tr = arm_df[arm_df["arm"] == "trained"].iloc[0]
        un = arm_df[arm_df["arm"] != "trained"]
        comp = []
        for m in ["rho_jaccard", "rho_retained", "rho_new", "beta_jaccard", "logor_jaccard"]:
            mean, sd, z = z_against(tr[m], un[m].tolist())
            comp.append({"metric": m, "trained": tr[m], "untrained_mean": mean, "untrained_sd": sd,
                         "untrained_min": un[m].min(), "untrained_max": un[m].max(), "z_vs_untrained": z,
                         "untrained_over_trained": (mean / tr[m]) if tr[m] else np.nan,
                         "exceeds_untrained_rule_z_gt_2": bool(np.isfinite(z) and abs(z) > 2)})
        comp_df = pd.DataFrame(comp)
        comp_df.to_csv(self.out / "AW1_trained_vs_untrained.csv", index=False)

        diag = {}
        try:
            b = self.bundle("rrv")
            d0 = b["dataset"][0]
            enc = b["model"].encoder
            diag = {
                "data_has_y_hat": bool(hasattr(d0, "y_hat")),
                "encoder_has_successor_type_embedding": getattr(enc, "successor_type_embedding", None) is not None,
                "x_feature_dim_from_loader": int(d0.x.shape[-1]) if hasattr(d0, "x") else None,
            }
            diag["encoder_input"] = ("model nn.Embedding (successor_type_embedding) indexed by y_hat; "
                                     "loader features data.x are NOT used by the encoder"
                                     if diag["data_has_y_hat"] and diag["encoder_has_successor_type_embedding"]
                                     else "loader features data.x (SVD-initialised) enter the encoder directly")
        except Exception as e:
            diag = {"error": str(e)}
        print(f"\n  encoder input path: {diag}")
        self.results["AW1"] = {"arms": arm_df, "comparison": comp_df, "input_path": diag,
                               "source_spearman": f"{sp_rep}/{sp_chain}", "source_attribution": f"{at_rep}/ctx",
                               "untrained_method": self.cfg["untrained_method"]}

    def block_AW2(self):
        banner("AW2 · IDENTICAL LARGE/SMALL CONDITIONING: TRAINED vs UNTRAINED vs WITHIN-PATIENT SHUFFLE")
        out = self.dir("AW2_identical_conditioning")
        p_rep, p_def = self.source("persistence")
        d_rep, d_def = self.source("direction")
        l_rep, l_meth = self.source("lyapunov")
        reps = sorted({p_rep, d_rep, l_rep})
        seeds = self.cfg["untrained_seeds"]
        rng = np.random.default_rng(self.cfg["seed"])

        arm_rows, tabs = [], {}
        for rep in reps:
            for arm in ["trained"] + [f"untrained_seed{s}" for s in seeds]:
                P = self.payload(rep, arm)
                tab = temporal_table(P["trajectories"], P["patient_ids"], self.cfg["max_lag"])
                tabs[(rep, arm)] = tab
                row = {"rep": rep, "arm": arm, "kind": "trained" if arm == "trained" else "untrained"}
                row.update(temporal_metrics(tab))
                if rep == l_rep:
                    row["lyapunov"] = self.lyapunov(P["trajectories"], l_meth, out / f"lyap_{rep}_{arm}")
                arm_rows.append(row)
                print(f"  {rep}/{arm:18s} pp_d={fmt(row['pp_d'])} w2 big/small={fmt(row['w2_cos_big'])}/"
                      f"{fmt(row['w2_cos_small'])} consec big/small={fmt(row['ppc_cos_big'])}/{fmt(row['ppc_cos_small'])}"
                      f" lyap={fmt(row.get('lyapunov', np.nan))}")
            P = self.payload(rep, "trained")
            for k in range(self.cfg["n_within_shuffles"]):
                sh = within_patient_shuffle(P["trajectories"], rng)
                row = {"rep": rep, "arm": f"within_shuffle_{k}", "kind": "within_shuffle"}
                row.update(temporal_metrics(temporal_table(sh, P["patient_ids"], self.cfg["max_lag"])))
                if rep == l_rep and k < self.cfg["n_within_shuffles_lyapunov"]:
                    row["lyapunov"] = self.lyapunov(sh, l_meth, out / f"lyap_{rep}_shuffle")
                arm_rows.append(row)
        arm_df = pd.DataFrame(arm_rows)
        arm_df.to_csv(self.out / "AW2_arm_metrics.csv", index=False)

        metric_rep = {}
        for key in TEMPORAL_KEYS["pp"] + TEMPORAL_KEYS["global"] + ("pp_gap",):
            metric_rep[key] = p_rep
        for key in TEMPORAL_KEYS["w2pp"] + TEMPORAL_KEYS["consec_pp"] + TEMPORAL_KEYS["consec_global"]:
            metric_rep[key] = d_rep
        metric_rep["lyapunov"] = l_rep
        manuscript_def = set(TEMPORAL_KEYS[p_def] + TEMPORAL_KEYS[d_def] + ("lyapunov",))

        comp = []
        for metric, rep in metric_rep.items():
            sub = arm_df[arm_df["rep"] == rep]
            if metric not in sub.columns:
                continue
            tr = float(sub.loc[sub["kind"] == "trained", metric].iloc[0])
            un = sub.loc[sub["kind"] == "untrained", metric].astype(float).tolist()
            sh = sub.loc[sub["kind"] == "within_shuffle", metric].astype(float).dropna().tolist()
            um, us, uz = z_against(tr, un)
            sm, ss, sz = z_against(tr, sh)
            comp.append({
                "metric": metric, "rep": rep, "manuscript_definition": metric in manuscript_def,
                "trained": tr, "untrained_mean": um, "untrained_sd": us, "z_vs_untrained": uz,
                "trained_minus_untrained": tr - um if np.isfinite(um) else np.nan,
                "shuffle_mean": sm, "shuffle_sd": ss, "z_vs_shuffle": sz,
                "trained_minus_shuffle": tr - sm if np.isfinite(sm) else np.nan,
                "p_shuffle_two_sided": empirical_p_two_sided(tr, sh), "n_shuffles": len(sh),
                "learned_rule_both_abs_z_gt_2": bool(np.isfinite(uz) and np.isfinite(sz) and abs(uz) > 2 and abs(sz) > 2),
            })
        comp_df = pd.DataFrame(comp)
        comp_df.to_csv(self.out / "AW2_contrasts.csv", index=False)

        paired = []
        for rep, keys_needed in [(p_rep, TEMPORAL_KEYS[p_def]), (d_rep, TEMPORAL_KEYS[d_def])]:
            arms = ["trained"] + [f"untrained_seed{s}" for s in seeds]
            ci_by_arm = {a: ClusterIndex(tabs[(rep, a)]["key"]) for a in arms}
            common = sorted(set.intersection(*[set(ci.keys) for ci in ci_by_arm.values()]))
            pos = {a: {k: i for i, k in enumerate(ci_by_arm[a].keys)} for a in arms}
            rng_b = np.random.default_rng(self.cfg["seed"] + 1)
            boots = []
            for b in range(self.cfg["n_boot_paired"]):
                pick = rng_b.integers(0, len(common), len(common))
                vals = {}
                for a in arms:
                    idx = np.concatenate([ci_by_arm[a].rows[pos[a][common[p]]] for p in pick])
                    vals[a] = temporal_metrics(tabs[(rep, a)], idx)
                boots.append({k: vals["trained"][k] - np.nanmean([vals[a][k] for a in arms[1:]]) for k in keys_needed})
            bdf = pd.DataFrame(boots)
            point = {k: comp_df.loc[(comp_df["metric"] == k), "trained_minus_untrained"].iloc[0] for k in keys_needed}
            for k in keys_needed:
                paired.append({"metric": k, "rep": rep, "trained_minus_untrained_mean": point[k],
                               "patient_boot_ci_lo": float(np.nanpercentile(bdf[k], 2.5)),
                               "patient_boot_ci_hi": float(np.nanpercentile(bdf[k], 97.5)),
                               "n_common_patients": len(common)})
        paired_df = pd.DataFrame(paired)
        paired_df.to_csv(self.out / "AW2_paired_trained_minus_untrained.csv", index=False)

        for _, r in comp_df.iterrows():
            print(f"  {'*' if r['manuscript_definition'] else ' '} {r['metric']:14s} trained={fmt(r['trained'])} "
                  f"untrained={fmt(r['untrained_mean'])}±{fmt(r['untrained_sd'])} (z={fmt(r['z_vs_untrained'], 1)}) "
                  f"shuffle={fmt(r['shuffle_mean'])}±{fmt(r['shuffle_sd'])} (z={fmt(r['z_vs_shuffle'], 1)})")

        self.results["AW2"] = {
            "contrasts": comp_df, "paired": paired_df,
            "sources": {"persistence": f"{p_rep}/{p_def}", "direction": f"{d_rep}/{d_def}",
                        "lyapunov": f"{l_rep}/{l_meth}"},
            "shuffle_type_original": ("within-patient: each trajectory's rows are permuted "
                                      "(t[RNG.permutation(T)]) in rr2.analysis_w1_persistence and "
                                      "rr2.analysis_w2_directional; N_SHUFFLE=200"),
            "conditioning": ("identical rule re-applied inside every arm: large/small thresholds are "
                             "recomputed from that arm's own step sizes"),
        }

    def block_AW3(self):
        banner("AW3 · INTER-ENCOUNTER INTERVALS, TIME GAP AND CALENDAR YEAR AS COVARIATES")
        out = self.dir("AW3_time_gap")
        rep, _ = self.source("attribution")
        P = self.payload(rep, "trained")
        df = self.ctx_table(P, memo=(rep, "trained"))[0].copy()
        gap = pd.to_numeric(df["time_gap_days"], errors="coerce")
        tt = pd.to_datetime(df["target_time"], errors="coerce", utc=True)
        df["calendar_year"] = tt.dt.year.astype(float)

        q = gap.quantile([0, .05, .25, .5, .75, .95, 1.0])
        dist = {
            "n": int(len(gap)), "n_missing": int(gap.isna().sum()), "n_negative": int((gap < 0).sum()),
            "n_same_day": int((gap == 0).sum()), "min": q.iloc[0], "p5": q.iloc[1], "p25": q.iloc[2],
            "median": q.iloc[3], "p75": q.iloc[4], "p95": q.iloc[5], "max": q.iloc[6],
            "mean": float(gap.mean()), "share_gt_365d": float((gap > 365).mean()),
            "share_gt_1825d": float((gap > 1825).mean()),
            "year_min": float(df["calendar_year"].min()), "year_max": float(df["calendar_year"].max()),
        }
        groups = df["patient_hash"].astype(str).to_numpy()
        per_patient_median = df.groupby("patient_hash")["time_gap_days"].median()
        dist["patient_median_gap_median"] = float(per_patient_median.median())
        pd.DataFrame([dist]).to_csv(self.out / "AW3_interval_distribution.csv", index=False)
        df.groupby("calendar_year").size().rename("n_transitions").to_csv(self.out / "AW3_transitions_per_year.csv")

        corr_rows = []
        lg = pd.to_numeric(df["log_time_gap_days"], errors="coerce").to_numpy(float)
        st = df["latent_step"].to_numpy(float)
        jd = df["code_jaccard_distance"].to_numpy(float)
        yr = df["calendar_year"].to_numpy(float)
        for a, b, name in [(lg, st, "log_gap~latent_step"), (lg, jd, "log_gap~jaccard"),
                           (yr, st, "year~latent_step"), (yr, jd, "year~jaccard")]:
            est, lo, hi, _ = cluster_bootstrap(groups, lambda i, a=a, b=b: spearman(a[i], b[i]),
                                               self.cfg["n_boot"], self.cfg["seed"])
            corr_rows.append({"pair": name, "spearman": est, "patient_ci_lo": lo, "patient_ci_hi": hi})

        def partial(i):
            from scipy.stats import rankdata
            m = np.isfinite(st[i]) & np.isfinite(jd[i]) & np.isfinite(lg[i]) & np.isfinite(yr[i])
            ii = i[m]
            R = np.column_stack([np.ones(len(ii)), rankdata(lg[ii]), rankdata(yr[ii])])
            rs, rj = rankdata(st[ii]), rankdata(jd[ii])
            es = rs - R @ np.linalg.lstsq(R, rs, rcond=None)[0]
            ej = rj - R @ np.linalg.lstsq(R, rj, rcond=None)[0]
            return float(np.corrcoef(es, ej)[0, 1])
        est, lo, hi, _ = cluster_bootstrap(groups, partial, self.cfg["n_boot"], self.cfg["seed"])
        corr_rows.append({"pair": "jaccard~latent_step | log_gap, year (partial Spearman)",
                          "spearman": est, "patient_ci_lo": lo, "patient_ci_hi": hi})
        est0 = spearman(st, jd)
        corr_rows.append({"pair": "jaccard~latent_step (unadjusted)", "spearman": est0,
                          "patient_ci_lo": np.nan, "patient_ci_hi": np.nan})
        corr_df = pd.DataFrame(corr_rows)
        corr_df.to_csv(self.out / "AW3_correlations.csv", index=False)

        strata = []
        lgs = pd.Series(lg)
        bins = pd.qcut(lgs.rank(method="first"), self.cfg["n_gap_strata"], labels=False)
        for s in sorted(bins.dropna().unique()):
            m = (bins == s).to_numpy()
            strata.append({"gap_stratum": int(s) + 1, "n": int(m.sum()),
                           "gap_days_min": float(gap[m].min()), "gap_days_max": float(gap[m].max()),
                           "spearman_jaccard_step": spearman(st[m], jd[m])})
        strata_df = pd.DataFrame(strata)
        strata_df.to_csv(self.out / "AW3_jaccard_step_by_gap_stratum.csv", index=False)

        nb = self.cfg["n_boot_attribution_models"]
        ctx = self.m["ctx"]
        models = {}
        edges = self.cfg["era_edges"]
        labels = [f"era_{edges[i]}_{edges[i + 1] - 1}" for i in range(len(edges) - 1)]
        era = pd.cut(df["calendar_year"], bins=edges, right=False, labels=labels)
        era_dum = pd.get_dummies(era, prefix="", prefix_sep="").astype(float)
        present = [c for c in labels if c in era_dum.columns and era_dum[c].sum() > 0]
        era_dum = era_dum[present[1:]] if len(present) > 1 else era_dum.iloc[:, 0:0]
        specs = {
            "M0_original_W5": dict(),
            "M1_plus_calendar_year": dict(extra_numeric=["calendar_year"]),
            "M2_plus_coding_era": dict(extra_frames=era_dum),
        }
        coef_rows = []
        for name, kw in specs.items():
            work, preds = w5_design(df, **kw)
            lin = ctx.patient_block_bootstrap_coefficients(work, preds, "latent_step", "linear", n_boot=nb)
            log = ctx.patient_block_bootstrap_coefficients(work, preds, "is_large_jump", "logistic", n_boot=nb)
            pd.DataFrame(lin).to_csv(out / f"AW3_{name}_linear.csv", index=False)
            pd.DataFrame(log).to_csv(out / f"AW3_{name}_logistic.csv", index=False)
            for focus in ["code_jaccard_distance", "log_time_gap_days", "calendar_year", "t"] + list(era_dum.columns):
                if focus not in preds:
                    continue
                j = preds.index(focus)
                coef_rows.append({"model": name, "predictor": focus,
                                  "linear_beta": lin[j]["coef"], "linear_ci_lo": lin[j]["ci_lo"],
                                  "linear_ci_hi": lin[j]["ci_hi"], "logistic_logOR": log[j]["coef"],
                                  "logistic_ci_lo": log[j]["ci_lo"], "logistic_ci_hi": log[j]["ci_hi"]})
        coef_df = pd.DataFrame(coef_rows)
        coef_df.to_csv(self.out / "AW3_attribution_with_time_covariates.csv", index=False)

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
            ax[0].hist(np.log10(gap[gap > 0]), bins=60, color="0.4")
            ax[0].set_xlabel("log10 inter-encounter interval (days), interval > 0")
            ax[0].set_ylabel("transitions")
            ax[0].set_title(f"Intervals (median {dist['median']:.0f} d; same-day n={dist['n_same_day']})")
            yc = df.groupby("calendar_year").size()
            ax[1].bar(yc.index, yc.values, color="0.4")
            ax[1].set_xlabel("calendar year of target encounter")
            ax[1].set_title("Transitions per calendar year")
            plt.tight_layout()
            fig.savefig(self.out / "AW3_interval_distribution.pdf")
            plt.close(fig)
        except Exception as e:
            print(f"  plot failed: {e}")

        for _, r in coef_df[coef_df["predictor"].isin(["code_jaccard_distance", "log_time_gap_days", "calendar_year"])].iterrows():
            print(f"  {r['model']:24s} {r['predictor']:22s} beta={fmt_ci(r['linear_beta'], r['linear_ci_lo'], r['linear_ci_hi'])}"
                  f" logOR={fmt_ci(r['logistic_logOR'], r['logistic_ci_lo'], r['logistic_ci_hi'])}")
        self.results["AW3"] = {
            "distribution": dist, "correlations": corr_df, "strata": strata_df, "coefficients": coef_df,
            "source": f"{rep}/ctx", "era_reference": present[0] if present else None,
            "note_original_w5": "ctx.analysis_w5_attribution already contains log_time_gap_days and t "
                                "as covariates (W5_BASE_PREDICTORS); M0 reports their coefficients.",
            "gru_time_input": ("Encoder (GVAE_paris_experi_loss_skip.VariationalGCNEncoder."
                               "extract_encoder_gru_trajectory / encounter_pooling): encounters are ordered by "
                               "encounter_time_dict; the first-stage GRU is initialised with "
                               "encounter_embedding(enc_idx_over_time), an ordinal position index (0,1,2,...). "
                               "No interval or calendar-time value enters the encoder."),
        }

    def block_AW4(self):
        banner("AW4 · PATIENT-LEVEL BOOTSTRAP / MIXED MODELS / PATIENT-BALANCED SENSITIVITY")
        out = self.dir("AW4_patient_level")
        ctx, rrv = self.m["ctx"], self.m["rrv"]
        nb, seed = self.cfg["n_boot"], self.cfg["seed"]
        res = {}

        rep, chain = self.source("spearman")
        P = self.payload(rep, "trained")
        df = self.rrv_table(P) if chain == "rrv" else self.ctx_table(P, memo=(rep, "trained"))[0]
        groups = df["patient_hash"].astype(str).to_numpy()
        w = balanced_weights(groups)
        x = df["latent_step"].to_numpy(float)
        rows = []
        for name, col in [("jaccard", "code_jaccard_distance"), ("retained", "n_retained_codes"),
                          ("new", "n_new_codes")]:
            y = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
            tlo, thi = rrv.bootstrap_corr_ci(x, y, "spearman", self.rrv_cfg.get("n_bootstrap", 500),
                                             self.rrv_cfg.get("seed", 42))
            est, lo, hi, _ = cluster_bootstrap(groups, lambda i: spearman(x[i], y[i]), nb, seed)
            best, blo, bhi, _ = cluster_bootstrap(groups, lambda i: weighted_spearman(x[i], y[i], w[i]), nb, seed)
            rows.append({"metric": f"rho_{name}", "estimate": est, "transition_ci_lo": tlo, "transition_ci_hi": thi,
                         "patient_ci_lo": lo, "patient_ci_hi": hi, "balanced_estimate": best,
                         "balanced_patient_ci_lo": blo, "balanced_patient_ci_hi": bhi})
        res["spearman"] = pd.DataFrame(rows)
        res["spearman"].to_csv(self.out / "AW4a_spearman_patient_level.csv", index=False)
        print(res["spearman"].to_string(index=False))

        rep_a, _ = self.source("attribution")
        Pa = self.payload(rep_a, "trained")
        dfa, deltas_a, _, _ = self.ctx_table(Pa, memo=(rep_a, "trained"))
        w5 = ctx.analysis_w5_attribution(dfa, str(out))
        focus = pd.read_csv(w5["focused_csv"])
        work, preds = w5_design(dfa)
        ga = work["patient_hash"].astype(str).to_numpy()
        wa = balanced_weights(ga)
        j = preds.index("code_jaccard_distance")
        bal_rows = []
        for kind, ycol in [("linear", "latent_step"), ("logistic", "is_large_jump")]:
            def fit(i, kind=kind, ycol=ycol):
                return weighted_std_coefs(work.iloc[i], preds, ycol, kind, wa[i], ctx.zscore_matrix)
            est, lo, hi, _ = cluster_bootstrap(ga, fit, self.cfg["n_boot_attribution_models"], seed)
            for k, p in enumerate(preds):
                bal_rows.append({"model": kind, "predictor": p, "balanced_coef": est[k],
                                 "patient_ci_lo": lo[k], "patient_ci_hi": hi[k]})
        bal_df = pd.DataFrame(bal_rows)
        bal_df.to_csv(self.out / "AW4b_attribution_patient_balanced.csv", index=False)
        mixed = {}
        if self.cfg["run_mixed_models"]:
            try:
                import statsmodels.api as sm
                X = ctx.zscore_matrix(work[preds].to_numpy(float))[0]
                y = work["latent_step"].to_numpy(float)
                y = (y - y.mean()) / (y.std() + 1e-12)
                fitm = sm.MixedLM(y, sm.add_constant(X), groups=ga).fit(reml=True, method="lbfgs")
                ci = fitm.conf_int()
                mixed = {"model": "MixedLM random intercept per patient, standardized",
                         "beta_jaccard": float(fitm.params[j + 1]), "ci_lo": float(ci[j + 1, 0] if isinstance(ci, np.ndarray) else ci.iloc[j + 1, 0]),
                         "ci_hi": float(ci[j + 1, 1] if isinstance(ci, np.ndarray) else ci.iloc[j + 1, 1]),
                         "p": float(fitm.pvalues[j + 1]), "converged": bool(fitm.converged)}
            except Exception as e:
                mixed = {"error": str(e)}
        res["attribution"] = {"original_w5_focused": focus, "balanced": bal_df, "mixed": mixed}
        print(f"  W5 (original, patient-block): \n{focus.to_string(index=False)}")
        print(f"  MixedLM: {mixed}")

        rep_d, _ = self.source("density")
        dfd = self.ctx_table(self.payload(rep_d, "trained"), memo=(rep_d, "trained"))[0]
        w8 = ctx.analysis_w8_density_confounder(dfd, str(out))
        orig_w8 = pd.read_csv(w8["comparison_csv"])
        gd = dfd["patient_hash"].astype(str).to_numpy()
        wd = balanced_weights(gd)
        L = (dfd["is_large_jump"] == 1).to_numpy()
        S = (dfd["is_small_jump"] == 1).to_numpy()
        drows = []
        for c in DENSITY_VARS:
            v = pd.to_numeric(dfd[c], errors="coerce").to_numpy(float)

            def diff(i, v=v):
                li, si = i[L[i]], i[S[i]]
                return np.nanmean(v[li]) - np.nanmean(v[si])

            def bdiff(i, v=v):
                li, si = i[L[i]], i[S[i]]
                return (np.nansum(wd[li] * v[li]) / np.sum(wd[li])) - (np.nansum(wd[si] * v[si]) / np.sum(wd[si]))
            est, lo, hi, _ = cluster_bootstrap(gd, diff, nb, seed)
            best, blo, bhi, _ = cluster_bootstrap(gd, bdiff, nb, seed)
            o = orig_w8[orig_w8["variable"] == c]
            drows.append({"variable": c, "large_mean": float(np.nanmean(v[L])), "small_mean": float(np.nanmean(v[S])),
                          "large_minus_small": est, "transition_ci_lo": float(o["ci_lo"].iloc[0]) if len(o) else np.nan,
                          "transition_ci_hi": float(o["ci_hi"].iloc[0]) if len(o) else np.nan,
                          "patient_ci_lo": lo, "patient_ci_hi": hi, "balanced_diff": best,
                          "balanced_patient_ci_lo": blo, "balanced_patient_ci_hi": bhi})
        res["density"] = pd.DataFrame(drows)
        res["density"].to_csv(self.out / "AW4c_density_patient_level.csv", index=False)

        rep_c, _ = self.source("class_change")
        recs, light, ql, qs = self.rr2_records(self.payload(rep_c, "trained"))
        w3 = self.m["rr2"].analysis_w3_context(recs, ql, qs, str(out))
        del recs
        gc = light["pid"].to_numpy()
        wc = balanced_weights(gc)
        jump = light["jump"].to_numpy(float)
        ch = light["class_change"].to_numpy(float)
        Lc, Sc = jump >= ql, jump <= qs

        def cc_stats(i, weighted=False):
            li, si = i[Lc[i]], i[Sc[i]]
            if weighted:
                pl = np.sum(wc[li] * ch[li]) / np.sum(wc[li])
                ps = np.sum(wc[si] * ch[si]) / np.sum(wc[si])
                return [pl, ps, pl - ps]
            a, c = ch[li].sum(), ch[si].sum()
            b, d = len(li) - a, len(si) - c
            orr = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
            return [a / max(len(li), 1), c / max(len(si), 1), a / max(len(li), 1) - c / max(len(si), 1), np.log(orr)]
        est, lo, hi, _ = cluster_bootstrap(gc, cc_stats, nb, seed)
        best, blo, bhi, _ = cluster_bootstrap(gc, lambda i: cc_stats(i, True), nb, seed)
        cc = {"p_change_large": est[0], "p_change_small": est[1], "risk_diff": est[2],
              "risk_diff_patient_ci": [lo[2], hi[2]], "or": float(np.exp(est[3])),
              "or_patient_ci": [float(np.exp(lo[3])), float(np.exp(hi[3]))],
              "chi2_p_original_transition_level": w3.get("chi2_p"),
              "balanced_p_large": best[0], "balanced_p_small": best[1], "balanced_risk_diff": best[2],
              "balanced_risk_diff_patient_ci": [blo[2], bhi[2]]}
        if self.cfg["run_mixed_models"]:
            try:
                import statsmodels.api as sm
                sel = Lc | Sc
                ex = sm.add_constant(Lc[sel].astype(float))
                gee = sm.GEE(ch[sel], ex, groups=gc[sel], family=sm.families.Binomial(),
                             cov_struct=sm.cov_struct.Exchangeable()).fit()
                ci = np.asarray(gee.conf_int())
                cc.update({"gee_or": float(np.exp(gee.params[1])), "gee_or_ci": [float(np.exp(ci[1, 0])), float(np.exp(ci[1, 1]))],
                           "gee_p": float(gee.pvalues[1])})
            except Exception as e:
                cc["gee_error"] = str(e)
        res["class_change"] = cc
        pd.DataFrame([to_builtin(cc)]).to_csv(self.out / "AW4d_class_change_patient_level.csv", index=False)
        print(f"  class change: {to_builtin(cc)}")

        trows = []
        rng = np.random.default_rng(seed + 2)
        for fam in ["persistence", "direction"]:
            rep_t, d = self.source(fam)
            Pt = self.payload(rep_t, "trained")
            tab = temporal_table(Pt["trajectories"], Pt["patient_ids"], self.cfg["max_lag"])
            gt = tab["key"]
            wt = balanced_weights(gt)
            keys = TEMPORAL_KEYS[d]
            est, lo, hi, _ = cluster_bootstrap(gt, lambda i: [temporal_metrics(tab, i)[k] for k in keys], nb, seed)
            best, blo, bhi, _ = cluster_bootstrap(gt, lambda i: [temporal_metrics(tab, i, wt)[k] for k in keys], nb, seed)
            null = []
            if "AW2" in self.results:
                c2 = self.results["AW2"]["contrasts"]
            else:
                c2 = None
            for k_i, k in enumerate(keys):
                if c2 is not None and k in set(c2["metric"]):
                    r = c2[c2["metric"] == k].iloc[0]
                    p_sh, n_sh = r["p_shuffle_two_sided"], r["n_shuffles"]
                else:
                    if not null:
                        for _ in range(self.cfg["n_within_shuffles"]):
                            sh = within_patient_shuffle(Pt["trajectories"], rng)
                            null.append(temporal_metrics(temporal_table(sh, Pt["patient_ids"], self.cfg["max_lag"])))
                    p_sh = empirical_p_two_sided(est[k_i], [n[k] for n in null])
                    n_sh = len(null)
                trows.append({"family": fam, "definition": f"{rep_t}/{d}", "metric": k, "estimate": est[k_i],
                              "patient_ci_lo": lo[k_i], "patient_ci_hi": hi[k_i],
                              "balanced_estimate": best[k_i], "balanced_ci_lo": blo[k_i], "balanced_ci_hi": bhi[k_i],
                              "p_within_patient_shuffle": p_sh, "n_shuffles": n_sh,
                              "p_floor": 1.0 / (n_sh + 1) if n_sh else np.nan})
        res["temporal"] = pd.DataFrame(trows)
        res["temporal"].to_csv(self.out / "AW4e_temporal_patient_level.csv", index=False)
        print(res["temporal"].to_string(index=False))

        rep_p, _ = self.source("prototypes")
        dfp, deltas, _, _ = self.ctx_table(self.payload(rep_p, "trained"), memo=(rep_p, "trained"))
        w6 = ctx.analysis_w6_transition_vectors(dfp, deltas, str(out))
        orig_w6 = pd.read_csv(w6["csv"])
        labels = dfp["class_transition"].astype(str).to_numpy()
        gp = dfp["patient_hash"].astype(str).to_numpy()
        D = np.asarray(deltas, float)
        counts = Counter(labels)
        kept = [lab for lab, n in counts.items() if n >= self.cfg["min_transition_count"]]
        test = prototype_within_patient_test(labels, D, gp, kept, self.cfg["n_perm_prototypes"], seed + 3,
                                             ctx.cosine_alignment_to_prototype)
        prow = []
        for lab in sorted(kept, key=lambda z: -counts[z]):
            ii = np.where(labels == lab)[0]
            per_pat = pd.DataFrame(D[ii]).groupby(gp[ii]).mean().to_numpy()
            o = orig_w6[orig_w6["class_transition"] == lab]
            t_ = test[lab]
            prow.append({"class_transition": lab, "n": counts[lab], "n_patients": int(len(np.unique(gp[ii]))),
                         "prototype_norm": t_["norm"], "mean_alignment": t_["align"],
                         "p_norm_original_random_subset": float(o["prototype_norm_p"].iloc[0]) if len(o) else np.nan,
                         "p_align_original_random_subset": float(o["alignment_p"].iloc[0]) if len(o) else np.nan,
                         "null_norm_within_patient_mean": t_["null_norm_mean"],
                         "p_norm_within_patient_label_perm": t_["p_norm"],
                         "null_align_within_patient_mean": t_["null_align_mean"],
                         "p_align_within_patient_label_perm": t_["p_align"],
                         "balanced_prototype_norm": float(np.linalg.norm(per_pat.mean(axis=0))),
                         "n_perm": self.cfg["n_perm_prototypes"]})
        res["prototypes"] = pd.DataFrame(prow)
        res["prototypes"].to_csv(self.out / "AW4f_prototypes_patient_level.csv", index=False)
        print(res["prototypes"].head(10).to_string(index=False))

        rep_m, _ = self.source("matched")
        dfm = self.ctx_table(self.payload(rep_m, "trained"), memo=(rep_m, "trained"))[0]
        w7 = ctx.analysis_w7_matching(dfm, str(out))
        pairs = pd.read_csv(w7["pairs_csv"])
        orig_w7 = pd.read_csv(w7["effects_csv"])
        gm = pairs["treated_patient_hash"].astype(str).to_numpy()
        wm = balanced_weights(gm)
        mrows = []
        for outc in ["latent_step", "future_disp_lag", "future_dir_cos_lag"]:
            v = pd.to_numeric(pairs[f"diff_{outc}"], errors="coerce").to_numpy(float)
            est, lo, hi, _ = cluster_bootstrap(gm, lambda i, v=v: np.nanmean(v[i]), nb, seed)
            best, blo, bhi, _ = cluster_bootstrap(
                gm, lambda i, v=v: np.nansum(wm[i] * np.nan_to_num(v[i])) / np.sum(wm[i] * np.isfinite(v[i])), nb, seed)
            o = orig_w7[orig_w7["outcome"] == outc]
            mrows.append({"outcome": outc, "mean_diff": est,
                          "pair_ci_lo_original": float(o["ci_lo"].iloc[0]) if len(o) else np.nan,
                          "pair_ci_hi_original": float(o["ci_hi"].iloc[0]) if len(o) else np.nan,
                          "patient_ci_lo": lo, "patient_ci_hi": hi, "balanced_mean_diff": best,
                          "balanced_ci_lo": blo, "balanced_ci_hi": bhi,
                          "n_pairs": int(np.isfinite(v).sum()), "n_treated_patients": int(len(np.unique(gm)))})
        res["matched"] = pd.DataFrame(mrows)
        res["matched"].to_csv(self.out / "AW4g_matched_patient_level.csv", index=False)

        lengths = np.array([len(t) for t in P["trajectories"]])
        tr_per = lengths - 1
        top = tr_per >= np.quantile(tr_per, 0.9)
        res["lengths"] = {"n_patients": int(len(lengths)), "T_median": float(np.median(lengths)),
                          "T_iqr": [float(np.quantile(lengths, .25)), float(np.quantile(lengths, .75))],
                          "T_max": int(lengths.max()), "T_min": int(lengths.min()),
                          "share_transitions_from_longest_decile_patients": float(tr_per[top].sum() / tr_per.sum()),
                          "share_patients_in_longest_decile": float(top.mean())}
        print(f"  trajectory lengths: {res['lengths']}")
        self.results["AW4"] = res

    def block_AW5(self):
        banner("AW5 · MAIN RESULTS ON ALL / TRAINING / HELD-OUT PATIENTS (80/20 BY DATASET INDEX)")
        out = self.dir("AW5_heldout")
        ctx = self.m["ctx"]
        split = self.split_info()
        nb, seed = self.cfg["n_boot"], self.cfg["seed"]
        rows = []

        def keys_for(P, which):
            ks = [str(p) for p in P["patient_ids"]]
            if which == "all":
                return ks
            return [k for k in ks if self.split_of(k) == which]

        unmatched = {}
        for which in ["all", "train", "heldout"]:
            row = {"subset": which}
            rep, chain = self.source("spearman")
            P = self.payload(rep, "trained")
            unmatched[rep] = sum(self.split_of(p) == "unmatched" for p in P["patient_ids"])
            Ps = self.subset_payload(P, keys_for(P, which))
            row["n_patients"] = len(Ps["patient_ids"])
            df = self.rrv_table(Ps) if chain == "rrv" else self.ctx_table(Ps)[0]
            g = df["patient_hash"].astype(str).to_numpy()
            x = df["latent_step"].to_numpy(float)
            y = df["code_jaccard_distance"].to_numpy(float)
            est, lo, hi, _ = cluster_bootstrap(g, lambda i: spearman(x[i], y[i]), nb, seed)
            row.update({"n_transitions": int(len(df)), "rho_jaccard": est, "rho_ci_lo": lo, "rho_ci_hi": hi,
                        "rho_retained": spearman(x, df["n_retained_codes"]), "rho_new": spearman(x, df["n_new_codes"])})
            rep_a, _ = self.source("attribution")
            Pa = self.subset_payload(self.payload(rep_a, "trained"), keys_for(self.payload(rep_a, "trained"), which))
            dfa, deltas, _, _ = self.ctx_table(Pa)
            work, preds = w5_design(dfa)
            j = preds.index("code_jaccard_distance")
            nbs = self.cfg["n_boot_attribution_subsets"]
            lin = ctx.patient_block_bootstrap_coefficients(work, preds, "latent_step", "linear", n_boot=nbs)
            log = ctx.patient_block_bootstrap_coefficients(work, preds, "is_large_jump", "logistic", n_boot=nbs)
            row.update({"beta_jaccard": lin[j]["coef"], "beta_ci_lo": lin[j]["ci_lo"], "beta_ci_hi": lin[j]["ci_hi"],
                        "logor_jaccard": log[j]["coef"], "logor_ci_lo": log[j]["ci_lo"], "logor_ci_hi": log[j]["ci_hi"]})
            for c in ["n_codes_target", "code_jaccard_distance"]:
                row[f"large_{c}"] = float(pd.to_numeric(dfa.loc[dfa["is_large_jump"] == 1, c]).mean())
                row[f"small_{c}"] = float(pd.to_numeric(dfa.loc[dfa["is_small_jump"] == 1, c]).mean())
            labels = dfa["class_transition"].astype(str).to_numpy()
            labs = [l for l in ["AMB→PRENC", "EMER→AMB", "AMB→IMP"] if (labels == l).sum() >= 2]
            test = prototype_within_patient_test(labels, np.asarray(deltas, float),
                                                 dfa["patient_hash"].astype(str).to_numpy(), labs,
                                                 self.cfg["n_perm_prototypes"], seed + 8,
                                                 ctx.cosine_alignment_to_prototype)
            for lab in labs:
                row.update({f"proto_n_{lab}": int((labels == lab).sum()), f"proto_norm_{lab}": test[lab]["norm"],
                            f"proto_norm_p_within_{lab}": test[lab]["p_norm"],
                            f"proto_align_{lab}": test[lab]["align"],
                            f"proto_align_p_within_{lab}": test[lab]["p_align"]})
            rep_c, _ = self.source("class_change")
            Pc = self.subset_payload(self.payload(rep_c, "trained"), keys_for(self.payload(rep_c, "trained"), which))
            recs, light, ql, qs = self.rr2_records(Pc)
            del recs
            jump, ch = light["jump"].to_numpy(float), light["class_change"].to_numpy(float)
            a, c = ch[jump >= ql].sum(), ch[jump <= qs].sum()
            b, d = (jump >= ql).sum() - a, (jump <= qs).sum() - c
            row.update({"p_change_large": a / max(a + b, 1), "p_change_small": c / max(c + d, 1),
                        "or_change": ((a + .5) * (d + .5)) / ((b + .5) * (c + .5))})
            for fam in ["persistence", "direction"]:
                rep_t, dfn = self.source(fam)
                Pt = self.subset_payload(self.payload(rep_t, "trained"), keys_for(self.payload(rep_t, "trained"), which))
                tab = temporal_table(Pt["trajectories"], Pt["patient_ids"], self.cfg["max_lag"])
                keys = TEMPORAL_KEYS[dfn]
                e, l_, h_, _ = cluster_bootstrap(tab["key"], lambda i: [temporal_metrics(tab, i)[k] for k in keys], nb, seed)
                rng = np.random.default_rng(seed + 4)
                null = [temporal_metrics(temporal_table(within_patient_shuffle(Pt["trajectories"], rng),
                                                        Pt["patient_ids"], self.cfg["max_lag"]))
                        for _ in range(self.cfg["n_within_shuffles"])]
                for k_i, k in enumerate(keys):
                    nm, nsd, z = z_against(e[k_i], [n[k] for n in null])
                    row.update({k: e[k_i], f"{k}_ci": [l_[k_i], h_[k_i]], f"{k}_shuffle_mean": nm,
                                f"{k}_shuffle_sd": nsd, f"{k}_z_vs_shuffle": z,
                                f"{k}_p_shuffle": empirical_p_two_sided(e[k_i], [n[k] for n in null])})
            rep_l, meth = self.source("lyapunov")
            Pl = self.subset_payload(self.payload(rep_l, "trained"), keys_for(self.payload(rep_l, "trained"), which))
            lam = self.lyapunov(Pl["trajectories"], meth, out / f"lyap_{which}")
            rng = np.random.default_rng(seed + 5)
            lnull = [self.lyapunov(within_patient_shuffle(Pl["trajectories"], rng), meth, out / f"lyap_{which}_shuffle")
                     for _ in range(self.cfg["n_within_shuffles_lyapunov"])]
            nm, nsd, z = z_against(lam, lnull)
            row.update({"lyapunov": lam, "lyapunov_shuffle_mean": nm, "lyapunov_shuffle_sd": nsd,
                        "lyapunov_z_vs_shuffle": z})
            rows.append(row)
            print(f"  {which:8s} n={row['n_patients']:5d}  rho_J={fmt(row['rho_jaccard'], 4)} "
                  f"beta_J={fmt(row['beta_jaccard'])}  lyap={fmt(lam)}")
        df_out = pd.DataFrame(rows)
        df_out.to_csv(self.out / "AW5_all_train_heldout.csv", index=False)
        self.results["AW5"] = {"table": df_out, "n_dataset": split["n_dataset"], "cutoff": split["cutoff"],
                               "unmatched_patients": unmatched,
                               "thresholds": "large/small thresholds recomputed within each subset"}

    def block_AW6(self):
        banner("AW6 · RECONSTRUCTION ON TRAINING vs HELD-OUT, LOSS TERMS, POSTERIOR DIAGNOSTICS")
        import torch
        from scipy.stats import rankdata
        from torch_geometric.loader import DataLoader
        b = self.bundle("rrv")
        model, ds, device = b["model"], b["dataset"], b["device"]
        model.eval()
        split = self.split_info()
        pid_of_index = {i: pid for pid, i in self.split_map()["index_by_pid"].items()}
        ex = self.excluded()
        hsh = self.m["rrv"].stable_hash
        cohort = {str(p) for p in self.payload("rrv", "trained")["patient_ids"]}
        label_to_idx = {v: k for k, v in ds.id_to_labels_map.items()}
        k_top = self.cfg["aw6_topk"]

        def lv(v):
            return (v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v))).float().to(device).view(-1)

        freq, n_enc = None, 0
        for i in range(len(ds)):
            if self.split_of(pid_of_index.get(i)) != "train":
                continue
            gid_meta = ds.meta[int(ds[i].meta_id.view(-1)[0].item())]
            for _, vec in gid_meta.get("y_hat_batch_all_encs", {}).items():
                v = lv(vec).cpu().numpy()
                freq = v.copy() if freq is None else freq + v
                n_enc += 1
        freq = freq / max(n_enc, 1)

        def rank_metrics(scores, target):
            pos = target > 0.5
            npos, n = int(pos.sum()), len(target)
            if npos == 0 or npos == n:
                return None
            order = np.argsort(-scores, kind="stable")
            hits = pos[order].astype(float)
            cum = np.cumsum(hits)
            ap = float(np.sum((cum / np.arange(1, n + 1)) * hits) / npos)
            r = rankdata(scores)
            auc = float((r[pos].sum() - npos * (npos + 1) / 2) / (npos * (n - npos)))
            return {"auroc": auc, "ap": ap, "r_precision": float(hits[:npos].mean()),
                    f"recall_at_{k_top}": float(hits[:k_top].sum() / npos)}

        loader = DataLoader(ds, batch_size=1, shuffle=False)
        prow, erow, mus, logstds = [], [], [], []
        devnull = open(os.devnull, "w")
        maxp = self.cfg["aw6_max_patients"]
        for i, data in enumerate(loader):
            if maxp is not None and i >= maxp:
                break
            try:
                data = data.to(device)
                gid = int(data.meta_id.view(-1)[0].item())
                meta = ds.meta[gid]
                pid = str(meta.get("id", meta.get("patient_id", gid)))
                if hsh(pid) in ex:
                    continue
                part = self.split_of(pid)
                with torch.no_grad(), contextlib.redirect_stdout(devnull):
                    loss, recon, kl, feat = model.loss(data, data.batch, data.graph_label, None,
                                                       beta=self.cfg["aw6_beta_eval"],
                                                       lambda_feat=self.cfg["aw6_lambda_feat"],
                                                       dataset=ds, label_map=label_to_idx)
                    mu_pool, logstd_pool, _, _ = model.encoder(data.x, data.edge_index, data, data.batch,
                                                               context=None, dataset=ds)
                    mus.append(mu_pool[0].cpu().numpy())
                    logstds.append(logstd_pool[0].cpu().numpy())
                    z_patient = mu_pool[0].squeeze()
                    h_haz = model.init_hazard_mlp(mu_pool[0])
                    h_str = model.init_structure_mlp(mu_pool[0])
                    enc_list = list(meta["y_hat_batch_all_encs"].items())
                    nE = len(enc_list)
                    haz_p, haz_t = [], []
                    prev = None
                    for s in range(nE + 1):
                        if s % 5 == 0 and s > 0:
                            h_str = h_str + 0.3 * z_patient
                        p_end = model.compute_hazard(h_haz, s + 1)
                        haz_p.append(float(p_end))
                        haz_t.append(float(s == nE))
                        if s >= nE:
                            break
                        label_emb = (torch.zeros(model.encoder.latent_dim, device=device) if s == 0
                                     else model.label_embedding(lv(enc_list[s - 1][1])))
                        x_node = model.decoder_step_token + label_emb + z_patient
                        hh, _ = model.hazard_gru(x_node.unsqueeze(0).unsqueeze(0), h_haz.unsqueeze(0).unsqueeze(0))
                        h_haz = model.hazard_gru_norm(hh).squeeze(0).squeeze(0)
                        hs, _ = model.structure_gru(x_node.unsqueeze(0).unsqueeze(0), h_str.unsqueeze(0).unsqueeze(0))
                        h_str = model.structure_gru_norm(hs).squeeze(0).squeeze(0)
                        logits = model.label_mlp(torch.cat([h_str, z_patient], dim=-1))
                        tgt = lv(enc_list[s][1]).cpu().numpy()
                        sc = torch.sigmoid(logits).cpu().numpy().reshape(-1)
                        for name, scores in [("model", sc), ("frequency_baseline", freq + 0.0),
                                             ("copy_previous_baseline",
                                              (prev if prev is not None else np.zeros_like(freq)) + 1e-6 * freq)]:
                            mtr = rank_metrics(np.asarray(scores, float), tgt)
                            if mtr:
                                mtr.update({"patient_id": pid, "split": part, "in_analytic_cohort": pid in cohort,
                                            "predictor": name, "step": s})
                                erow.append(mtr)
                        prev = tgt
                    haz_auc = np.nan
                    if 0 < sum(haz_t) < len(haz_t):
                        r = rankdata(haz_p)
                        pos = np.asarray(haz_t) > 0.5
                        haz_auc = float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (len(pos) - pos.sum())))
                prow.append({"patient_id": pid, "dataset_index": i, "split": part, "in_analytic_cohort": pid in cohort,
                             "n_encounters": nE, "loss_total": float(loss), "loss_feature": float(feat),
                             "kl": float(kl), "recon_adjacency_avg_returned": float(recon),
                             "hazard_end_auroc_within_patient": haz_auc,
                             "hazard_p_end_at_true_end": haz_p[-1] if haz_p else np.nan})
            except Exception as e:
                if len(self.errors.get("AW6_patients", [])) < 5:
                    self.errors.setdefault("AW6_patients", []).append(f"idx {i}: {type(e).__name__}: {e}")
        devnull.close()
        pdf_ = pd.DataFrame(prow)
        edf = pd.DataFrame(erow)
        pdf_.to_csv(self.out / "AW6_per_patient_loss.csv", index=False)
        if len(edf):
            edf.drop(columns=["patient_id"]).to_csv(self.out / "AW6_per_encounter_reconstruction.csv.gz",
                                                    index=False, compression="gzip")

        summ = []
        metric_cols = ["auroc", "ap", "r_precision", f"recall_at_{k_top}"]
        for coh_name, coh_mask in [("all_dataset", None), ("analytic_cohort", True)]:
            for part in ["train", "heldout"]:
                sub = edf[(edf["split"] == part)] if len(edf) else edf
                if coh_mask is not None and len(sub):
                    sub = sub[sub["in_analytic_cohort"]]
                for pred in ["model", "frequency_baseline", "copy_previous_baseline"]:
                    s2 = sub[sub["predictor"] == pred] if len(sub) else sub
                    if not len(s2):
                        continue
                    pm = s2.groupby("patient_id")[metric_cols].mean()
                    row = {"cohort": coh_name, "split": part, "predictor": pred,
                           "n_patients": int(len(pm)), "n_encounters": int(len(s2))}
                    for mc in metric_cols:
                        row[f"{mc}_mean_encounter"] = float(s2[mc].mean())
                        row[f"{mc}_mean_patient"] = float(pm[mc].mean())
                    summ.append(row)
                pp = pdf_[pdf_["split"] == part]
                if coh_mask is not None:
                    pp = pp[pp["in_analytic_cohort"]]
                summ.append({"cohort": coh_name, "split": part, "predictor": "objective (model.loss)",
                             "n_patients": int(len(pp)), "loss_total_mean": float(pp["loss_total"].mean()),
                             "loss_feature_mean": float(pp["loss_feature"].mean()), "kl_mean": float(pp["kl"].mean()),
                             "loss_feature_per_encounter_mean": float((pp["loss_feature"] / (pp["n_encounters"] + 1)).mean()),
                             "hazard_end_auroc_mean": float(pp["hazard_end_auroc_within_patient"].mean())})
        summ_df = pd.DataFrame(summ)
        summ_df.to_csv(self.out / "AW6_reconstruction_summary.csv", index=False)

        diffs = []
        if len(edf):
            sm_ = edf[(edf["predictor"] == "model") & (edf["in_analytic_cohort"])]
            pm = sm_.groupby(["patient_id", "split"])[metric_cols].mean().reset_index()
            rng = np.random.default_rng(self.cfg["seed"] + 6)
            for mc in metric_cols:
                a = pm.loc[pm["split"] == "train", mc].to_numpy(float)
                c = pm.loc[pm["split"] == "heldout", mc].to_numpy(float)
                if len(a) and len(c):
                    bs = [rng.choice(a, len(a)).mean() - rng.choice(c, len(c)).mean() for _ in range(self.cfg["n_boot"])]
                    diffs.append({"metric": mc, "train_mean": a.mean(), "heldout_mean": c.mean(),
                                  "train_minus_heldout": a.mean() - c.mean(),
                                  "patient_ci_lo": np.percentile(bs, 2.5), "patient_ci_hi": np.percentile(bs, 97.5)})
        diff_df = pd.DataFrame(diffs)
        diff_df.to_csv(self.out / "AW6_train_minus_heldout.csv", index=False)

        post = {}
        if mus:
            MU, LS = np.vstack(mus), np.vstack(logstds)
            var = np.exp(2 * LS)
            kl_dim = (-0.5 * (1 + 2 * LS - MU ** 2 - var)).mean(axis=0)
            post = {"n_patients": int(MU.shape[0]), "latent_dim": int(MU.shape[1]),
                    "mean_posterior_sd": float(np.exp(LS).mean()), "median_posterior_sd": float(np.median(np.exp(LS))),
                    "share_logstd_at_lower_clamp_-5": float((LS <= -4.999).mean()),
                    "share_logstd_at_upper_clamp_2": float((LS >= 1.999).mean()),
                    "kl_per_patient_mean": float(kl_dim.sum()), "kl_per_dim_mean": float(kl_dim.mean()),
                    "kl_per_dim_max": float(kl_dim.max()),
                    "active_units_var_mu_gt_0.01": int((MU.var(axis=0) > 0.01).sum()),
                    "between_patient_var_mu_mean": float(MU.var(axis=0).mean())}
            pd.DataFrame({"dim": np.arange(MU.shape[1]), "kl_mean": kl_dim, "var_mu": MU.var(axis=0),
                          "mean_sd": np.exp(LS).mean(axis=0)}).to_csv(self.out / "AW6_posterior_per_dim.csv", index=False)
        print(summ_df.to_string(index=False))
        print(f"  posterior: {post}")
        self.results["AW6"] = {
            "summary": summ_df, "train_minus_heldout": diff_df, "posterior": post,
            "loss_definition": (
                "As implemented (GVAE_paris_experi_loss_skip.ConditionalVGAE.loss, train_step_pyg): "
                "L = lambda_feat * L_feat + beta * KL. lambda_feat is the 'prior weight' (lambda_prior=5 passed to "
                "train_step_pyg). L_feat = sum over encounters of [BCE(hazard p_end, is_last) + "
                "FocalLoss(alpha=0.25, gamma=1; successor code multi-label logits) + BCE(edge scores within "
                "encounter subgraph)], plus the hazard term for the END step. KL = KL(q(z_pool|G) || N(0,I)) of the "
                "pooled patient posterior (summed over dims, averaged over graphs). beta follows a cyclic schedule "
                "(4 cycles, ratio 0.5, 0 -> 0.005). Gradient clipping max_norm=0.5."),
            "trajectory_vs_posterior": (
                "Trajectories z_t are the encoder-GRU hidden states (extract_encoder_gru_trajectory), i.e. upstream of "
                "the variational readout; they are deterministic functions of the input. The KL term acts on the pooled "
                "posterior q(z_pool|G) only."),
            "eval_setting": f"eval mode (posterior mean), beta={self.cfg['aw6_beta_eval']}, "
                            f"lambda_feat={self.cfg['aw6_lambda_feat']}; split n={split['n_dataset']}, "
                            f"cutoff={split['cutoff']} (dataset without patients <18)",
        }

    def block_AW7(self):
        banner("AW7 · ENRICHED CODES (ORIGINAL ANALYSIS C) + SAMPLE OF LARGE UPDATES FOR CLINICIAN REVIEW")
        out = self.dir("AW7_clinical_mapping")
        P = self.payload("rrv", "trained")
        dfr = self.rrv_table(P)
        sem = self.m["rrv"].analysis_large_jump_semantics(dfr, str(out), self.rrv_cfg)
        added = pd.DataFrame(sem.get("added_enrichment_top20", []))
        reviewer_context = {
            "OPS_3_76": "reviewer AW7: radionuclide probe measurements, e.g. sentinel lymph node detection",
            "OPS_5_40": "reviewer AW7: lymphatic tissue surgery",
            "OPS_5_89": "reviewer AW7: skin surgery",
            "OPS_5_90": "reviewer AW7: skin reconstruction",
            "Z12": "reviewer AW7: screening episodes",
        }
        if len(added):
            added["reviewer_suggested_context"] = added["code"].map(reviewer_context).fillna("")
            added["official_catalogue_title_TO_FILL"] = ""
            added.to_csv(self.out / "AW7_enriched_added_codes_mapping_template.csv", index=False)
        large = dfr[dfr["is_large_jump"]].copy()
        rng = np.random.default_rng(self.cfg["seed"] + 7)
        one_per_pat = large.groupby("patient_hash", group_keys=False).apply(
            lambda g: g.sample(1, random_state=int(rng.integers(0, 2**31 - 1))))
        n = min(self.cfg["aw7_sample_size"], len(one_per_pat))
        sample = one_per_pat.sample(n, random_state=self.cfg["seed"]).copy()
        sample["sample_id"] = [f"R2-{k + 1:03d}" for k in range(n)]
        keep = ["sample_id", "patient_hash", "t", "time_delta_days", "latent_step_decile",
                "source_encounter_type", "target_encounter_type", "code_jaccard_distance",
                "added_codes", "dropped_codes", "retained_codes"]
        sample = sample[[c for c in keep if c in sample.columns]]
        for c in ["clinician_episode_label", "clinician_plausible_care_step_yes_no", "clinician_comment"]:
            sample[c] = ""
        sample.to_csv(self.out / "AW7_large_update_sample_for_clinician_review.csv", index=False)
        print(f"  sample sheet: {n} large-update transitions, one per patient")
        self.results["AW7"] = {"n_sample": int(n), "enriched_added_codes": added}

    def block_AW8(self):
        banner("AW8 · PATIENTS YOUNGER THAN 18: EXCLUSION")
        rrv = self.m["rrv"]
        d = self.demo_rows()
        thr = self.cfg["min_age_years"]
        age = pd.to_numeric(d["age"], errors="coerce")
        P_full = self.payload("rrv", "trained", filtered=False)
        full = {rrv.stable_hash(p) for p in P_full["patient_ids"]}
        ex_rows = d[(age < thr) & d["patient_hash"].astype(str).isin(full)]
        P_clean = self.payload("rrv", "trained")
        left = {rrv.stable_hash(p) for p in P_clean["patient_ids"]} & set(d.loc[age < thr, "patient_hash"].astype(str))
        self.results["AW8_exclusion"] = {
            "exclusion_active": bool(self.cfg.get("exclude_minors", False)), "threshold_years": thr,
            "n_files_with_age_below_threshold": int((age < thr).sum()),
            "n_excluded_from_analytic_cohort": int(len(ex_rows)),
            "ages_excluded": sorted(age[ex_rows.index].tolist()),
            "n_patients_before": len(P_full["patient_ids"]), "n_patients_after": len(P_clean["patient_ids"]),
            "n_states_before": int(sum(len(t) for t in P_full["trajectories"])),
            "n_states_after": int(sum(len(t) for t in P_clean["trajectories"])),
            "n_below_threshold_remaining": int(len(left)),
            "n_age_missing_in_files": int(age.isna().sum()),
        }
        print(f"  exclusion: {self.results['AW8_exclusion']}")
        P = P_clean
        selected = {rrv.stable_hash(p) for p in P["patient_ids"]}
        raw_dir = os.path.join(self.bundle("rrv")["data_path"] or self.pipe_cfg["data_path_fallback"], "raw")
        ages, n_scanned = [], 0
        for path in rrv.iter_raw_json_files(raw_dir, None):
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            res = rrv.validate_patient_json_obj(obj, os.path.basename(path), self.rrv_cfg.get("setting_tokens", []))
            n_scanned += 1
            if not isinstance(res, tuple) or res[0] is None:
                continue
            row = res[0]
            if row.get("patient_hash") in selected:
                try:
                    ages.append(float(row.get("age")))
                except Exception:
                    ages.append(np.nan)
        a = np.asarray(ages, float)
        thr = self.cfg["aw8_age_threshold"]
        res = {"n_matched": int(len(a)), "n_age_missing": int(np.isnan(a).sum()),
               "n_under_threshold": int(np.sum(a < thr)), "threshold": thr,
               "ages_under_threshold": sorted(a[a < thr].tolist()), "min_age": float(np.nanmin(a)) if len(a) else np.nan,
               "note": "age as stored in demographics (reference date as defined by the data export)"}
        print(f"  {res}")
        self.results["AW8"] = res

    def block_P(self):
        """NEW: every number reported in the manuscript outside the AW blocks,
        recomputed with the ORIGINAL functions. 'submitted_cohort' = same code on
        the cohort as submitted (reproduction check), 'without_minors' = cohort
        without patients younger than CONFIG['min_age_years']."""
        banner("P · MANUSCRIPT NUMBERS RECOMPUTED WITHOUT PATIENTS YOUNGER THAN 18")
        rrv, pipe, meta = self.m["rrv"], self.m["pipe"], self.m["meta"]
        out = self.dir("P_manuscript")
        rows, sources = [], {}

        def num(v):
            try:
                v = float(v)
                return v if np.isfinite(v) else np.nan
            except Exception:
                return np.nan

        def put(section, key, clean, submitted=np.nan, source=""):
            c, sub = num(clean), num(submitted)
            rows.append({"section": section, "key": key, "manuscript": MANUSCRIPT.get(key, np.nan),
                         "submitted_cohort": sub, "without_minors": c,
                         "delta_without_minus_submitted": c - sub if np.isfinite(c) and np.isfinite(sub) else np.nan,
                         "source": source})

        def tag_dir(*parts):
            return str(self.dir("/".join(["P_manuscript"] + list(parts))))

        t1 = self.opt("t1")
        demo = self.demo_rows().copy()
        demo["patient_hash"] = demo["patient_hash"].astype(str)
        n_dup = int(demo["patient_hash"].duplicated().sum())
        demo = demo.drop_duplicates("patient_hash", keep="first")
        V = {}
        for tag, filt in [("submitted", False), ("clean", True)]:
            P = self.payload("rrv", "trained", filtered=filt)
            n_an = {rrv.stable_hash(pid): len(t) for pid, t in zip(P["patient_ids"], P["trajectories"])}
            df = demo[demo["patient_hash"].isin(n_an)].copy()
            df["n_analyzed_encounters"] = df["patient_hash"].map(n_an)
            df["sex_normalized"] = df["sex"].map(t1.normalize_sex)
            df["state_normalized"] = df["state"].map(t1.normalize_state)
            for c in ["age", "n_nodes", "n_edges", "n_encounter_nodes", "n_condition_nodes", "n_procedure_nodes",
                      "n_missing_codes", "n_invalid_edges", "schema_error_count", "n_analyzed_encounters"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            st = pd.to_datetime(df["raw_first_date"], errors="coerce").min()
            en = pd.to_datetime(df["raw_last_date"], errors="coerce").max()
            st = None if pd.isna(st) else st.to_pydatetime()
            en = None if pd.isna(en) else en.to_pydatetime()
            table = t1.make_table_rows(df, st, en, t1.CONFIG["named_regions"], t1.CONFIG["include_procedures"])
            table.to_csv(self.out / f"P_table1_{tag}.csv", index=False)
            df.drop(columns=["patient_reference", "source_file"], errors="ignore").to_csv(
                Path(tag_dir("table1")) / f"per_patient_{tag}.csv", index=False)
            age = df["age"].dropna()
            v = {"n_patients": len(P["patient_ids"]), "n_matched_raw": len(df),
                 "n_unmatched_raw": len(set(n_an) - set(df["patient_hash"])),
                 "n_states": int(sum(len(t) for t in P["trajectories"])),
                 "n_transitions": int(sum(len(t) - 1 for t in P["trajectories"])),
                 "age_mean": age.mean(), "age_sd": age.std(ddof=1), "age_median": age.median(),
                 "age_min": age.min(), "age_max": age.max(),
                 "n_female": int((df["sex_normalized"] == "Female").sum()),
                 "n_male": int((df["sex_normalized"] == "Male").sum()),
                 "study_start_year": st.year if st else np.nan, "study_end_year": en.year if en else np.nan}
            sc = df["state_normalized"].value_counts()
            for reg in list(t1.CONFIG["named_regions"]) + ["None"]:
                v[f"region_{reg}"] = int(sc.get(reg, 0))
            v["region_Other"] = int(sum(c for k, c in sc.items() if k not in set(t1.CONFIG["named_regions"]) | {"None"}))
            for col, key in [("n_analyzed_encounters", "states"), ("n_encounter_nodes", "encounter_resources"),
                             ("n_condition_nodes", "conditions"), ("n_procedure_nodes", "procedures")]:
                x = df[col].dropna()
                v[f"{key}_median"], v[f"{key}_q1"], v[f"{key}_q3"] = x.median(), x.quantile(0.25), x.quantile(0.75)
            v["graph_nodes"] = df["n_nodes"].sum()
            v["graph_edges"] = df["n_edges"].sum()
            v["encounter_nodes"] = df["n_encounter_nodes"].sum()
            v["missing_code_rate_pct"] = 100.0 * df["n_missing_codes"].sum() / max(df["n_nodes"].sum(), 1)
            v["schema_error_patients"] = int((df["schema_error_count"] > 0).sum())
            v["invalid_edges"] = df["n_invalid_edges"].sum()
            cnt, ent = Counter(), []
            for recs in P["encounter_records"]:
                for r in recs:
                    codes = [c for c in r.get("unique_codes", r.get("codes", [])) if rrv.is_real_code(c)]
                    cnt.update(codes)
                    ent.append(rrv.shannon_entropy(Counter(codes)))
            v["n_token_records"] = len(ent)
            v["n_unique_tokens"] = len(cnt)
            v["mean_encounter_entropy"] = float(np.mean(ent)) if ent else np.nan
            pd.DataFrame(cnt.most_common(30), columns=["code", "count"]).to_csv(
                Path(tag_dir("tokens")) / f"top_tokens_{tag}.csv", index=False)
            V[tag] = v
        allf = demo.copy()
        for c in ["n_nodes", "n_edges", "n_encounter_nodes", "n_missing_codes"]:
            allf[c] = pd.to_numeric(allf[c], errors="coerce")
        V["submitted"]["files_total"] = len(allf)
        V["clean"]["files_total"] = int((pd.to_numeric(allf["age"], errors="coerce") >= self.cfg["min_age_years"]).sum()
                                        + pd.to_numeric(allf["age"], errors="coerce").isna().sum())
        for k in V["clean"]:
            sec = ("cohort" if k in ("n_patients", "n_states", "n_transitions", "n_matched_raw", "n_unmatched_raw",
                                     "files_total") else
                   "table2" if k in ("graph_nodes", "graph_edges", "encounter_nodes", "missing_code_rate_pct",
                                     "schema_error_patients", "invalid_edges") else
                   "tokens" if k in ("n_token_records", "n_unique_tokens", "mean_encounter_entropy") else "table1")
            put(sec, k, V["clean"][k], V["submitted"].get(k), "t1.make_table_rows / rrv.validate_patient_json_obj"
                if sec in ("table1", "table2") else "rrv")
        put("cohort", "n_duplicate_hashes_in_raw", n_dup, n_dup, "rrv.validate_patient_json_obj")

        Pc = self.payload("rrv", "trained")
        summ, dfv, corr = rrv.analysis_code_transition_validation(Pc["trajectories"], Pc["encounter_records"],
                                                                  tag_dir("code_transition_validation"),
                                                                  self.rrv_cfg)
        for a, metric in [("rho_jaccard", "code_jaccard_distance"), ("rho_retained", "n_retained_codes"),
                          ("rho_new", "n_new_codes")]:
            r = corr[corr["metric"] == metric]
            if len(r):
                put("spearman", a, r["spearman_r"].iloc[0], source="rrv.analysis_code_transition_validation")
                put("spearman", f"{a}_transition_ci_lo", r["spearman_ci95_lo"].iloc[0],
                    source="rrv.analysis_code_transition_validation")
                put("spearman", f"{a}_transition_ci_hi", r["spearman_ci95_hi"].iloc[0],
                    source="rrv.analysis_code_transition_validation")
        put("spearman", "n_transitions_validation", len(dfv), source="rrv.analysis_code_transition_validation")

        def phase_values(trajs, d):
            v = {}
            pca, _, _, _ = pipe.analysis_phasespace(trajs, d, self.pipe_cfg)
            evr = pca.explained_variance_ratio_
            v["cumvar2"], v["cumvar5"], v["cumvar10"] = evr[:2].sum(), evr[:5].sum(), evr[:10].sum()
            eig = pipe.analysis_eigenstructure(trajs, d)
            v["D_eff"], v["n90"] = eig["D_eff"], eig["n90"]
            return v, pca

        def diag_values(trajs, d):
            r = pipe.analysis_phase_diagrams(trajs, d, self.pipe_cfg)
            return {"n_minima": r["n_minima"], "mean_speed": r["mean_speed"], "max_speed": r["max_speed"]}

        def dwell_k5(trajs):
            return meta.dwell_stats(meta.fit_regimes(trajs, meta.K_REGIMES), meta.K_REGIMES)["mean_dwell"]

        def pick(fam, cand):
            best, score = None, np.inf
            for rep, v in cand.items():
                diffs = [abs(v[a] - MANUSCRIPT[a]) / max(TOLERANCE.get(a, DEFAULT_TOL), 1e-9) for a in P_FAMILIES[fam]]
                ok = all(abs(v[a] - MANUSCRIPT[a]) <= TOLERANCE.get(a, DEFAULT_TOL) + 1e-12 for a in P_FAMILIES[fam])
                if ok and np.mean(diffs) < score:
                    best, score = rep, float(np.mean(diffs))
            sources[fam] = best or "pipe"
            sources[f"{fam}_reproduced"] = best is not None
            return sources[fam]

        sub_ps, sub_pd, sub_dw = {}, {}, {}
        for rep in ["rrv", "pipe"]:
            T = self.payload(rep, "trained", filtered=False)["trajectories"]
            sub_ps[rep], _ = phase_values(T, tag_dir(f"phasespace_submitted_{rep}"))
            sub_pd[rep] = diag_values(T, tag_dir(f"phasespace_submitted_{rep}"))
            sub_dw[rep] = {"dwell_k5": dwell_k5(T)}
        rep_ps, rep_pd, rep_dw = pick("phasespace", sub_ps), pick("phasediag", sub_pd), pick("dwell", sub_dw)
        Tps = self.payload(rep_ps, "trained")["trajectories"]
        cl_ps, _ = phase_values(Tps, tag_dir("phasespace_without_minors"))
        Tpd = self.payload(rep_pd, "trained")["trajectories"]
        cl_pd = diag_values(Tpd, tag_dir("phasespace_without_minors"))
        for k in P_FAMILIES["phasespace"]:
            put("phasespace", k, cl_ps[k], sub_ps[rep_ps][k], f"{rep_ps}: pipe.analysis_phasespace/eigenstructure")
        for k in P_FAMILIES["phasediag"]:
            put("phasespace", k, cl_pd[k], sub_pd[rep_pd][k], f"{rep_pd}: pipe.analysis_phase_diagrams")

        rep_g = self.source("geometry")[0]
        rr1 = self.m["rr1"]
        n_untr = max(3, int(getattr(rr1, "N_NULL_REPEATS", 10)) // 3)
        seeds = list(self.cfg["untrained_seeds"])[:n_untr]
        core_sub = rr1._core_geometry_stats(self.payload(rep_g, "trained", filtered=False)["trajectories"])
        core_cl = rr1._core_geometry_stats(self.payload(rep_g, "trained")["trajectories"])
        core_un = [rr1._core_geometry_stats(self.payload(rep_g, f"untrained_seed{s}")["trajectories"]) for s in seeds]
        put("table4", "intrinsic_dim", core_cl["intrinsic_dim"], core_sub["intrinsic_dim"], f"{rep_g}: rr1._core_geometry_stats")
        put("table4", "silhouette", core_cl["silhouette"], core_sub["silhouette"], f"{rep_g}: rr1._core_geometry_stats")
        put("table4", "untrained_intrinsic_dim", np.mean([c["intrinsic_dim"] for c in core_un]),
            source=f"{rep_g}: untrained seeds {seeds}")
        put("table4", "untrained_silhouette", np.mean([c["silhouette"] for c in core_un]),
            source=f"{rep_g}: untrained seeds {seeds}")
        put("table4", "untrained_silhouette_sd", np.std([c["silhouette"] for c in core_un]),
            source=f"{rep_g}: untrained seeds {seeds}")
        sources["geometry"] = rep_g

        fix = self.opt("fix")
        Tdw = self.payload(rep_dw, "trained")["trajectories"]
        untr = [self.payload(rep_dw, f"untrained_seed{s}")["trajectories"]
                for s in list(self.cfg["untrained_seeds"])[:int(getattr(fix, "N_UNTRAINED", 5))]]
        d5 = tag_dir("table5_robustness")
        a_rows = fix.axis_cluster_count(meta, Tdw, untr, d5)
        b_rows = fix.axis_dimensionality(meta, Tdw, untr, d5)
        c_rows = fix.axis_smoothing(meta, Tdw, untr, d5)
        try:
            fix.make_plot(a_rows, b_rows, c_rows, d5)
            fix.write_summary(a_rows, b_rows, c_rows, d5)
        except Exception as e:
            print(f"  (table 5 plot/summary skipped: {e})")
        k5 = [r for r in a_rows if int(r["k"]) == int(meta.K_REGIMES)]
        if k5:
            put("table5", "dwell_k5", k5[0]["dwell_trained"], sub_dw[rep_dw]["dwell_k5"], f"{rep_dw}: meta.fit_regimes/dwell_stats")
            put("table5", "dwell_k5_untrained", k5[0]["dwell_untr_m"], source=f"{rep_dw}: fix.axis_cluster_count")
        put("table5", "clusters_prior_sensitive", sum(bool(r["prior_sensitive"]) for r in a_rows), source="fix.axis_cluster_count")
        put("table5", "clusters_n", len(a_rows), source="fix.axis_cluster_count")
        put("table5", "clusters_exceed_shuffle", sum(bool(r["exceeds_shuffle"]) for r in a_rows), source="fix.axis_cluster_count")
        put("table5", "dims_prior_sensitive", sum(bool(r["prior_sensitive"]) for r in b_rows), source="fix.axis_dimensionality")
        put("table5", "dims_n", len(b_rows), source="fix.axis_dimensionality")
        put("table5", "dims_exceed_shuffle", sum(bool(r["exceeds_shuffle"]) for r in b_rows), source="fix.axis_dimensionality")
        put("table5", "minima_min", min(r["minima_trained"] for r in c_rows), source="fix.axis_smoothing")
        put("table5", "minima_max", max(r["minima_trained"] for r in c_rows), source="fix.axis_smoothing")
        not_ps = [str(r["pca_dim"]) for r in b_rows if not bool(r["prior_sensitive"])]
        pd.DataFrame(a_rows).to_csv(self.out / "P_table5_cluster_count.csv", index=False)
        pd.DataFrame(b_rows).to_csv(self.out / "P_table5_dimensionality.csv", index=False)
        pd.DataFrame(c_rows).to_csv(self.out / "P_table5_smoothing.csv", index=False)

        tab = pd.DataFrame(rows)
        tab.to_csv(self.out / "P_manuscript_values.csv", index=False)
        self.results["P"] = {"table": tab, "sources": sources, "table5_dims_not_prior_sensitive": not_ps,
                             "n_untrained_table4": len(seeds), "duplicate_hashes": n_dup}
        print(tab.to_string(index=False))

    def block_P2(self):
        """NEW: (1) Table 2 graph totals over all raw files (scope of the
        original schema audit, rrv.analysis_schema_audit), with and without
        patients <18. (2) Table 5 axes (meta_review_controll_fix, ORIGINAL) on
        the SUBMITTED cohort with the same untrained seeds as block P, to
        separate the effect of the exclusion from that of the untrained draws."""
        banner("P2 · TABLE 2 SCOPE AND TABLE 5 ON THE SUBMITTED COHORT (SAME UNTRAINED SEEDS)")
        meta = self.m["meta"]
        demo = self.demo_rows().copy()
        for c in ["n_nodes", "n_edges", "n_encounter_nodes", "n_missing_codes", "age"]:
            demo[c] = pd.to_numeric(demo[c], errors="coerce")
        rows = []
        for tag, d in [("all_files", demo), ("all_files_without_minors", demo[~(demo["age"] < self.cfg["min_age_years"])])]:
            rows.append({"scope": tag, "n_files": len(d), "graph_nodes": d["n_nodes"].sum(),
                         "graph_edges": d["n_edges"].sum(), "encounter_nodes": d["n_encounter_nodes"].sum(),
                         "missing_code_rate_pct": 100.0 * d["n_missing_codes"].sum() / max(d["n_nodes"].sum(), 1)})
        t2 = pd.DataFrame(rows)
        t2.to_csv(self.out / "P2_table2_all_files.csv", index=False)
        print(t2.to_string(index=False))

        self.results["P2"] = {"table2_all_files": t2}

    def original_untrained_flow(self, n):
        """NEW: replays the start of the ORIGINAL scripts dynamics_metastability_
        controls_09jul.py / meta_review_controll_fix.py / reviewer_response_
        analyses.py unchanged: fresh import of the pipeline (it seeds numpy and
        torch with 42 at import), pipe.load_model_and_data(pipe.CONFIG), trained
        extraction, then n x meta.make_untrained_trajectories in sequence. This
        gives the same untrained re-inits as the submitted Tables 4/5. Patients
        are removed only afterwards. Cached."""
        path = self.cache / f"original_flow_untrained_x{n}.pkl.gz"
        if path.is_file() and not self.cfg["force_reextract"]:
            print(f"  cache: {path.name}")
            return cache_load(path)
        tag = f"{int(time.time())}"
        pipe_f, _ = load_original_any(ORIGINAL_FILES["pipe"], self.cfg["analysis_dir"], f"orig_pipe_flow_{tag}")
        meta_f, _ = load_original_any(ORIGINAL_FILES["meta"], self.cfg["analysis_dir"], f"orig_meta_flow_{tag}")
        cfg = pipe_f.CONFIG
        if self.cfg.get("max_patients") is not None:
            cfg = dict(cfg)
            cfg["max_patients"] = self.cfg["max_patients"]
        model, dataset, device, _ = pipe_f.load_model_and_data(cfg)
        trained, pids, _ = pipe_f.extract_per_encounter_embeddings(model, dataset, device, cfg)
        untr = []
        for i in range(n):
            untr.append([np.asarray(t) for t in meta_f.make_untrained_trajectories(pipe_f, model, dataset, device, cfg)])
            print(f"  untrained re-init {i + 1}/{n} (original sequence)", flush=True)
        res = {"patient_ids": [str(x) for x in pids], "trained": [np.asarray(t) for t in trained], "untrained": untr}
        cache_save(path, res)
        return res

    def block_PU(self):
        """NEW: Table 4 (untrained intrinsic dimension / silhouette), dwell M1/M2
        and Table 5 with the ORIGINAL untrained sequence (original_untrained_flow)
        and freshly imported originals (so their module RNGs start as in the
        original runs). 'submitted' = reproduction check, 'without_minors' = new."""
        banner("PU · TABLE 4/5 AND DWELL WITH THE ORIGINAL UNTRAINED-ENCODER SEQUENCE")
        rrv, rr1 = self.m["rrv"], self.m["rr1"]
        meta0 = self.m["meta"]
        n_untr = int(getattr(meta0, "N_UNTRAINED", 5))
        fl = self.original_untrained_flow(n_untr)
        assert all(len(u) == len(fl["trained"]) for u in fl["untrained"]), "untrained/trained length mismatch"
        ex = self.excluded()
        keep = [rrv.stable_hash(p) not in ex for p in fl["patient_ids"]]
        n_rr1 = max(3, int(getattr(rr1, "N_NULL_REPEATS", 10)) // 3)
        rows, store = [], {}

        def fresh(key):
            mod, _ = load_original_any(OPTIONAL_FILES.get(key) or ORIGINAL_FILES[key], self.cfg["analysis_dir"],
                                       f"orig_{key}_fresh_{len(rows)}_{time.time_ns()}")
            return mod

        for tag, filt in [("submitted", False), ("without_minors", True)]:
            T = [t for t, k in zip(fl["trained"], keep) if k or not filt]
            U = [[t for t, k in zip(u, keep) if k or not filt] for u in fl["untrained"]]
            d = str(self.dir(f"PU_original_untrained/{tag}"))
            ct = rr1._core_geometry_stats(T)
            cu = [rr1._core_geometry_stats(u) for u in U[:n_rr1]]
            v = {"n_patients": len(T),
                 "intrinsic_dim": ct["intrinsic_dim"], "silhouette": ct["silhouette"],
                 "untrained_intrinsic_dim": float(np.mean([c["intrinsic_dim"] for c in cu])),
                 "untrained_intrinsic_dim_sd": float(np.std([c["intrinsic_dim"] for c in cu])),
                 "untrained_silhouette": float(np.mean([c["silhouette"] for c in cu])),
                 "untrained_silhouette_sd": float(np.std([c["silhouette"] for c in cu]))}
            meta_m = fresh("meta")
            m1_rows, verdict = meta_m.analysis_m1(T, U, d)
            m2_rows = meta_m.analysis_m2_k_robustness(T, U, d)
            v.update({"dwell_k5": verdict["trained_observed"], "dwell_k5_untrained": verdict["untrained_observed"],
                      "dwell_z_within": verdict["z_within"], "dwell_z_global": verdict["z_global"],
                      "dwell_z_vs_untrained": verdict["z_vs_untrained"],
                      "m2_k_z_within_gt2": sum(r[6] > 2 for r in m2_rows), "m2_k_z_untrained_gt2": sum(r[7] > 2 for r in m2_rows),
                      "m2_k_n": len(m2_rows)})
            pd.DataFrame(m2_rows, columns=["k", "trained_dwell", "within_null_mean", "within_null_sd", "untrained_mean",
                                           "untrained_sd", "z_within", "z_untrained"]).to_csv(
                self.out / f"PU_M2_{tag}.csv", index=False)
            meta_f, fix_f = fresh("meta"), fresh("fix")
            a_rows = fix_f.axis_cluster_count(meta_f, T, U, d)
            b_rows = fix_f.axis_dimensionality(meta_f, T, U, d)
            c_rows = fix_f.axis_smoothing(meta_f, T, U, d)
            for nm, rr in [("cluster_count", a_rows), ("dimensionality", b_rows), ("smoothing", c_rows)]:
                pd.DataFrame(rr).to_csv(self.out / f"PU_table5_{nm}_{tag}.csv", index=False)
            v.update({"clusters_prior_sensitive": sum(bool(r["prior_sensitive"]) for r in a_rows),
                      "clusters_exceed_shuffle": sum(bool(r["exceeds_shuffle"]) for r in a_rows), "clusters_n": len(a_rows),
                      "dims_prior_sensitive": sum(bool(r["prior_sensitive"]) for r in b_rows),
                      "dims_exceed_shuffle": sum(bool(r["exceeds_shuffle"]) for r in b_rows), "dims_n": len(b_rows),
                      "dims_not_prior_sensitive": ",".join(str(r["pca_dim"]) for r in b_rows if not bool(r["prior_sensitive"])),
                      "minima_min": min(r["minima_trained"] for r in c_rows),
                      "minima_max": max(r["minima_trained"] for r in c_rows)})
            store[tag] = v
        for k in store["submitted"]:
            rows.append({"key": k, "manuscript": MANUSCRIPT.get(k, np.nan),
                         "submitted_cohort": store["submitted"][k], "without_minors": store["without_minors"][k]})
        tab = pd.DataFrame(rows)
        tab.to_csv(self.out / "PU_values.csv", index=False)
        print(tab.to_string(index=False))
        self.results["PU"] = {"table": tab}

    def block_C(self):
        """NEW glue around the ORIGINAL recurrent_and_nongraph_ablation_controls.py
        functions: same steps as its main(), with patients younger than 18
        removed from the feature sequences before the split."""
        banner("C · MATCHED COMPONENT CONTROLS (GRAPH-GRU / GRAPH-RESET / BAG-GRU) WITHOUT PATIENTS <18")
        cc = self.opt("cc")
        ccfg = copy.deepcopy(cc.CONFIG)
        if self.cfg.get("max_patients") is not None:
            ccfg["max_patients"] = self.cfg["max_patients"]
        out = self.dir("C_component_controls")
        ckpt = self.dir("C_component_controls/checkpoints")
        cc.set_all_seeds(int(ccfg["seed"]))

        own_cache = self.cache / "cc_feature_cache_full_cohort.pt"
        orig_default = Path(self.rrv_cfg.get("output_dir", "")) / ccfg["output_subdir"] / "matched_control_feature_cache.pt"
        cands = [self.cfg.get("component_feature_cache"), own_cache, orig_default]
        path = next((Path(c) for c in cands if c and Path(c).is_file()), None)
        if path is not None and not self.cfg["force_reextract"]:
            print(f"  feature cache: {path}")
            sequences, vocab, info = cc.load_feature_cache(str(path))
        else:
            b = self.bundle("rrv")
            pcfg = copy.deepcopy(self.rrv_cfg)
            pcfg["min_encounters"] = ccfg["min_encounters"]
            pcfg["max_trajectory_length"] = ccfg["max_trajectory_length"]
            sequences, vocab, info = cc.extract_patient_sequences(self.m["rrv"], b["model"], b["dataset"],
                                                                  b["device"], pcfg, ccfg)
            cc.save_feature_cache(str(own_cache), sequences, vocab, info)
        ex = self.excluded()
        n_before = len(sequences)
        sequences = [sq for sq in sequences if str(sq.patient_hash)[:12] not in ex]
        print(f"  sequences: {n_before} -> {len(sequences)} after excluding patients <{self.cfg['min_age_years']}")

        train_idx, val_idx, test_idx, split_source = cc.split_patient_indices(sequences, ccfg)
        pd.DataFrame([{"patient_hash": sq.patient_hash,
                       "split": "train" if i in set(train_idx) else "validation" if i in set(val_idx) else "heldout",
                       "n_encounters": len(sq.records)} for i, sq in enumerate(sequences)]).to_csv(
            out / "E_split_manifest.csv", index=False)
        device = cc.resolve_device(ccfg["device"])
        variants = {"graph_gru": ("graph", "ordered"), "graph_reset": ("graph", "reset"), "bag_gru": ("bag", "ordered")}
        models, recon = {}, {}
        for name, (kind, hist) in variants.items():
            m, h, rm = cc.train_variant(name, sequences, train_idx, val_idx, test_idx, kind, hist, ccfg, device, str(ckpt))
            models[name], recon[name] = m, rm
        v_tr, v_te = {}, {}
        for name, (kind, _) in variants.items():
            v_tr[name] = cc.extract_probe_latents(models[name], sequences, train_idx, kind, device, ccfg)
            v_te[name] = cc.extract_probe_latents(models[name], sequences, test_idx, kind, device, ccfg)
        if ccfg["standardize_latents"]:
            for name in list(v_te):
                mu, sd = cc.fit_latent_standardizer(v_tr[name])
                v_tr[name] = cc.apply_latent_standardizer(v_tr[name], mu, sd)
                v_te[name] = cc.apply_latent_standardizer(v_te[name], mu, sd)
        recs = [sequences[i].records for i in test_idx]
        hashes = [sequences[i].patient_hash for i in test_idx]
        mrows = []
        for name, trajs in v_te.items():
            bundle = cc.metric_bundle(trajs, recs, hashes, ccfg)
            mrows.append({"variant": name, "n_patients": len(trajs), **bundle,
                          "test_reconstruction_bce": recon[name].get("bce", np.nan),
                          "test_topk_set_jaccard": recon[name].get("topk_set_jaccard", np.nan)})
        mdf = pd.DataFrame(mrows)
        mdf.to_csv(out / "A_variant_metrics.csv", index=False)
        lag = int(mdf.loc[mdf["variant"] == "graph_gru", "primary_lag"].iloc[0])
        crow = []
        for label, a, b2 in [("E1 graph_gru - graph_reset", "graph_gru", "graph_reset"),
                             ("E2 graph_gru - bag_gru", "graph_gru", "bag_gru")]:
            res = cc.paired_bootstrap_contrast(v_te[a], v_te[b2], recs, hashes, ccfg, lag)
            for metric, (est, lo, hi) in res.items():
                crow.append({"comparison": label, "model_a": a, "model_b": b2, "metric": metric,
                             "difference": est, "ci_lo": lo, "ci_hi": hi})
        cdf = pd.DataFrame(crow)
        cdf.to_csv(self.out / "C_pairwise_contrasts.csv", index=False)
        n_tr = int(mdf.loc[mdf["variant"] == "graph_gru", "n_transitions"].iloc[0]) if "n_transitions" in mdf \
            else int(sum(max(len(r) - 1, 0) for r in recs))
        print(cdf.to_string(index=False))
        self.results["C"] = {"metrics": mdf, "contrasts": cdf, "split_source": split_source,
                             "n_split": (len(train_idx), len(val_idx), len(test_idx)),
                             "n_heldout_transitions": n_tr, "n_sequences_before": n_before,
                             "n_sequences_after": len(sequences), "primary_lag": lag}

    def write_summary(self):
        L = []
        w = L.append
        w("JMIR AI · REVIEW ROUND 2 · NEW ANALYSES (src/analysis/review_2)")
        w("=" * 78)
        w("All numbers below come from NEW code in review_2/ that calls the ORIGINAL")
        w("analysis functions unchanged (SHA-256 of originals: R2_provenance.json).")
        w("")
        if "R" in self.results:
            R = self.results["R"]
            w("R · REPRODUCTION OF MANUSCRIPT VALUES")
            for rep, c in R["cohort"].items():
                w(f"  cohort [{rep}]: patients={c['n_patients']}  states={c['n_states']}  transitions={c['n_transitions']}")
            fam = R["families"]
            for _, r in fam.iterrows():
                w(f"  {r['family']:13s} reproduced by: {r['reproduced_by']:22s} -> used for new analyses: {r['used_for_new_analyses']}")
            chk = R["checks"]
            if len(chk):
                n_ok = int(chk.get("equal", pd.Series(dtype=bool)).fillna(False).sum())
                w(f"  equivalence NEW helper vs ORIGINAL function: {n_ok}/{len(chk)} equal (R_equivalence_checks.csv)")
            w("  full table: R_reproduction_table.csv")
            w("")
        if "AW1" in self.results:
            A = self.results["AW1"]
            w("AW1 · JACCARD-UPDATE ASSOCIATION, TRAINED vs 5 UNTRAINED RE-INITIALISATIONS")
            w(f"  untrained method: {A['untrained_method']}; sources: spearman={A['source_spearman']}, "
              f"attribution={A['source_attribution']}")
            w(f"  encoder input path: {A['input_path'].get('encoder_input', A['input_path'])}")
            for _, r in A["comparison"].iterrows():
                w(f"  {r['metric']:15s} trained={fmt(r['trained'], 4)}  untrained={fmt(r['untrained_mean'], 4)}"
                  f"±{fmt(r['untrained_sd'], 4)} [{fmt(r['untrained_min'], 4)}, {fmt(r['untrained_max'], 4)}]"
                  f"  z={fmt(r['z_vs_untrained'], 1)}  untrained/trained={fmt(r['untrained_over_trained'], 2)}")
            w("")
        if "AW2" in self.results:
            A = self.results["AW2"]
            w("AW2 · IDENTICAL CONDITIONING IN UNTRAINED ENCODERS AND WITHIN-PATIENT SHUFFLES")
            w(f"  shuffle used in the original W1/W2: {A['shuffle_type_original']}")
            w(f"  conditioning: {A['conditioning']}")
            w(f"  sources: {A['sources']}  (* = manuscript definition)")
            for _, r in A["contrasts"].iterrows():
                w(f"  {'*' if r['manuscript_definition'] else ' '} {r['metric']:13s} trained={fmt(r['trained'])}"
                  f" | untrained {fmt(r['untrained_mean'])}±{fmt(r['untrained_sd'])} z={fmt(r['z_vs_untrained'], 1)}"
                  f" | within-shuffle {fmt(r['shuffle_mean'])}±{fmt(r['shuffle_sd'])} z={fmt(r['z_vs_shuffle'], 1)}"
                  f" p={fmt_p(r['p_shuffle_two_sided'])} | learned(both |z|>2)={r['learned_rule_both_abs_z_gt_2']}")
            for _, r in A["paired"].iterrows():
                w(f"    paired patient bootstrap {r['metric']}: trained-untrained="
                  f"{fmt_ci(r['trained_minus_untrained_mean'], r['patient_boot_ci_lo'], r['patient_boot_ci_hi'])}")
            w("")
        if "AW3" in self.results:
            A = self.results["AW3"]
            d = A["distribution"]
            w("AW3 · TIME GAP / CALENDAR YEAR")
            w(f"  intervals (days): n={d['n']} missing={d['n_missing']} negative={d['n_negative']} same-day={d['n_same_day']}")
            w(f"    median {d['median']:.0f}, IQR {d['p25']:.0f}-{d['p75']:.0f}, p5-p95 {d['p5']:.0f}-{d['p95']:.0f}, "
              f"max {d['max']:.0f}; >1y {100 * d['share_gt_365d']:.1f}%, >5y {100 * d['share_gt_1825d']:.1f}%; "
              f"years {d['year_min']:.0f}-{d['year_max']:.0f}")
            w(f"  {A['note_original_w5']}")
            for _, r in A["correlations"].iterrows():
                w(f"  {r['pair']:58s} {fmt_ci(r['spearman'], r['patient_ci_lo'], r['patient_ci_hi'])}")
            for _, r in A["coefficients"].iterrows():
                w(f"  {r['model']:24s} {r['predictor']:24s} beta={fmt_ci(r['linear_beta'], r['linear_ci_lo'], r['linear_ci_hi'])}"
                  f"  logOR={fmt_ci(r['logistic_logOR'], r['logistic_ci_lo'], r['logistic_ci_hi'])}")
            w(f"  GRU time input: {A['gru_time_input']}")
            w("")
        if "AW4" in self.results:
            A = self.results["AW4"]
            w("AW4 · PATIENT-LEVEL INFERENCE")
            for _, r in A["spearman"].iterrows():
                w(f"  {r['metric']:13s} {fmt(r['estimate'], 4)}  transition CI [{fmt(r['transition_ci_lo'], 4)}, "
                  f"{fmt(r['transition_ci_hi'], 4)}]  patient CI [{fmt(r['patient_ci_lo'], 4)}, {fmt(r['patient_ci_hi'], 4)}]"
                  f"  balanced {fmt_ci(r['balanced_estimate'], r['balanced_patient_ci_lo'], r['balanced_patient_ci_hi'], 4)}")
            f = A["attribution"]["original_w5_focused"]
            jr = f[f["predictor"] == "code_jaccard_distance"]
            if len(jr):
                jr = jr.iloc[0]
                w(f"  W5 original (patient-block bootstrap): beta_J={fmt_ci(jr['linear_beta'], jr['linear_ci_lo'], jr['linear_ci_hi'])}"
                  f"  logOR_J={fmt_ci(jr['largejump_logOR'], jr['largejump_ci_lo'], jr['largejump_ci_hi'])}")
            bal = A["attribution"]["balanced"]
            for kind in ["linear", "logistic"]:
                r = bal[(bal["model"] == kind) & (bal["predictor"] == "code_jaccard_distance")]
                if len(r):
                    r = r.iloc[0]
                    w(f"  patient-balanced {kind:8s} Jaccard: {fmt_ci(r['balanced_coef'], r['patient_ci_lo'], r['patient_ci_hi'])}")
            w(f"  mixed model: {A['attribution']['mixed']}")
            for _, r in A["density"].iterrows():
                w(f"  density {r['variable']:22s} large-small={fmt(r['large_minus_small'])} patient CI "
                  f"[{fmt(r['patient_ci_lo'])}, {fmt(r['patient_ci_hi'])}] balanced={fmt(r['balanced_diff'])}")
            cc = A["class_change"]
            w(f"  class change: P(large)={fmt(cc['p_change_large'])} P(small)={fmt(cc['p_change_small'])} "
              f"OR={fmt(cc['or'], 2)} patient CI [{fmt(cc['or_patient_ci'][0], 2)}, {fmt(cc['or_patient_ci'][1], 2)}]"
              f" GEE p={fmt_p(cc.get('gee_p', np.nan))}")
            for _, r in A["temporal"].iterrows():
                w(f"  {r['definition']:16s} {r['metric']:13s} {fmt_ci(r['estimate'], r['patient_ci_lo'], r['patient_ci_hi'])}"
                  f" balanced={fmt(r['balanced_estimate'])} p_shuffle={fmt_p(r['p_within_patient_shuffle'])}"
                  f" (floor {fmt_p(r['p_floor'])})")
            for _, r in A["prototypes"].head(6).iterrows():
                w(f"  proto {r['class_transition']:11s} n={int(r['n'])} pts={int(r['n_patients'])} "
                  f"norm={fmt(r['prototype_norm'])} align={fmt(r['mean_alignment'])} | p_norm: random subset "
                  f"{fmt_p(r['p_norm_original_random_subset'])}, within-patient perm "
                  f"{fmt_p(r['p_norm_within_patient_label_perm'])} | p_align: random subset "
                  f"{fmt_p(r['p_align_original_random_subset'])}, within-patient perm "
                  f"{fmt_p(r['p_align_within_patient_label_perm'])}")
            for _, r in A["matched"].iterrows():
                w(f"  matched {r['outcome']:18s} {fmt(r['mean_diff'])} pair CI [{fmt(r['pair_ci_lo_original'])}, "
                  f"{fmt(r['pair_ci_hi_original'])}] patient CI [{fmt(r['patient_ci_lo'])}, {fmt(r['patient_ci_hi'])}]")
            w(f"  trajectory lengths: {A['lengths']}")
            w("")
        if "AW5" in self.results:
            A = self.results["AW5"]
            w("AW5 · ALL / TRAINING / HELD-OUT")
            w(f"  dataset n={A['n_dataset']}, cutoff index={A['cutoff']} (train = index < cutoff); "
              f"unmatched patients: {A['unmatched_patients']}; {A['thresholds']}")
            cols = [c for c in A["table"].columns if not c.endswith("_ci")]
            w("  " + A["table"][cols].T.to_string().replace("\n", "\n  "))
            w("")
        if "AW6" in self.results:
            A = self.results["AW6"]
            w("AW6 · RECONSTRUCTION / FIT")
            w(f"  {A['eval_setting']}")
            w("  " + A["summary"].to_string(index=False).replace("\n", "\n  "))
            if len(A["train_minus_heldout"]):
                w("  " + A["train_minus_heldout"].to_string(index=False).replace("\n", "\n  "))
            w(f"  posterior: {A['posterior']}")
            w(f"  loss: {A['loss_definition']}")
            w(f"  {A['trajectory_vs_posterior']}")
            w("")
        if "AW7" in self.results:
            w("AW7 · CLINICAL MAPPING")
            w(f"  sample sheet: AW7_large_update_sample_for_clinician_review.csv (n={self.results['AW7']['n_sample']})")
            w("  code template: AW7_enriched_added_codes_mapping_template.csv")
            w("")
        if "AW8" in self.results:
            if "AW8_exclusion" in self.results:
                w(f"AW8 · EXCLUSION OF PATIENTS <{self.cfg['min_age_years']} YEARS: {self.results['AW8_exclusion']}")
            w(f"AW8 · <18 REMAINING IN THE ANALYSED COHORT: {self.results['AW8']}")
            w("")
        if "P" in self.results:
            A = self.results["P"]
            w("P · MANUSCRIPT NUMBERS WITHOUT PATIENTS <18 (P_manuscript_values.csv)")
            w(f"  representation per family: {A['sources']}")
            for _, r in A["table"].iterrows():
                w(f"  {r['section']:12s} {r['key']:34s} manuscript={fmt(r['manuscript'], 4):>10s} "
                  f"submitted cohort={fmt(r['submitted_cohort'], 4):>10s}  without <18={fmt(r['without_minors'], 4):>10s}")
            w("")
        if "P2" in self.results:
            A = self.results["P2"]
            w("P2 · TABLE 2 GRAPH TOTALS OVER ALL RAW FILES (scope of the schema audit)")
            w("  " + A["table2_all_files"].to_string(index=False).replace("\n", "\n  "))
            w("")
        if "PU" in self.results:
            w("PU · TABLE 4/5 AND DWELL WITH THE ORIGINAL UNTRAINED SEQUENCE (PU_values.csv)")
            w("  " + self.results["PU"]["table"].to_string(index=False).replace("\n", "\n  "))
            w("")
        if "C" in self.results:
            A = self.results["C"]
            w("C · MATCHED COMPONENT CONTROLS WITHOUT PATIENTS <18")
            w(f"  split: {A['split_source']}; train/val/held-out patients = {A['n_split']}; "
              f"held-out transitions = {A['n_heldout_transitions']}")
            for _, r in A["contrasts"].iterrows():
                w(f"  {r['comparison']:28s} {r['metric']:22s} {fmt_ci(r['difference'], r['ci_lo'], r['ci_hi'], 4)}")
            w("")
        if self.errors:
            w("ERRORS")
            for k, v in self.errors.items():
                w(f"  {k}: {v}")
        w(f"\ntimings (s): {self.timings}")
        txt = "\n".join(str(x) for x in L)
        (self.out / "R2_summary.txt").write_text(txt, encoding="utf-8")
        (self.out / "R2_results.json").write_text(json.dumps(to_builtin(self.results), indent=2, default=str),
                                                  encoding="utf-8")
        self.provenance["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.provenance["timings_s"] = self.timings
        self.provenance["errors"] = self.errors
        self.provenance["source_choice"] = {f: "/".join(self.source(f)) for f in FAMILIES}
        (self.out / "R2_provenance.json").write_text(json.dumps(to_builtin(self.provenance), indent=2),
                                                     encoding="utf-8")
        print(txt)


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def main(overrides=None):
    cfg = _merge(CONFIG, overrides)
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    tee = Tee(Path(cfg["output_dir"]) / "R2_run_log.txt")
    old = sys.stdout
    sys.stdout = tee
    try:
        r2 = Review2(cfg)
        for block in ["R", "AW8", "AW1", "AW2", "AW3", "AW4", "AW5", "AW6", "AW7", "P", "P2", "PU", "C"]:
            if not cfg["run"].get(block, False):
                continue
            t = time.time()
            try:
                getattr(r2, f"block_{block}")()
            except Exception as e:
                r2.errors[block] = f"{type(e).__name__}: {e}"
                print(f"\n  ✗ block {block} failed: {e}\n{traceback.format_exc()}")
            r2.timings[block] = round(time.time() - t, 1)
            r2.write_summary()
        return r2
    finally:
        sys.stdout = old
        tee.close()


if __name__ == "__main__":
    main()
