import os
import sys
import json
import math
import copy
import pickle
import gzip
import hashlib
import random
import warnings
import traceback
import importlib.util
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.neighbors import KernelDensity, NearestNeighbors

try:
    from scipy import stats as scipy_stats
    from scipy.ndimage import maximum_filter, label as ndi_label
except Exception as exc:
    raise ImportError("This script requires scipy.") from exc

warnings.filterwarnings("ignore")


CONFIG = {
    "pipeline_file": "reviewer_response_validation_analysis.py",

    "output_dir": "meta_review_control_oa_output",
    "cache_dir": "meta_review_control_oa_output/cache",

    "max_patients": None,
    "min_encounters": 3,
    "max_trajectory_length": 80,

    "main_model_key": "skip",
    "model_variant_keys": ["skip", "no_edge_clean", "dynamics", "vanilla"],
    "strict_variant_loading": False,

    "cluster_k_values": list(range(3, 13)),
    "cluster_pca_dims": [2, 5, 10, 20, 50],
    "cluster_fit_max_points": 20000,
    "silhouette_max_points": 8000,
    "kmeans_n_init": 20,
    "kmeans_stability_repeats": 5,
    "stability_reference_k": 5,
    "stability_reference_dim": 10,
    "n_within_patient_shuffles": 50,

    "n_untrained_encoders": 5,
    "untrained_pca_dim": 10,

    "kde_pc_planes": [(0, 1), (0, 2)],
    "kde_bandwidth_factors": [0.50, 0.75, 1.00, 1.50, 2.00],
    "kde_fit_max_points": 12000,
    "kde_grid_size": 100,
    "kde_peak_filter_size": 7,
    "kde_peak_log_density_percentile": 75,

    "large_update_quantile": 0.90,
    "small_update_quantile": 0.50,
    "persistence_lag": 8,
    "n_patient_bootstrap": 300,
    "lyapunov_max_tau": 10,
    "lyapunov_n_query": 2000,
    "lyapunov_fit_tau": [1, 6],

    "seed": 42,
}


class Tee:
    def __init__(self, path):
        self._file = open(path, "w", encoding="utf-8")
        self._stdout = sys.stdout

    def write(self, text):
        self._file.write(text)
        self._stdout.write(text)

    def flush(self):
        self._file.flush()
        self._stdout.flush()

    def close(self):
        self._file.close()


def banner(text, char="="):
    print("\n" + char * 88)
    print("  " + text)
    print(char * 88)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return str(Path(path))


def stable_hash(value, n=16):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:n]


def to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    return obj


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(to_builtin(obj), handle, indent=2, ensure_ascii=False)


def resolve_pipeline_file(name):
    here = Path(__file__).resolve().parent
    candidates = [
        Path(name),
        here / name,
        Path.cwd() / name,
        Path("src/analysis") / name,
        Path("/mnt/data") / name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find {name!r}. Put meta_review_control_oa.py beside "
        "reviewer_response_validation_analysis.py or set CONFIG['pipeline_file'] "
        "to the absolute path."
    )


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cache_save(path, payload):
    with gzip.open(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def cache_load(path):
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)


def get_real_codes(record):
    if not isinstance(record, dict):
        return set()
    values = record.get("unique_codes")
    if values is None:
        values = record.get("codes")
    if values is None:
        values = record.get("node_codes")
    if values is None:
        values = []
    out = set()
    for value in values:
        if value is None:
            continue
        code = str(value).strip()
        if not code or code.lower() in {"none", "nan", "null"}:
            continue
        if code in {"End", "Encounter"}:
            continue
        out.add(code)
    return out


def jaccard_distance(a, b):
    union = a | b
    if not union:
        return 0.0
    return 1.0 - len(a & b) / len(union)


def safe_spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 3 or np.std(x) <= 0 or np.std(y) <= 0:
        return np.nan
    return float(scipy_stats.spearmanr(x, y).statistic)


def cohen_d(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled_var = (
        (len(a) - 1) * np.var(a, ddof=1)
        + (len(b) - 1) * np.var(b, ddof=1)
    ) / (len(a) + len(b) - 2)
    if pooled_var <= 0:
        return np.nan
    return float((np.mean(a) - np.mean(b)) / np.sqrt(pooled_var))


def cosine_rows(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    out = np.full(len(a), np.nan, dtype=float)
    mask = denom > 1e-12
    out[mask] = np.sum(a[mask] * b[mask], axis=1) / denom[mask]
    return out


def standardize_matrix(x):
    x = np.asarray(x, dtype=float)
    mean = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    sd[sd < 1e-12] = 1.0
    return (x - mean) / sd


def standardized_beta_jaccard(step, jaccard, retained, new, target_count):
    """
    Common multivariate specification used only for cross-checkpoint robustness:
        standardized step ~ standardized Jaccard + retained + new + target count

    This is intentionally labelled as a common robustness specification and is
    not silently presented as a replacement for the paper's original model.
    """
    y = np.asarray(step, dtype=float)
    x = np.column_stack([jaccard, retained, new, target_count]).astype(float)
    mask = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    y = y[mask]
    x = x[mask]
    if len(y) < 10:
        return np.nan
    y_sd = np.std(y)
    if y_sd < 1e-12:
        return np.nan
    yz = (y - np.mean(y)) / y_sd
    xz = standardize_matrix(x)
    design = np.column_stack([np.ones(len(xz)), xz])
    beta, *_ = np.linalg.lstsq(design, yz, rcond=None)
    return float(beta[1])


def make_variant_config(rrv, model_key):
    if model_key not in rrv.MODEL_REGISTRY:
        raise KeyError(
            f"Model key {model_key!r} is not in the shared MODEL_REGISTRY: "
            f"{list(rrv.MODEL_REGISTRY)}"
        )
    cfg = copy.deepcopy(rrv.CONFIG)
    cfg["active_model_key"] = model_key
    cfg["max_patients"] = CONFIG["max_patients"]
    cfg["min_encounters"] = CONFIG["min_encounters"]
    cfg["max_trajectory_length"] = CONFIG["max_trajectory_length"]
    cfg["save_latent_npz"] = False
    return rrv.apply_active_model_to_config(cfg)


def normalize_loader_result(loader_result):
    if not isinstance(loader_result, tuple):
        raise TypeError("load_model_and_data() did not return a tuple.")
    if len(loader_result) == 5:
        model, dataset, device, model_config, data_path = loader_result
    elif len(loader_result) == 4:
        model, dataset, device, model_config = loader_result
        data_path = None
    else:
        raise RuntimeError(
            f"Unexpected load_model_and_data() return length: {len(loader_result)}"
        )
    return model, dataset, device, model_config, data_path


def normalize_extraction_result(result):
    if not isinstance(result, tuple):
        raise TypeError("extract_per_encounter_embeddings() did not return a tuple.")
    if len(result) == 5:
        trajectories, patient_ids, token_data, encounter_records, extraction_info = result
    elif len(result) == 3:
        trajectories, patient_ids, token_data = result
        encounter_records = None
        extraction_info = {
            "n_patients": len(patient_ids),
            "n_encounters": int(sum(len(x) for x in trajectories)),
        }
    else:
        raise RuntimeError(
            "Unexpected extract_per_encounter_embeddings() return length: "
            f"{len(result)}"
        )
    return trajectories, patient_ids, token_data, encounter_records, extraction_info


def extract_variant(rrv, model_key, cache_dir, force=False):
    cache_path = os.path.join(cache_dir, f"variant_{model_key}.pkl.gz")
    if os.path.isfile(cache_path) and not force:
        print(f"  loading cached extraction: {cache_path}")
        return cache_load(cache_path)

    cfg = make_variant_config(rrv, model_key)
    loaded = normalize_loader_result(rrv.load_model_and_data(cfg))
    model, dataset, device, model_config, data_path = loaded

    extracted = normalize_extraction_result(
        rrv.extract_per_encounter_embeddings(model, dataset, device, cfg)
    )
    trajectories, patient_ids, token_data, encounter_records, extraction_info = extracted

    if encounter_records is None:
        raise RuntimeError(
            "The shared pipeline extraction did not return encounter_records. "
            "Use reviewer_response_validation_analysis.py, not the older dynamics-only "
            "script, because model-variant semantic calibration requires code sets."
        )

    payload = {
        "model_key": model_key,
        "cfg": cfg,
        "trajectories": trajectories,
        "patient_ids": patient_ids,
        "encounter_records": encounter_records,
        "extraction_info": extraction_info,
        "model_config": model_config,
        "data_path": data_path,
    }
    cache_save(cache_path, payload)
    print(f"  cached extraction: {cache_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def extract_untrained(rrv, seed, cache_dir, force=False):
    cache_path = os.path.join(cache_dir, f"untrained_seed_{seed}.pkl.gz")
    if os.path.isfile(cache_path) and not force:
        print(f"  loading cached untrained extraction: {cache_path}")
        return cache_load(cache_path)

    cfg = make_variant_config(rrv, CONFIG["main_model_key"])
    trained_model, dataset, device, model_config, data_path = normalize_loader_result(
        rrv.load_model_and_data(cfg)
    )
    del trained_model

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = rrv.build_model_for_type(cfg["model_type"], model_config, device)
    model.eval()

    extracted = normalize_extraction_result(
        rrv.extract_per_encounter_embeddings(model, dataset, device, cfg)
    )
    trajectories, patient_ids, _, encounter_records, extraction_info = extracted

    payload = {
        "seed": seed,
        "trajectories": trajectories,
        "patient_ids": patient_ids,
        "extraction_info": extraction_info,
        "model_config": model_config,
        "data_path": data_path,
    }
    cache_save(cache_path, payload)
    print(f"  cached untrained extraction: {cache_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def map_extraction(payload):
    patient_ids = payload["patient_ids"]
    trajectories = payload["trajectories"]
    records = payload.get("encounter_records")
    mapped = {}
    for index, patient_id in enumerate(patient_ids):
        key = stable_hash(patient_id)
        if key in mapped:
            raise RuntimeError(f"Duplicate patient identifier hash in extraction: {key}")
        mapped[key] = {
            "patient_id": patient_id,
            "trajectory": np.asarray(trajectories[index], dtype=float),
            "records": records[index] if records is not None else None,
        }
    return mapped


def align_variant_payloads(payloads, main_key):
    maps = {key: map_extraction(value) for key, value in payloads.items()}
    common = set.intersection(*(set(value) for value in maps.values()))
    if not common:
        raise RuntimeError("No common patients across model variants.")

    main_order = [
        stable_hash(patient_id)
        for patient_id in payloads[main_key]["patient_ids"]
        if stable_hash(patient_id) in common
    ]

    aligned = {key: [] for key in payloads}
    aligned_records = []
    length_mismatches = 0

    for patient_hash in main_order:
        lengths = [
            len(maps[key][patient_hash]["trajectory"])
            for key in payloads
        ]
        main_records = maps[main_key][patient_hash]["records"]
        if main_records is None:
            raise RuntimeError("Main extraction has no encounter records.")
        lengths.append(len(main_records))
        length = min(lengths)
        if len(set(lengths)) > 1:
            length_mismatches += 1
        if length < CONFIG["min_encounters"]:
            continue

        for key in payloads:
            aligned[key].append(
                maps[key][patient_hash]["trajectory"][:length]
            )
        aligned_records.append(main_records[:length])

    print(f"  common patients retained: {len(aligned_records)}")
    print(f"  patients with length mismatch before common truncation: {length_mismatches}")
    return aligned, aligned_records, main_order[:len(aligned_records)], length_mismatches


def align_two_trajectory_sets(main_payload, other_payload):
    main_map = map_extraction(main_payload)
    other_map = map_extraction(other_payload)
    common = set(main_map) & set(other_map)
    main_out, other_out = [], []
    for patient_id in main_payload["patient_ids"]:
        key = stable_hash(patient_id)
        if key not in common:
            continue
        a = main_map[key]["trajectory"]
        b = other_map[key]["trajectory"]
        length = min(len(a), len(b))
        if length >= CONFIG["min_encounters"]:
            main_out.append(a[:length])
            other_out.append(b[:length])
    return main_out, other_out


def split_labels(labels, lengths):
    output = []
    start = 0
    for length in lengths:
        output.append(np.asarray(labels[start:start + length], dtype=int))
        start += length
    if start != len(labels):
        raise RuntimeError("Label splitting failed: lengths do not sum to label count.")
    return output


def dwell_statistics(labels_by_traj):
    runs = []
    same = 0
    transitions = 0

    for labels in labels_by_traj:
        labels = np.asarray(labels, dtype=int)
        if len(labels) == 0:
            continue
        run = 1
        for index in range(1, len(labels)):
            transitions += 1
            if labels[index] == labels[index - 1]:
                same += 1
                run += 1
            else:
                runs.append(run)
                run = 1
        runs.append(run)

    if not runs:
        return {
            "mean_dwell": np.nan,
            "median_dwell": np.nan,
            "max_dwell": np.nan,
            "self_transition_rate": np.nan,
            "n_runs": 0,
        }

    return {
        "mean_dwell": float(np.mean(runs)),
        "median_dwell": float(np.median(runs)),
        "max_dwell": int(np.max(runs)),
        "self_transition_rate": (
            float(same / transitions) if transitions else np.nan
        ),
        "n_runs": int(len(runs)),
    }


def within_patient_dwell_null(labels_by_traj, n_perm, seed):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_perm):
        shuffled = []
        for labels in labels_by_traj:
            labels = np.asarray(labels, dtype=int)
            shuffled.append(rng.permutation(labels))
        values.append(dwell_statistics(shuffled)["mean_dwell"])
    values = np.asarray(values, dtype=float)
    return values


def fixed_fit_sample(n_points, max_points, seed):
    if n_points <= max_points:
        return np.arange(n_points)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_points, size=max_points, replace=False))


def cluster_one_setting(z, lengths, k, seed, fit_max_points, silhouette_max_points):
    fit_idx = fixed_fit_sample(len(z), fit_max_points, seed)
    km = KMeans(
        n_clusters=k,
        n_init=CONFIG["kmeans_n_init"],
        random_state=seed,
        algorithm="lloyd",
    )
    km.fit(z[fit_idx])
    labels = km.predict(z)
    labels_by_traj = split_labels(labels, lengths)
    dwell = dwell_statistics(labels_by_traj)

    sil_idx = fixed_fit_sample(len(z), silhouette_max_points, seed + 10000 + k)
    sil = silhouette_score(z[sil_idx], labels[sil_idx])

    null = within_patient_dwell_null(
        labels_by_traj,
        CONFIG["n_within_patient_shuffles"],
        seed + 20000 + k,
    )
    null_mean = float(np.mean(null))
    null_sd = float(np.std(null, ddof=1)) if len(null) > 1 else np.nan
    z_score = (
        float((dwell["mean_dwell"] - null_mean) / null_sd)
        if np.isfinite(null_sd) and null_sd > 0
        else np.nan
    )
    empirical_p = float(
        (np.sum(null >= dwell["mean_dwell"]) + 1) / (len(null) + 1)
    )

    return {
        "k": int(k),
        "silhouette": float(sil),
        **dwell,
        "shuffle_mean_dwell": null_mean,
        "shuffle_sd_dwell": null_sd,
        "dwell_z_vs_within_patient_shuffle": z_score,
        "dwell_empirical_p_ge": empirical_p,
    }


def kmeans_seed_stability(z, k, seed, fit_max_points):
    fit_idx = fixed_fit_sample(len(z), fit_max_points, seed)
    predictions = []
    for repeat in range(CONFIG["kmeans_stability_repeats"]):
        km = KMeans(
            n_clusters=k,
            n_init=1,
            random_state=seed + repeat,
            algorithm="lloyd",
        )
        km.fit(z[fit_idx])
        predictions.append(km.predict(z))
    ari = [
        adjusted_rand_score(predictions[i], predictions[j])
        for i, j in combinations(range(len(predictions)), 2)
    ]
    return {
        "ari_mean": float(np.mean(ari)) if ari else np.nan,
        "ari_min": float(np.min(ari)) if ari else np.nan,
        "ari_max": float(np.max(ari)) if ari else np.nan,
    }


def run_cluster_sensitivity(trajectories, output_dir):
    banner("A1 · CLUSTER COUNT, PCA DIMENSION, AND DWELL-NULL SENSITIVITY")
    z_all = np.vstack(trajectories)
    lengths = [len(trajectory) for trajectory in trajectories]

    max_dim = min(
        max(CONFIG["cluster_pca_dims"]),
        z_all.shape[1],
        z_all.shape[0] - 1,
    )
    print(f"  fitting PCA once with {max_dim} components on {z_all.shape}")
    pca = PCA(n_components=max_dim, random_state=CONFIG["seed"])
    z_pca = pca.fit_transform(z_all)

    rows = []
    stability_rows = []

    for dim in CONFIG["cluster_pca_dims"]:
        if dim > z_pca.shape[1]:
            print(f"  skip PCA dimension {dim}: only {z_pca.shape[1]} available")
            continue
        z = z_pca[:, :dim]
        for k in CONFIG["cluster_k_values"]:
            print(f"  PCA dim={dim:>3d}, k={k:>2d}")
            result = cluster_one_setting(
                z,
                lengths,
                k,
                seed=CONFIG["seed"] + dim * 100 + k,
                fit_max_points=CONFIG["cluster_fit_max_points"],
                silhouette_max_points=CONFIG["silhouette_max_points"],
            )
            result["pca_dim"] = int(dim)
            result["variance_explained"] = float(
                np.sum(pca.explained_variance_ratio_[:dim])
            )
            rows.append(result)

        k_ref = CONFIG["stability_reference_k"]
        stability = kmeans_seed_stability(
            z,
            k=k_ref,
            seed=CONFIG["seed"] + dim * 1000,
            fit_max_points=CONFIG["cluster_fit_max_points"],
        )
        stability_rows.append({
            "pca_dim": int(dim),
            "k": int(k_ref),
            **stability,
        })

    sensitivity_df = pd.DataFrame(rows)
    stability_df = pd.DataFrame(stability_rows)

    sensitivity_path = os.path.join(
        output_dir, "A_analysis_choice_sensitivity.csv"
    )
    stability_path = os.path.join(
        output_dir, "A_kmeans_initialization_stability.csv"
    )
    sensitivity_df.to_csv(sensitivity_path, index=False)
    stability_df.to_csv(stability_path, index=False)

    return sensitivity_df, stability_df, pca, z_pca


def count_kde_modes(points_2d, bandwidth_factor, seed):
    points = standardize_matrix(points_2d)
    fit_idx = fixed_fit_sample(
        len(points), CONFIG["kde_fit_max_points"], seed
    )
    fit_points = points[fit_idx]

    scott = len(fit_points) ** (-1.0 / 6.0)
    bandwidth = float(scott * bandwidth_factor)

    q_lo = np.percentile(points, 1, axis=0)
    q_hi = np.percentile(points, 99, axis=0)
    margin = 0.10 * np.maximum(q_hi - q_lo, 1e-6)
    lo = q_lo - margin
    hi = q_hi + margin

    grid_size = CONFIG["kde_grid_size"]
    xx, yy = np.meshgrid(
        np.linspace(lo[0], hi[0], grid_size),
        np.linspace(lo[1], hi[1], grid_size),
    )
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth)
    kde.fit(fit_points)
    log_density = kde.score_samples(grid).reshape(grid_size, grid_size)

    filter_size = CONFIG["kde_peak_filter_size"]
    local_max = (
        log_density
        == maximum_filter(
            log_density,
            size=filter_size,
            mode="nearest",
        )
    )
    threshold = np.percentile(
        log_density,
        CONFIG["kde_peak_log_density_percentile"],
    )
    local_max &= log_density >= threshold

    border = max(1, filter_size // 2)
    local_max[:border, :] = False
    local_max[-border:, :] = False
    local_max[:, :border] = False
    local_max[:, -border:] = False

    _, n_modes = ndi_label(local_max)

    return {
        "bandwidth": bandwidth,
        "n_density_modes": int(n_modes),
        "grid_log_density_min": float(np.min(log_density)),
        "grid_log_density_max": float(np.max(log_density)),
    }


def run_kde_sensitivity(z_pca, output_dir):
    banner("A2 · PCA-PLANE AND KDE-BANDWIDTH SENSITIVITY")
    rows = []

    for plane in CONFIG["kde_pc_planes"]:
        if max(plane) >= z_pca.shape[1]:
            print(f"  skip plane {plane}: PCA output has {z_pca.shape[1]} dimensions")
            continue
        points = z_pca[:, list(plane)]
        plane_label = f"PC{plane[0] + 1}-PC{plane[1] + 1}"

        for factor in CONFIG["kde_bandwidth_factors"]:
            print(f"  plane={plane_label}, bandwidth factor={factor:.2f}")
            result = count_kde_modes(
                points,
                bandwidth_factor=factor,
                seed=CONFIG["seed"] + int(factor * 100) + sum(plane) * 1000,
            )
            rows.append({
                "plane": plane_label,
                "pc_x": int(plane[0] + 1),
                "pc_y": int(plane[1] + 1),
                "bandwidth_factor": float(factor),
                **result,
            })

    df = pd.DataFrame(rows)
    path = os.path.join(output_dir, "A_kde_mode_sensitivity.csv")
    df.to_csv(path, index=False)
    return df


def run_untrained_k_sweep(rrv, main_payload, output_dir, cache_dir):
    banner("A3 · TRAINED VERSUS UNTRAINED DWELL ACROSS CLUSTER COUNT")

    trained_trajectories = main_payload["trajectories"]
    rows = []
    untrained_payloads = []

    for index in range(CONFIG["n_untrained_encoders"]):
        seed = CONFIG["seed"] + 5000 + index
        print(f"\n  untrained encoder {index + 1}/{CONFIG['n_untrained_encoders']} seed={seed}")
        untrained_payloads.append(
            extract_untrained(rrv, seed, cache_dir)
        )

    aligned_pairs = [
        align_two_trajectory_sets(main_payload, payload)
        for payload in untrained_payloads
    ]

    dim = CONFIG["untrained_pca_dim"]

    def dwell_sweep(trajectories, seed_offset):
        z_all = np.vstack(trajectories)
        lengths = [len(x) for x in trajectories]
        n_comp = min(dim, z_all.shape[1], z_all.shape[0] - 1)
        z = PCA(n_components=n_comp, random_state=CONFIG["seed"]).fit_transform(z_all)
        output = {}
        for k in CONFIG["cluster_k_values"]:
            result = cluster_one_setting(
                z,
                lengths,
                k,
                seed=CONFIG["seed"] + seed_offset + k,
                fit_max_points=CONFIG["cluster_fit_max_points"],
                silhouette_max_points=CONFIG["silhouette_max_points"],
            )
            output[k] = result
        return output

    trained_reference, _ = aligned_pairs[0]
    trained_sweep = dwell_sweep(trained_reference, 10000)

    untrained_sweeps = []
    for index, (_, untrained_trajectories) in enumerate(aligned_pairs):
        untrained_sweeps.append(
            dwell_sweep(untrained_trajectories, 20000 + index * 1000)
        )

    for k in CONFIG["cluster_k_values"]:
        untrained_dwell = np.array([
            sweep[k]["mean_dwell"] for sweep in untrained_sweeps
        ], dtype=float)
        untrained_sil = np.array([
            sweep[k]["silhouette"] for sweep in untrained_sweeps
        ], dtype=float)

        trained_dwell = trained_sweep[k]["mean_dwell"]
        trained_sil = trained_sweep[k]["silhouette"]

        rows.append({
            "pca_dim": int(dim),
            "k": int(k),
            "trained_mean_dwell": float(trained_dwell),
            "trained_silhouette": float(trained_sil),
            "trained_dwell_z_vs_shuffle": float(
                trained_sweep[k]["dwell_z_vs_within_patient_shuffle"]
            ),
            "untrained_mean_dwell_mean": float(np.mean(untrained_dwell)),
            "untrained_mean_dwell_sd": float(np.std(untrained_dwell, ddof=1)),
            "untrained_silhouette_mean": float(np.mean(untrained_sil)),
            "untrained_silhouette_sd": float(np.std(untrained_sil, ddof=1)),
            "trained_minus_untrained_mean_dwell": float(
                trained_dwell - np.mean(untrained_dwell)
            ),
            "trained_minus_untrained_silhouette": float(
                trained_sil - np.mean(untrained_sil)
            ),
            "trained_exceeds_all_untrained_dwell": bool(
                trained_dwell > np.max(untrained_dwell)
            ),
            "n_untrained": int(len(untrained_dwell)),
        })

    df = pd.DataFrame(rows)
    path = os.path.join(output_dir, "A_untrained_k_sweep.csv")
    df.to_csv(path, index=False)
    return df


def build_patient_transition_blocks(trajectories, encounter_records, lag):
    blocks = []
    for patient_index, (trajectory, records) in enumerate(
        zip(trajectories, encounter_records)
    ):
        trajectory = np.asarray(trajectory, dtype=float)
        length = min(len(trajectory), len(records))
        trajectory = trajectory[:length]
        records = records[:length]
        if length < 2:
            continue

        deltas = np.diff(trajectory, axis=0)
        step = np.linalg.norm(deltas, axis=1)

        code_sets = [get_real_codes(record) for record in records]
        jaccard = []
        retained = []
        new = []
        target_count = []
        for t in range(length - 1):
            source = code_sets[t]
            target = code_sets[t + 1]
            jaccard.append(jaccard_distance(source, target))
            retained.append(len(source & target))
            new.append(len(target - source))
            target_count.append(len(target))

        direction = np.full(length - 1, np.nan, dtype=float)
        if length >= 3:
            direction[:length - 2] = cosine_rows(deltas[:-1], deltas[1:])

        persistence = np.full(length - 1, np.nan, dtype=float)
        for t in range(length - 1):
            if t + lag < length:
                persistence[t] = np.linalg.norm(trajectory[t + lag] - trajectory[t])

        blocks.append({
            "patient_index": patient_index,
            "step": np.asarray(step),
            "jaccard": np.asarray(jaccard),
            "retained": np.asarray(retained, dtype=float),
            "new": np.asarray(new, dtype=float),
            "target_count": np.asarray(target_count, dtype=float),
            "direction": direction,
            "persistence": persistence,
        })
    return blocks


def concatenate_block_field(blocks, field):
    arrays = [block[field] for block in blocks if len(block[field])]
    return np.concatenate(arrays) if arrays else np.array([], dtype=float)


def metrics_from_blocks(blocks, include_lyapunov=False, trajectories=None):
    step = concatenate_block_field(blocks, "step")
    jaccard = concatenate_block_field(blocks, "jaccard")
    retained = concatenate_block_field(blocks, "retained")
    new = concatenate_block_field(blocks, "new")
    target_count = concatenate_block_field(blocks, "target_count")
    direction = concatenate_block_field(blocks, "direction")
    persistence = concatenate_block_field(blocks, "persistence")

    q_large = np.quantile(step, CONFIG["large_update_quantile"])
    q_small = np.quantile(step, CONFIG["small_update_quantile"])
    large = step >= q_large
    small = step < q_small

    persistence_large = persistence[large & np.isfinite(persistence)]
    persistence_small = persistence[small & np.isfinite(persistence)]

    direction_large = direction[large & np.isfinite(direction)]
    direction_small = direction[small & np.isfinite(direction)]

    result = {
        "n_transitions": int(len(step)),
        "rho_jaccard": safe_spearman(step, jaccard),
        "beta_jaccard_common_spec": standardized_beta_jaccard(
            step, jaccard, retained, new, target_count
        ),
        "large_step_threshold": float(q_large),
        "small_step_threshold": float(q_small),
        "persistence_large_mean": (
            float(np.mean(persistence_large))
            if len(persistence_large) else np.nan
        ),
        "persistence_small_mean": (
            float(np.mean(persistence_small))
            if len(persistence_small) else np.nan
        ),
        "persistence_d": cohen_d(persistence_large, persistence_small),
        "direction_large_mean": (
            float(np.mean(direction_large))
            if len(direction_large) else np.nan
        ),
        "direction_small_mean": (
            float(np.mean(direction_small))
            if len(direction_small) else np.nan
        ),
        "direction_large_minus_small": (
            float(np.mean(direction_large) - np.mean(direction_small))
            if len(direction_large) and len(direction_small)
            else np.nan
        ),
    }

    if include_lyapunov:
        result.update(lyapunov_slope(trajectories))
    return result


def lyapunov_slope(trajectories):
    max_tau = CONFIG["lyapunov_max_tau"]
    pool_z, pool_patient, pool_time = [], [], []

    for patient_index, trajectory in enumerate(trajectories):
        trajectory = np.asarray(trajectory, dtype=float)
        for t in range(len(trajectory)):
            if t + max_tau < len(trajectory):
                pool_z.append(trajectory[t])
                pool_patient.append(patient_index)
                pool_time.append(t)

    if len(pool_z) < 100:
        return {
            "lyapunov_slope": np.nan,
            "lyapunov_n_reference": len(pool_z),
        }

    pool_z = np.asarray(pool_z)
    pool_patient = np.asarray(pool_patient)
    pool_time = np.asarray(pool_time)

    rng = np.random.default_rng(CONFIG["seed"] + 9000)
    n_query = min(CONFIG["lyapunov_n_query"], len(pool_z))
    query_indices = rng.choice(len(pool_z), size=n_query, replace=False)

    n_neighbors = min(30, len(pool_z))
    nn = NearestNeighbors(n_neighbors=n_neighbors)
    nn.fit(pool_z)

    log_sum = np.zeros(max_tau + 1, dtype=float)
    count = np.zeros(max_tau + 1, dtype=float)

    for query_index in query_indices:
        _, neighbours = nn.kneighbors(
            pool_z[query_index:query_index + 1],
            n_neighbors=n_neighbors,
        )
        partner = None
        for candidate in neighbours[0][1:]:
            if pool_patient[candidate] != pool_patient[query_index]:
                partner = candidate
                break
        if partner is None:
            continue

        patient_a = pool_patient[query_index]
        patient_b = pool_patient[partner]
        time_a = pool_time[query_index]
        time_b = pool_time[partner]
        trajectory_a = trajectories[patient_a]
        trajectory_b = trajectories[patient_b]

        for tau in range(max_tau + 1):
            distance = np.linalg.norm(
                trajectory_a[time_a + tau]
                - trajectory_b[time_b + tau]
            )
            if distance > 1e-12:
                log_sum[tau] += np.log(distance)
                count[tau] += 1

    log_divergence = log_sum / np.maximum(count, 1)
    taus = np.arange(max_tau + 1)
    fit_lo, fit_hi = CONFIG["lyapunov_fit_tau"]
    mask = (
        (count > 0)
        & (taus >= fit_lo)
        & (taus <= min(fit_hi, max_tau))
    )

    if np.sum(mask) < 2:
        slope = np.nan
        intercept = np.nan
    else:
        slope, intercept = np.polyfit(
            taus[mask],
            log_divergence[mask],
            1,
        )

    return {
        "lyapunov_slope": float(slope),
        "lyapunov_intercept": float(intercept),
        "lyapunov_n_reference": int(n_query),
        "lyapunov_log_divergence": log_divergence.tolist(),
        "lyapunov_counts": count.astype(int).tolist(),
    }


def participation_ratio(trajectories):
    z = np.vstack(trajectories)
    eigenvalues = np.linalg.eigvalsh(np.cov(z, rowvar=False))
    eigenvalues = np.clip(eigenvalues, 0, None)
    denominator = np.sum(eigenvalues ** 2)
    if denominator <= 0:
        return np.nan
    return float(np.sum(eigenvalues) ** 2 / denominator)


def silhouette_and_dwell_reference(trajectories):
    z_all = np.vstack(trajectories)
    lengths = [len(x) for x in trajectories]
    dim = min(
        CONFIG["stability_reference_dim"],
        z_all.shape[1],
        z_all.shape[0] - 1,
    )
    z = PCA(n_components=dim, random_state=CONFIG["seed"]).fit_transform(z_all)
    result = cluster_one_setting(
        z,
        lengths,
        k=CONFIG["stability_reference_k"],
        seed=CONFIG["seed"] + 12345,
        fit_max_points=CONFIG["cluster_fit_max_points"],
        silhouette_max_points=CONFIG["silhouette_max_points"],
    )
    return result


def bootstrap_model_metrics(variant_blocks, main_key):
    rng = np.random.default_rng(CONFIG["seed"] + 7000)
    n_patients = len(next(iter(variant_blocks.values())))
    metrics = [
        "rho_jaccard",
        "beta_jaccard_common_spec",
        "persistence_d",
        "direction_large_minus_small",
    ]

    values = {
        key: {metric: [] for metric in metrics}
        for key in variant_blocks
    }
    differences = {
        key: {metric: [] for metric in metrics}
        for key in variant_blocks
        if key != main_key
    }

    for iteration in range(CONFIG["n_patient_bootstrap"]):
        indices = rng.integers(0, n_patients, size=n_patients)
        current = {}
        for key, blocks in variant_blocks.items():
            sampled = [blocks[index] for index in indices]
            current[key] = metrics_from_blocks(sampled)
            for metric in metrics:
                value = current[key][metric]
                if np.isfinite(value):
                    values[key][metric].append(value)

        for key in differences:
            for metric in metrics:
                value = current[key][metric] - current[main_key][metric]
                if np.isfinite(value):
                    differences[key][metric].append(value)

        if (iteration + 1) % 50 == 0:
            print(
                f"  patient bootstrap {iteration + 1}/"
                f"{CONFIG['n_patient_bootstrap']}"
            )

    ci = {}
    for key in values:
        ci[key] = {}
        for metric, metric_values in values[key].items():
            array = np.asarray(metric_values, dtype=float)
            ci[key][metric] = {
                "lo": float(np.percentile(array, 2.5)) if len(array) else np.nan,
                "hi": float(np.percentile(array, 97.5)) if len(array) else np.nan,
            }

    diff_ci = {}
    for key in differences:
        diff_ci[key] = {}
        for metric, metric_values in differences[key].items():
            array = np.asarray(metric_values, dtype=float)
            diff_ci[key][metric] = {
                "mean": float(np.mean(array)) if len(array) else np.nan,
                "lo": float(np.percentile(array, 2.5)) if len(array) else np.nan,
                "hi": float(np.percentile(array, 97.5)) if len(array) else np.nan,
            }

    return ci, diff_ci


def run_model_variant_robustness(rrv, output_dir, cache_dir, main_payload):
    banner("B · ROBUSTNESS ACROSS EXISTING MODEL CHECKPOINTS")

    payloads = {CONFIG["main_model_key"]: main_payload}
    failures = []

    for model_key in CONFIG["model_variant_keys"]:
        if model_key == CONFIG["main_model_key"]:
            continue
        print(f"\n  loading variant: {model_key}")
        try:
            payloads[model_key] = extract_variant(
                rrv,
                model_key,
                cache_dir,
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            failures.append({"model_key": model_key, "error": message})
            print(f"  WARNING: variant {model_key!r} skipped: {message}")
            if CONFIG["strict_variant_loading"]:
                raise

    if len(payloads) < 2:
        raise RuntimeError(
            "Fewer than two model variants could be loaded. "
            "Check MODEL_REGISTRY and checkpoint paths."
        )

    aligned, common_records, _, length_mismatches = align_variant_payloads(
        payloads,
        CONFIG["main_model_key"],
    )

    blocks = {
        key: build_patient_transition_blocks(
            trajectories,
            common_records,
            CONFIG["persistence_lag"],
        )
        for key, trajectories in aligned.items()
    }

    ci, diff_ci = bootstrap_model_metrics(
        blocks,
        CONFIG["main_model_key"],
    )

    metric_rows = []
    for key, trajectories in aligned.items():
        print(f"\n  headline metrics: {key}")
        metrics = metrics_from_blocks(
            blocks[key],
            include_lyapunov=True,
            trajectories=trajectories,
        )
        reference_geometry = silhouette_and_dwell_reference(trajectories)
        metrics["participation_ratio"] = participation_ratio(trajectories)
        metrics["reference_silhouette_k5_pca10"] = reference_geometry["silhouette"]
        metrics["reference_mean_dwell_k5_pca10"] = reference_geometry["mean_dwell"]
        metrics["reference_dwell_z_vs_shuffle"] = reference_geometry[
            "dwell_z_vs_within_patient_shuffle"
        ]

        row = {
            "model_key": key,
            "n_patients_common": len(trajectories),
            **metrics,
        }
        for metric in [
            "rho_jaccard",
            "beta_jaccard_common_spec",
            "persistence_d",
            "direction_large_minus_small",
        ]:
            row[f"{metric}_ci95_lo"] = ci[key][metric]["lo"]
            row[f"{metric}_ci95_hi"] = ci[key][metric]["hi"]
        metric_rows.append(row)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_path = os.path.join(
        output_dir, "B_model_variant_metrics.csv"
    )
    metrics_df.to_csv(metrics_path, index=False)

    difference_rows = []
    for key, metric_results in diff_ci.items():
        for metric, result in metric_results.items():
            difference_rows.append({
                "comparison": f"{key} minus {CONFIG['main_model_key']}",
                "model_key": key,
                "reference_model": CONFIG["main_model_key"],
                "metric": metric,
                "paired_bootstrap_mean_difference": result["mean"],
                "ci95_lo": result["lo"],
                "ci95_hi": result["hi"],
                "ci_excludes_zero": bool(
                    np.isfinite(result["lo"])
                    and np.isfinite(result["hi"])
                    and (result["lo"] > 0 or result["hi"] < 0)
                ),
            })

    differences_df = pd.DataFrame(difference_rows)
    differences_path = os.path.join(
        output_dir, "B_model_variant_paired_differences.csv"
    )
    differences_df.to_csv(differences_path, index=False)

    return (
        metrics_df,
        differences_df,
        failures,
        length_mismatches,
        list(payloads),
    )


def make_summary_pdf(
    sensitivity_df,
    kde_df,
    untrained_df,
    variant_metrics_df,
    output_dir,
):
    path = os.path.join(output_dir, "meta_review_control_oa_summary.pdf")

    with PdfPages(path) as pdf:
        pivot = sensitivity_df.pivot(
            index="pca_dim",
            columns="k",
            values="dwell_z_vs_within_patient_shuffle",
        )
        fig, ax = plt.subplots(figsize=(9, 5.5))
        image = ax.imshow(pivot.values, aspect="auto")
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel("Cluster count k")
        ax.set_ylabel("PCA dimensions used for clustering")
        ax.set_title("Dwell enrichment relative to within-patient shuffle")
        cbar = fig.colorbar(image, ax=ax)
        cbar.set_label("z score")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        for plane, group in kde_df.groupby("plane"):
            group = group.sort_values("bandwidth_factor")
            ax.plot(
                group["bandwidth_factor"],
                group["n_density_modes"],
                marker="o",
                label=plane,
            )
        ax.set_xlabel("KDE bandwidth factor")
        ax.set_ylabel("Number of density modes")
        ax.set_title("Density-mode count depends on projection and smoothing")
        ax.legend()
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        x = untrained_df["k"].to_numpy()
        trained = untrained_df["trained_mean_dwell"].to_numpy()
        untrained = untrained_df["untrained_mean_dwell_mean"].to_numpy()
        sd = untrained_df["untrained_mean_dwell_sd"].to_numpy()
        ax.plot(x, trained, marker="o", label="Trained")
        ax.plot(x, untrained, marker="o", label="Untrained mean")
        ax.fill_between(x, untrained - sd, untrained + sd, alpha=0.2)
        ax.set_xlabel("Cluster count k")
        ax.set_ylabel("Mean dwell")
        ax.set_title("Dwell across cluster count: trained vs untrained encoders")
        ax.legend()
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        selected = [
            "rho_jaccard",
            "persistence_d",
            "direction_large_minus_small",
            "lyapunov_slope",
        ]
        labels = [
            "Jaccard-step rho",
            "Persistence d",
            "Direction contrast",
            "Lyapunov slope",
        ]
        models = variant_metrics_df["model_key"].tolist()
        values = variant_metrics_df[selected].to_numpy(dtype=float)

        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for axis, column_index, title in zip(
            axes.ravel(),
            range(len(selected)),
            labels,
        ):
            axis.bar(models, values[:, column_index])
            axis.axhline(0, linewidth=0.8)
            axis.set_title(title)
            axis.tick_params(axis="x", rotation=30)
        fig.suptitle("Robustness across existing model checkpoints")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    return path


def range_text(series, digits=3):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) == 0:
        return "NA"
    return f"{values.min():.{digits}f} to {values.max():.{digits}f}"


def write_paper_ready_summary(
    sensitivity_df,
    stability_df,
    kde_df,
    untrained_df,
    variant_metrics_df,
    variant_differences_df,
    failures,
    output_dir,
):
    lines = []
    lines.append("META-REVIEW CONTROL OA — PAPER-READY SUMMARY")
    lines.append("=" * 78)
    lines.append("")
    lines.append("A. Analysis-choice robustness")
    lines.append(
        f"- Tested k={min(CONFIG['cluster_k_values'])}–"
        f"{max(CONFIG['cluster_k_values'])} and PCA dimensions "
        f"{CONFIG['cluster_pca_dims']}."
    )
    lines.append(
        "- Dwell z scores against within-patient shuffle ranged from "
        f"{range_text(sensitivity_df['dwell_z_vs_within_patient_shuffle'])}."
    )
    lines.append(
        "- Silhouette values across settings ranged from "
        f"{range_text(sensitivity_df['silhouette'])}."
    )
    lines.append(
        "- K-means initialization stability at k="
        f"{CONFIG['stability_reference_k']} had mean ARI values ranging from "
        f"{range_text(stability_df['ari_mean'])} across PCA dimensions."
    )
    lines.append(
        "- The number of density modes ranged from "
        f"{int(kde_df['n_density_modes'].min())} to "
        f"{int(kde_df['n_density_modes'].max())} across PCA planes and "
        "bandwidths; this number should therefore not be interpreted as a "
        "robust clinical regime count."
    )
    n_exceed = int(untrained_df["trained_exceeds_all_untrained_dwell"].sum())
    lines.append(
        f"- Trained dwell exceeded all {CONFIG['n_untrained_encoders']} "
        f"untrained encoders at {n_exceed}/"
        f"{len(untrained_df)} tested k values."
    )
    lines.append("")
    lines.append("B. Existing-checkpoint robustness")
    lines.append(
        "- Successfully analyzed checkpoints: "
        + ", ".join(variant_metrics_df["model_key"].astype(str))
        + "."
    )
    lines.append(
        "- Jaccard-step Spearman rho across checkpoints: "
        + range_text(variant_metrics_df["rho_jaccard"], 4)
        + "."
    )
    lines.append(
        "- Persistence Cohen d across checkpoints: "
        + range_text(variant_metrics_df["persistence_d"], 4)
        + "."
    )
    lines.append(
        "- Large-minus-small post-update direction contrast across checkpoints: "
        + range_text(
            variant_metrics_df["direction_large_minus_small"], 4
        )
        + "."
    )
    lines.append(
        "- Lyapunov-style slopes across checkpoints: "
        + range_text(variant_metrics_df["lyapunov_slope"], 4)
        + "."
    )
    if len(variant_differences_df):
        n_sig = int(variant_differences_df["ci_excludes_zero"].sum())
        lines.append(
            f"- {n_sig}/{len(variant_differences_df)} paired cross-checkpoint "
            "differences had a 95% bootstrap CI excluding zero."
        )
    if failures:
        lines.append("- Checkpoints not analyzed:")
        for failure in failures:
            lines.append(
                f"  * {failure['model_key']}: {failure['error']}"
            )

    lines.append("")
    lines.append("Suggested Results paragraph template")
    lines.append("-" * 78)
    lines.append(
        "Sensitivity analyses varied the cluster count, the number of principal "
        "components used for clustering, the two-dimensional PCA plane, and the "
        "kernel-density bandwidth. The exact number of density minima varied "
        "across projection and smoothing choices, supporting its treatment as "
        "descriptive rather than as a stable regime count. In contrast, the "
        "classification of dwell-like occupancy relative to within-patient "
        "shuffling and untrained encoders was evaluated across the full parameter "
        "sweep (Table X)."
    )
    lines.append("")
    lines.append(
        "Across the existing trained checkpoint variants, code-set calibration, "
        "persistence, post-update directionality, and Lyapunov-style divergence "
        "were recomputed on the common patient cohort using scale-free metrics "
        "and paired patient bootstrap. The resulting ranges and paired contrasts "
        "are reported in Table X. These analyses test robustness across available "
        "model variants, but do not constitute independent training replications "
        "or external validation."
    )
    lines.append("")
    lines.append("Do not paste the templates unchanged until the CSV results are reviewed.")

    path = os.path.join(output_dir, "paper_ready_summary.txt")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return path


def main():
    seed = CONFIG["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    output_dir = ensure_dir(CONFIG["output_dir"])
    cache_dir = ensure_dir(CONFIG["cache_dir"])

    pipeline_path = resolve_pipeline_file(CONFIG["pipeline_file"])
    rrv = load_module(pipeline_path, "rrv_meta_review_control_oa")

    tee = Tee(os.path.join(output_dir, "run_log.txt"))
    old_stdout = sys.stdout
    sys.stdout = tee

    results = {
        "config": copy.deepcopy(CONFIG),
        "pipeline_path": str(pipeline_path),
    }

    try:
        banner("META-REVIEW CONTROL OA")
        print(f"  pipeline: {pipeline_path}")
        print(f"  output:   {Path(output_dir).resolve()}")
        print("  order:    analysis-choice robustness, then model variants")

        banner("LOAD MAIN TRAINED MODEL")
        main_payload = extract_variant(
            rrv,
            CONFIG["main_model_key"],
            cache_dir,
        )
        main_trajectories = main_payload["trajectories"]

        print(
            f"  main patients: {len(main_payload['patient_ids'])}; "
            f"encounter states: {sum(len(x) for x in main_trajectories)}"
        )

        sensitivity_df, stability_df, pca, z_pca = run_cluster_sensitivity(
            main_trajectories,
            output_dir,
        )
        kde_df = run_kde_sensitivity(z_pca, output_dir)
        untrained_df = run_untrained_k_sweep(
            rrv,
            main_payload,
            output_dir,
            cache_dir,
        )

        results["analysis_choice_robustness"] = {
            "n_settings": len(sensitivity_df),
            "cluster_csv": "A_analysis_choice_sensitivity.csv",
            "initialization_csv": "A_kmeans_initialization_stability.csv",
            "kde_csv": "A_kde_mode_sensitivity.csv",
            "untrained_csv": "A_untrained_k_sweep.csv",
        }

        (
            variant_metrics_df,
            variant_differences_df,
            failures,
            length_mismatches,
            successful_models,
        ) = run_model_variant_robustness(
            rrv,
            output_dir,
            cache_dir,
            main_payload,
        )

        results["model_variant_robustness"] = {
            "successful_models": successful_models,
            "failures": failures,
            "length_mismatches": length_mismatches,
            "metrics_csv": "B_model_variant_metrics.csv",
            "paired_differences_csv": "B_model_variant_paired_differences.csv",
        }

        pdf_path = make_summary_pdf(
            sensitivity_df,
            kde_df,
            untrained_df,
            variant_metrics_df,
            output_dir,
        )
        summary_path = write_paper_ready_summary(
            sensitivity_df,
            stability_df,
            kde_df,
            untrained_df,
            variant_metrics_df,
            variant_differences_df,
            failures,
            output_dir,
        )

        results["summary_pdf"] = pdf_path
        results["paper_ready_summary"] = summary_path
        save_json(
            os.path.join(
                output_dir,
                "meta_review_control_oa_results.json",
            ),
            results,
        )

        banner("DONE")
        print(f"  summary PDF:  {pdf_path}")
        print(f"  paper summary:{summary_path}")
        print(
            "  Send back the CSV files, paper_ready_summary.txt, and run_log.txt. "
            "The manuscript wording must be based on the actual output."
        )

    except Exception as exc:
        banner("FATAL ERROR", "!")
        print(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        results["fatal_error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        save_json(
            os.path.join(
                output_dir,
                "meta_review_control_oa_results.ERROR.json",
            ),
            results,
        )
        raise
    finally:
        sys.stdout = old_stdout
        tee.close()


if __name__ == "__main__":
    main()
