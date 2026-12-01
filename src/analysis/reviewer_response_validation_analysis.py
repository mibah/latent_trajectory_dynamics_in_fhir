import os
import re
import sys
import csv
import glob
import json
import math
import time
import copy
import hashlib
import random
import warnings
import traceback
from datetime import datetime
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

try:
    import pandas as pd
except Exception as _e:
    raise ImportError(
        "This script requires pandas for the reviewer-response tables. "
        "Install with: pip install pandas"
    ) from _e

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)



MODEL_REGISTRY = {
    "skip": {
        "checkpoint_subdir": "skip_experi_sup_graph_gat_read",
        "model_type": "skip",
    },
    "no_edge_clean": {
        "checkpoint_subdir": "loss_experi_no_edge_sup_graph_gat_read_experiment",
        "model_type": "no_edge_clean",
    },
    "dynamics": {
        "checkpoint_subdir": "loss_experi_no_edge_dynamic",
        "model_type": "dynamics",
    },
    "vanilla": {
        "checkpoint_subdir": "vanilla_sup_graph_gat_read",
        "model_type": "vanilla",
    },
}

CONFIG = {
    "project_root": ".",
    "active_model_key": "skip",

    "run_model_variant_robustness": False,
    "model_variant_keys": ["skip", "no_edge_clean", "dynamics"],

    "config_yaml":
        "src/configurations/sup_graph_gat_config.yaml",
    "config_yaml_name": "sup_graph_gat_config.yaml",
    "data_path_fallback": "data/paris",
    "force_fresh_processing": False,
    "init_feature_dim": 64,

    "output_dir": "reviewer_response_validation_output",
    "max_patients": None,
    "min_encounters": 3,
    "max_trajectory_length": 80,
    "save_latent_npz": True,

    "schema_audit_max_files": None,
    "schema_examples_to_save": 12,

    "large_jump_quantile": 0.90,
    "small_jump_quantile": 0.50,
    "n_bootstrap": 500,
    "scatter_max_points": 6000,
    "transition_examples_top_n": 80,

    "n_permutations": 100,
    "jump_persistence_max_lag": 8,
    "n_attractors": 5,
    "n_pca_components": 10,

    "min_token_count": 20,
    "min_context_count": 20,
    "top_n_tokens": 40,
    "cooc_top_vocab": 350,
    "cooc_top_pairs": 500,

    "setting_tokens": ["AMB", "IMP", "EMER", "PRENC", "HH", "SS", "VR", "NA"],

    "seed": 42,
}



class Tee:
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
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
    line = char * 82
    print(f"\n{line}\n  {title}\n{line}")


def subbanner(title):
    print(f"\n--- {title} ---")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def stable_hash(value, n=12):
    if value is None:
        value = "None"
    h = hashlib.sha256(str(value).encode("utf-8")).hexdigest()
    return h[:n]


def to_builtin(obj):
    """Convert numpy/pandas objects so json.dump can serialize results."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if not np.isfinite(obj):
            return None
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if pd.isna(obj) if not isinstance(obj, (list, tuple, dict, np.ndarray)) else False:
        return None
    return obj


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_builtin(obj), f, indent=2, ensure_ascii=False)


def write_text(path, txt):
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)


def safe_div(a, b, default=np.nan):
    return default if b == 0 else a / b


def parse_date_maybe(x):
    if x is None:
        return None
    if isinstance(x, (datetime,)):
        return x
    s = str(x).strip()
    if not s or s.lower() in {"none", "nan", "nat", "na"}:
        return None
    for fmt in ["%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d.%m.%Y"]:
        try:
            return datetime.strptime(s[:19], fmt)
        except Exception:
            pass
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def infer_node_type(node_key=None, attributes=None):
    attributes = attributes or {}
    label = str(attributes.get("label", ""))
    key = str(node_key or "")
    for s in [key, label]:
        if ":" in s:
            return s.split(":", 1)[0]
    return "Unknown"


def normalize_code(code):
    if code is None:
        return None
    c = str(code).strip()
    if not c or c.lower() in {"none", "nan", "null"}:
        return None
    return c


def infer_code_family(code, setting_tokens=None):
    c = normalize_code(code)
    if c is None:
        return "missing"
    setting_tokens = set(setting_tokens or [])
    if c in setting_tokens:
        return "Encounter"
    if c.startswith("OPS") or c.startswith("OPS_"):
        return "OPS"
    if re.match(r"^[A-Z][0-9][0-9A-Z]?(\.|$|_[0-9A-Z])", c):
        return "ICD"
    if re.match(r"^[A-Z][0-9][0-9A-Z]?$", c):
        return "ICD"
    return "Other"


def is_real_code(code):
    c = normalize_code(code)
    return c is not None and c not in {"End", "Encounter"}


def jaccard_distance(a, b):
    a = set([x for x in a if is_real_code(x)])
    b = set([x for x in b if is_real_code(x)])
    u = a | b
    if not u:
        return 0.0
    return 1.0 - len(a & b) / len(u)


def shannon_entropy(counter):
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    p = np.array([v / total for v in counter.values() if v > 0], dtype=float)
    return float(-(p * np.log2(p)).sum())


def rankdata_simple(x):
    s = pd.Series(np.asarray(x, dtype=float))
    return s.rank(method="average").to_numpy(dtype=float)


def corr_pair(x, y, method="spearman"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, int(len(x))
    if scipy_stats is not None:
        try:
            if method == "spearman":
                r, p = scipy_stats.spearmanr(x, y)
            else:
                r, p = scipy_stats.pearsonr(x, y)
            return float(r), float(p), int(len(x))
        except Exception:
            pass
    if method == "spearman":
        x = rankdata_simple(x)
        y = rankdata_simple(y)
    r = np.corrcoef(x, y)[0, 1]
    return float(r), np.nan, int(len(x))


def bootstrap_corr_ci(x, y, method="spearman", n_boot=500, seed=42, alpha=0.95):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = len(x)
    if n < 5:
        return np.nan, np.nan
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r, _, _ = corr_pair(x[idx], y[idx], method=method)
        if np.isfinite(r):
            vals.append(r)
    if not vals:
        return np.nan, np.nan
    lo = np.percentile(vals, (1 - alpha) / 2 * 100)
    hi = np.percentile(vals, (1 + alpha) / 2 * 100)
    return float(lo), float(hi)


def log_odds_enrichment(group_sets, background_sets, min_count=20, alpha=0.5):
    """Log-odds enrichment of code presence in group vs rest/background."""
    all_counter = Counter()
    for s in background_sets:
        all_counter.update(set(s))
    group_counter = Counter()
    for s in group_sets:
        group_counter.update(set(s))

    n_all = len(background_sets)
    n_group = len(group_sets)
    vocab = [c for c, n in all_counter.items() if n >= min_count]
    rows = []
    for code in vocab:
        a = group_counter.get(code, 0)
        b = n_group - a
        c = all_counter.get(code, 0) - a
        d = (n_all - n_group) - c
        if a <= 0:
            continue
        log_odds = np.log((a + alpha) / (b + alpha)) - np.log((c + alpha) / (d + alpha))
        odds_ratio = np.exp(log_odds)
        p_group = safe_div(a, n_group, 0.0)
        p_rest = safe_div(c, n_all - n_group, 0.0)
        rows.append({
            "code": code,
            "family": infer_code_family(code, CONFIG.get("setting_tokens", [])),
            "log_odds": float(log_odds),
            "odds_ratio": float(odds_ratio),
            "p_group": float(p_group),
            "p_rest": float(p_rest),
            "count_group": int(a),
            "count_background": int(all_counter.get(code, 0)),
            "n_group": int(n_group),
            "n_background": int(n_all),
        })
    rows.sort(key=lambda r: r["log_odds"], reverse=True)
    return pd.DataFrame(rows)



def apply_active_model_to_config(cfg):
    cfg = dict(cfg)
    key = cfg["active_model_key"]
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown active_model_key={key!r}; available={list(MODEL_REGISTRY)}")
    cfg.update(MODEL_REGISTRY[key])
    return cfg


def build_model_for_type(model_type, model_cfg, device):
    """Dispatch used in your previous scripts; add new model classes here later."""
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
    elif model_type == "dynamics":
        from src.nn_models.GVAE_paris_experi_loss_no_edge_clean_dynamic import (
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
            "Add a branch in build_model_for_type() and a MODEL_REGISTRY entry."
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
    print(f"  active_model_key:      {cfg['active_model_key']}")
    print(f"  checkpoint_subdir:     {cfg['checkpoint_subdir']}")
    print(f"  model_type:            {cfg['model_type']}")

    ckpt_dir = os.path.join(project_root, "src/checkpoints", cfg["checkpoint_subdir"])
    ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
    model_config_path = os.path.join(ckpt_dir, "best_model_config.json")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not os.path.isfile(model_config_path):
        raise FileNotFoundError(f"Model config not found: {model_config_path}")

    with open(model_config_path, "r", encoding="utf-8") as f:
        model_config = json.load(f)
    print(f"  model config:          {model_config_path}")
    for k in ["in_channels", "latent_dim", "context_dim", "classes", "largest_encounter_size"]:
        print(f"    {k:<22}= {model_config.get(k)}")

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

    raw_dir = os.path.join(data_path, "raw")
    print(f"\n  analysing dataset folder: {raw_dir}")
    data_meta = analyze_dataset(raw_dir)

    label_codes = main_context["icd_codes"] if main_context else None
    context_drop = main_context["context_drop"] if main_context else []
    embedding_t = main_context["embedding_type"] if main_context else "svd"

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
    if not getattr(dataset, "id_to_labels_map", None):
        all_codes = set()
        for meta in dataset.meta.values():
            for code in meta.get("node_content_list", []):
                if is_real_code(code):
                    all_codes.add(code)
        dataset.id_to_labels_map = {i: c for i, c in enumerate(sorted(all_codes))}

    print(f"  dataset size:          {len(dataset)} patients")
    print(f"  vocabulary:            {len(dataset.id_to_labels_map)} codes/tokens")

    model = build_model_for_type(cfg["model_type"], model_config, device)
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    print(f"  checkpoint:            {ckpt_path}  (loaded OK)")

    return model, dataset, device, model_config, data_path



def iter_raw_json_files(raw_dir, max_files=None):
    paths = sorted(glob.glob(os.path.join(raw_dir, "*.json")))
    if not paths:
        paths = sorted(glob.glob(os.path.join(raw_dir, "**", "*.json"), recursive=True))
    if max_files is not None:
        paths = paths[:int(max_files)]
    return paths


def validate_patient_json_obj(obj, source_name, setting_tokens):
    errors = []
    warnings_ = []
    if not isinstance(obj, dict):
        return None, ["root is not a JSON object"], []

    nodes = obj.get("nodes", None)
    edges = obj.get("edges", None)
    attrs = obj.get("attributes", {}) or {}
    if not isinstance(nodes, list):
        errors.append("missing/non-list nodes")
        nodes = []
    if not isinstance(edges, list):
        errors.append("missing/non-list edges")
        edges = []
    if not isinstance(attrs, dict):
        warnings_.append("attributes is not an object")
        attrs = {}

    node_keys = []
    duplicate_node_keys = 0
    node_type_counter = Counter()
    code_counter = Counter()
    code_family_counter = Counter()
    missing_code_count = 0
    node_time_count = 0
    invalid_time_count = 0
    encounter_node_count = 0
    condition_node_count = 0
    procedure_node_count = 0

    for node in nodes:
        if not isinstance(node, dict):
            errors.append("node is not object")
            continue
        key = node.get("key")
        if key is None:
            errors.append("node missing key")
        else:
            node_keys.append(str(key))
        at = node.get("attributes", {}) or {}
        ntype = infer_node_type(key, at)
        node_type_counter[ntype] += 1
        if ntype == "Encounter":
            encounter_node_count += 1
        elif ntype == "Condition":
            condition_node_count += 1
        elif ntype == "Procedure":
            procedure_node_count += 1

        code = normalize_code(at.get("code"))
        if code is None:
            missing_code_count += 1
        else:
            code_counter[code] += 1
            code_family_counter[infer_code_family(code, setting_tokens)] += 1
        dt = parse_date_maybe(at.get("time"))
        if at.get("time") is not None:
            if dt is None:
                invalid_time_count += 1
            else:
                node_time_count += 1

    unique_keys = set(node_keys)
    duplicate_node_keys = len(node_keys) - len(unique_keys)
    if duplicate_node_keys > 0:
        errors.append(f"duplicate node keys: {duplicate_node_keys}")

    invalid_edges = 0
    edge_label_counter = Counter()
    undirected_edges = 0
    for edge in edges:
        if not isinstance(edge, dict):
            errors.append("edge is not object")
            continue
        s = edge.get("source")
        t = edge.get("target")
        if s not in unique_keys or t not in unique_keys:
            invalid_edges += 1
        at = edge.get("attributes", {}) or {}
        edge_label_counter[str(at.get("label", "<missing>"))] += 1
        if edge.get("undirected"):
            undirected_edges += 1
    if invalid_edges > 0:
        errors.append(f"edges referencing missing nodes: {invalid_edges}")

    patient_reference = attrs.get("patient_reference") or attrs.get("id") or source_name
    demo = attrs.get("demographics", {}) or {}
    row = {
        "source_file": source_name,
        "patient_hash": stable_hash(patient_reference),
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "n_unique_codes": len(code_counter),
        "n_missing_codes": missing_code_count,
        "missing_code_rate": safe_div(missing_code_count, len(nodes), 0.0),
        "n_nodes_with_time": node_time_count,
        "n_invalid_times": invalid_time_count,
        "n_encounter_nodes": encounter_node_count,
        "n_condition_nodes": condition_node_count,
        "n_procedure_nodes": procedure_node_count,
        "n_invalid_edges": invalid_edges,
        "n_undirected_edges": undirected_edges,
        "class": attrs.get("class"),
        "mortality": attrs.get("mortality"),
        "readmission": attrs.get("readmission"),
        "drg": attrs.get("drg"),
        "age": demo.get("Age"),
        "sex": demo.get("Sex"),
        "state": demo.get("State"),
        "schema_error_count": len(errors),
        "schema_warning_count": len(warnings_),
        "schema_errors": "; ".join(errors[:10]),
        "schema_warnings": "; ".join(warnings_[:10]),
    }
    counters = {
        "node_type_counter": node_type_counter,
        "code_counter": code_counter,
        "code_family_counter": code_family_counter,
        "edge_label_counter": edge_label_counter,
    }
    return row, errors, warnings_, counters


def analysis_schema_audit(data_path, output_dir, cfg):
    banner("ANALYSIS A · DATASET/SCHEMA REPRODUCIBILITY AUDIT")
    raw_dir = os.path.join(data_path, "raw")
    paths = iter_raw_json_files(raw_dir, cfg.get("schema_audit_max_files"))
    print(f"  raw_dir:       {raw_dir}")
    print(f"  JSON files:    {len(paths)}")
    if not paths:
        print("  no raw JSON files found; skipping schema audit.")
        return {"n_files": 0, "skipped": True}

    rows = []
    global_node_types = Counter()
    global_code_families = Counter()
    global_edge_labels = Counter()
    global_codes = Counter()
    examples = []
    failures = []
    t0 = time.time()

    for i, path in enumerate(paths):
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            row, errors, warns, counters = validate_patient_json_obj(
                obj, os.path.basename(path), cfg.get("setting_tokens", []))
            if row is not None:
                rows.append(row)
                global_node_types.update(counters["node_type_counter"])
                global_code_families.update(counters["code_family_counter"])
                global_edge_labels.update(counters["edge_label_counter"])
                global_codes.update(counters["code_counter"])
                if len(examples) < cfg.get("schema_examples_to_save", 12):
                    examples.append({
                        "source_file": os.path.basename(path),
                        "patient_hash": row["patient_hash"],
                        "n_nodes": row["n_nodes"],
                        "n_edges": row["n_edges"],
                        "n_unique_codes": row["n_unique_codes"],
                        "n_encounter_nodes": row["n_encounter_nodes"],
                        "class": row["class"],
                        "mortality": row["mortality"],
                        "demographics_available": {
                            "age": row["age"] is not None,
                            "sex": row["sex"] is not None,
                            "state": row["state"] is not None,
                        },
                    })
        except Exception as e:
            failures.append({"file": os.path.basename(path), "error": repr(e)})
        if (i + 1) % 1000 == 0:
            print(f"  processed {i+1}/{len(paths)} JSONs …")

    df = pd.DataFrame(rows)
    audit_csv = os.path.join(output_dir, "A_schema_audit_per_patient.csv")
    df.to_csv(audit_csv, index=False)

    node_types_csv = os.path.join(output_dir, "A_schema_node_type_counts.csv")
    pd.DataFrame(global_node_types.most_common(), columns=["node_type", "count"]).to_csv(node_types_csv, index=False)
    family_csv = os.path.join(output_dir, "A_schema_code_family_counts.csv")
    pd.DataFrame(global_code_families.most_common(), columns=["code_family", "count"]).to_csv(family_csv, index=False)
    code_csv = os.path.join(output_dir, "A_schema_top_codes.csv")
    pd.DataFrame(global_codes.most_common(500), columns=["code", "count"]).to_csv(code_csv, index=False)

    summary = {
        "n_files_found": len(paths),
        "n_files_loaded": int(len(df)),
        "n_failures": len(failures),
        "total_nodes": int(df["n_nodes"].sum()) if len(df) else 0,
        "total_edges": int(df["n_edges"].sum()) if len(df) else 0,
        "total_encounter_nodes": int(df["n_encounter_nodes"].sum()) if len(df) else 0,
        "total_condition_nodes": int(df["n_condition_nodes"].sum()) if len(df) else 0,
        "total_procedure_nodes": int(df["n_procedure_nodes"].sum()) if len(df) else 0,
        "unique_codes_global": int(len(global_codes)),
        "missing_code_rate_weighted": float(df["n_missing_codes"].sum() / max(df["n_nodes"].sum(), 1)) if len(df) else None,
        "patients_with_schema_errors": int((df["schema_error_count"] > 0).sum()) if len(df) else 0,
        "invalid_edges_total": int(df["n_invalid_edges"].sum()) if len(df) else 0,
        "node_type_counts": dict(global_node_types),
        "code_family_counts": dict(global_code_families),
        "edge_label_counts_top": dict(global_edge_labels.most_common(30)),
        "examples": examples,
        "failures_first_20": failures[:20],
        "seconds": round(time.time() - t0, 2),
        "csv_files": [audit_csv, node_types_csv, family_csv, code_csv],
    }
    write_json(os.path.join(output_dir, "A_schema_audit_summary.json"), summary)

    print(f"  loaded JSONs:           {summary['n_files_loaded']}")
    print(f"  total nodes/edges:      {summary['total_nodes']} / {summary['total_edges']}")
    print(f"  encounter nodes:        {summary['total_encounter_nodes']}")
    print(f"  unique codes:           {summary['unique_codes_global']}")
    print(f"  missing code rate:      {summary['missing_code_rate_weighted']:.4f}")
    print(f"  schema-error patients:  {summary['patients_with_schema_errors']}")
    print(f"  saved:                  {audit_csv}")

    pdf_path = os.path.join(output_dir, "A_schema_audit.pdf")
    with PdfPages(pdf_path) as pdf:
        if len(df):
            fig, ax = plt.subplots(figsize=(8, 4.5))
            vals = pd.Series(global_node_types).sort_values(ascending=True)
            vals.plot(kind="barh", ax=ax)
            ax.set_xlabel("Count")
            ax.set_title("Node types in raw JSON graphs")
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

            fig, ax = plt.subplots(figsize=(8, 4.5))
            fam = pd.Series(global_code_families).sort_values(ascending=True)
            fam.plot(kind="barh", ax=ax)
            ax.set_xlabel("Count")
            ax.set_title("Code families inferred from node attributes.code")
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.hist(df["n_encounter_nodes"].dropna(), bins=60, alpha=0.85)
            ax.axvline(df["n_encounter_nodes"].median(), linestyle="--", label="median")
            ax.set_xlabel("Encounter nodes per patient JSON")
            ax.set_ylabel("Patients")
            ax.set_title("Longitudinal depth distribution")
            ax.legend()
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.scatter(df["n_nodes"], df["n_edges"], s=8, alpha=0.35)
            ax.set_xlabel("Nodes")
            ax.set_ylabel("Edges")
            ax.set_title("Graph size consistency")
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

            top_codes = pd.Series(global_codes).sort_values(ascending=False).head(30)[::-1]
            fig, ax = plt.subplots(figsize=(8, 7))
            top_codes.plot(kind="barh", ax=ax)
            ax.set_xlabel("Occurrences")
            ax.set_title("Top 30 documented codes/tokens")
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    print(f"  saved:                  {pdf_path}")
    return summary



def meta_list(meta, candidates):
    for key in candidates:
        v = meta.get(key)
        if isinstance(v, (list, tuple)):
            return v
    return None


def node_time_from_meta(meta, idx):
    candidates = [
        "node_time_list", "node_times", "time_list", "node_date_list", "node_dates",
        "date_list", "node_timestamp_list", "timestamp_list",
    ]
    lst = meta_list(meta, candidates)
    if lst is None or idx >= len(lst):
        return None
    return lst[idx]


def node_key_from_meta(meta, idx):
    candidates = [
        "node_key_list", "node_keys", "node_label_list", "node_labels",
        "node_name_list", "node_names", "node_id_list", "node_ids",
    ]
    lst = meta_list(meta, candidates)
    if lst is None or idx >= len(lst):
        return None
    return lst[idx]


def summarize_encounter_record(meta, enc_name, node_tuples, patient_id, setting_tokens):
    node_content = meta.get("node_content_list", [])
    codes = []
    node_indices = []
    times = []
    node_keys = []
    for tup in node_tuples:
        try:
            node_idx = int(tup[0])
        except Exception:
            continue
        node_indices.append(node_idx)
        if node_idx < len(node_content):
            code = normalize_code(node_content[node_idx])
            if is_real_code(code):
                codes.append(code)
        t = node_time_from_meta(meta, node_idx)
        if t is not None:
            times.append(str(t))
        k = node_key_from_meta(meta, node_idx)
        if k is not None:
            node_keys.append(str(k))

    code_families = Counter(infer_code_family(c, setting_tokens) for c in codes)
    setting = None
    for c in codes:
        if c in set(setting_tokens):
            setting = c
            break
    parsed_times = [parse_date_maybe(t) for t in times]
    parsed_times = [t for t in parsed_times if t is not None]
    encounter_time = None
    if parsed_times:
        encounter_time = min(parsed_times).date().isoformat()

    return {
        "patient_id": patient_id,
        "patient_hash": stable_hash(patient_id),
        "encounter_name": str(enc_name),
        "encounter_time": encounter_time,
        "encounter_type": setting,
        "codes": list(codes),
        "unique_codes": sorted(set(codes)),
        "n_codes": int(len(codes)),
        "n_unique_codes": int(len(set(codes))),
        "n_icd": int(code_families.get("ICD", 0)),
        "n_ops": int(code_families.get("OPS", 0)),
        "n_setting": int(code_families.get("Encounter", 0)),
        "node_indices": node_indices,
        "node_keys": node_keys[:20],
    }


def extract_encoder_input_after_gat(model, data):
    """Replicate the GAT preprocessing used before extract_encoder_gru_trajectory."""
    x = data.x
    enc = model.encoder
    if getattr(enc, "successor_type_embedding", None) is not None and hasattr(data, "y_hat"):
        indices = data.y_hat.squeeze(-1)
        indices = indices.clamp(min=0, max=enc.successor_type_embedding.num_embeddings - 1)
        x = enc.successor_type_embedding(indices)
    x = enc.gat1(x, data.edge_index).relu()
    if hasattr(enc, "bn1"):
        x = enc.bn1(x)
    x = enc.gat2(x, data.edge_index).relu()
    if hasattr(enc, "bn2"):
        x = enc.bn2(x)
    return x


def extract_per_encounter_embeddings(model, dataset, device, cfg):
    banner("STEP 2 · EXTRACTING LATENT TRAJECTORIES + ENCOUNTER CODE RECORDS")

    from torch_geometric.loader import DataLoader

    trajectories = []
    patient_ids = []
    encounter_records = []
    all_node_embs = []
    all_node_codes = []
    skipped = 0
    failed = 0
    n_seen = 0
    enc_counts = []
    fallback_mean_pool_count = 0

    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    setting_tokens = cfg.get("setting_tokens", [])

    with torch.no_grad():
        for batch_idx, data in enumerate(loader):
            if cfg["max_patients"] is not None and n_seen >= cfg["max_patients"]:
                break
            try:
                data = data.to(device)
                meta_idx = int(data.meta_id.item())
                meta = dataset.meta[meta_idx]
                pid = meta.get("id", meta.get("patient_id", meta_idx))

                mu_pool, logstd_pool, mu_local, logstd_local = model.encoder(
                    data.x, data.edge_index, data, data.batch,
                    context=None, dataset=dataset,
                )
                z_nodes = mu_local.detach().cpu().numpy()

                node_content = meta.get("node_content_list", [])
                for n_idx in range(min(len(node_content), z_nodes.shape[0])):
                    code = normalize_code(node_content[n_idx])
                    if is_real_code(code):
                        all_node_embs.append(z_nodes[n_idx])
                        all_node_codes.append(code)

                enc_dict = meta.get("encounter_to_nodes_idx", {})
                if not enc_dict:
                    skipped += 1
                    continue

                traj_list = []
                enc_names_list = []
                if hasattr(model.encoder, "extract_encoder_gru_trajectory"):
                    x_after_gat = extract_encoder_input_after_gat(model, data)
                    traj_list, enc_names_list = model.encoder.extract_encoder_gru_trajectory(
                        data.meta_id, x_after_gat, dataset, include_end=False,
                    )

                if len(traj_list) > 0:
                    Z = traj_list[0].detach().cpu().numpy()
                    enc_names = list(enc_names_list[0])
                else:
                    fallback_mean_pool_count += 1
                    z_encounters = []
                    enc_names = []
                    for enc_name, node_tuples in enc_dict.items():
                        idxs = []
                        for tup in node_tuples:
                            try:
                                idx = int(tup[0])
                            except Exception:
                                continue
                            if idx < z_nodes.shape[0]:
                                idxs.append(idx)
                        if idxs:
                            z_encounters.append(z_nodes[idxs].mean(axis=0))
                            enc_names.append(enc_name)
                    if not z_encounters:
                        skipped += 1
                        continue
                    Z = np.asarray(z_encounters)

                patient_recs = []
                for enc_name in enc_names:
                    node_tuples = enc_dict.get(enc_name, [])
                    patient_recs.append(summarize_encounter_record(
                        meta, enc_name, node_tuples, pid, setting_tokens))

                T = min(Z.shape[0], len(patient_recs))
                Z = Z[:T]
                patient_recs = patient_recs[:T]

                if T < cfg["min_encounters"]:
                    skipped += 1
                    continue
                if T > cfg["max_trajectory_length"]:
                    Z = Z[: cfg["max_trajectory_length"]]
                    patient_recs = patient_recs[: cfg["max_trajectory_length"]]
                    T = Z.shape[0]

                trajectories.append(Z)
                patient_ids.append(pid)
                encounter_records.append(patient_recs)
                enc_counts.append(T)
                n_seen += 1

                if n_seen <= 2:
                    print(f"  DEBUG patient_hash={stable_hash(pid)} trajectory={Z.shape}, "
                          f"first codes={patient_recs[0].get('unique_codes', [])[:8]}")
            except Exception as e:
                failed += 1
                if failed <= 5:
                    print(f"  FAILED patient batch_idx={batch_idx}: {type(e).__name__}: {e}")
                continue

    total_pts = int(sum(t.shape[0] for t in trajectories))
    latent_dim = int(trajectories[0].shape[1]) if trajectories else None
    print(f"  patients processed:        {n_seen}")
    print(f"  patients skipped:          {skipped}")
    print(f"  patient failures:          {failed}")
    print(f"  fallback mean-pool count:  {fallback_mean_pool_count}")
    if enc_counts:
        print(f"  encounters per patient:    mean={np.mean(enc_counts):.1f}  "
              f"median={np.median(enc_counts):.1f}  max={np.max(enc_counts)}  min={np.min(enc_counts)}")
    print(f"  total encounter states:    {total_pts}")
    print(f"  latent dimensionality:     {latent_dim}")
    print(f"  token embeddings:          {len(all_node_embs)}")

    token_data = None
    if all_node_embs:
        token_data = {"embeddings": np.asarray(all_node_embs), "codes": list(all_node_codes)}
    info = {
        "n_patients": n_seen,
        "n_skipped": skipped,
        "n_failed": failed,
        "fallback_mean_pool_count": fallback_mean_pool_count,
        "total_encounter_states": total_pts,
        "latent_dim": latent_dim,
        "encounters_per_patient_mean": float(np.mean(enc_counts)) if enc_counts else None,
        "encounters_per_patient_median": float(np.median(enc_counts)) if enc_counts else None,
    }
    return trajectories, patient_ids, token_data, encounter_records, info



def transition_rows_from_trajectories(trajectories, encounter_records, cfg):
    rows = []
    setting_tokens = set(cfg.get("setting_tokens", []))
    for pi, (Z, recs) in enumerate(zip(trajectories, encounter_records)):
        T = min(Z.shape[0], len(recs))
        if T < 2:
            continue
        for t in range(T - 1):
            r0 = recs[t]
            r1 = recs[t + 1]
            c0 = set([c for c in r0.get("unique_codes", r0.get("codes", [])) if is_real_code(c)])
            c1 = set([c for c in r1.get("unique_codes", r1.get("codes", [])) if is_real_code(c)])
            added = sorted(c1 - c0)
            dropped = sorted(c0 - c1)
            retained = sorted(c0 & c1)
            fam_added = Counter(infer_code_family(c, setting_tokens) for c in added)
            fam_dropped = Counter(infer_code_family(c, setting_tokens) for c in dropped)
            dt0 = parse_date_maybe(r0.get("encounter_time"))
            dt1 = parse_date_maybe(r1.get("encounter_time"))
            delta_days = None
            if dt0 is not None and dt1 is not None:
                delta_days = (dt1 - dt0).days
            dz = Z[t + 1] - Z[t]
            step = float(np.linalg.norm(dz))
            union_size = len(c0 | c1)
            inter_size = len(c0 & c1)
            type0 = r0.get("encounter_type")
            type1 = r1.get("encounter_type")
            rows.append({
                "patient_index": pi,
                "patient_hash": r0.get("patient_hash", stable_hash(r0.get("patient_id", pi))),
                "t": t,
                "source_encounter": r0.get("encounter_name"),
                "target_encounter": r1.get("encounter_name"),
                "source_time": r0.get("encounter_time"),
                "target_time": r1.get("encounter_time"),
                "time_delta_days": delta_days,
                "latent_step": step,
                "code_jaccard_distance": jaccard_distance(c0, c1),
                "code_overlap": safe_div(inter_size, union_size, 0.0),
                "n_codes_source": len(c0),
                "n_codes_target": len(c1),
                "n_union_codes": union_size,
                "n_retained_codes": len(retained),
                "n_new_codes": len(added),
                "n_dropped_codes": len(dropped),
                "n_new_icd": int(fam_added.get("ICD", 0)),
                "n_new_ops": int(fam_added.get("OPS", 0)),
                "n_new_encounter_tokens": int(fam_added.get("Encounter", 0)),
                "n_dropped_icd": int(fam_dropped.get("ICD", 0)),
                "n_dropped_ops": int(fam_dropped.get("OPS", 0)),
                "source_encounter_type": type0,
                "target_encounter_type": type1,
                "encounter_type_switch": int(type0 is not None and type1 is not None and type0 != type1),
                "added_codes": "|".join(added),
                "dropped_codes": "|".join(dropped),
                "retained_codes": "|".join(retained),
                "source_codes": "|".join(sorted(c0)),
                "target_codes": "|".join(sorted(c1)),
            })
    df = pd.DataFrame(rows)
    if len(df):
        q_large = df["latent_step"].quantile(cfg["large_jump_quantile"])
        q_small = df["latent_step"].quantile(cfg["small_jump_quantile"])
        df["large_jump_threshold"] = q_large
        df["small_jump_threshold"] = q_small
        df["is_large_jump"] = df["latent_step"] >= q_large
        df["is_small_jump"] = df["latent_step"] <= q_small
        df["latent_step_decile"] = pd.qcut(df["latent_step"], q=10, labels=False, duplicates="drop")
    return df


def compute_transition_correlations(df, cfg, prefix=""):
    metrics = [
        "code_jaccard_distance",
        "n_new_codes", "n_dropped_codes", "n_retained_codes",
        "n_new_icd", "n_new_ops", "n_new_encounter_tokens",
        "encounter_type_switch", "time_delta_days",
    ]
    rows = []
    for metric in metrics:
        if metric not in df.columns:
            continue
        x = df["latent_step"].to_numpy(dtype=float)
        y = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=float)
        if metric == "time_delta_days":
            y = np.abs(y)
        r_s, p_s, n_s = corr_pair(x, y, method="spearman")
        r_p, p_p, n_p = corr_pair(x, y, method="pearson")
        lo, hi = bootstrap_corr_ci(
            x, y, method="spearman", n_boot=cfg.get("n_bootstrap", 500),
            seed=cfg.get("seed", 42), alpha=0.95)
        rows.append({
            "analysis": prefix or "observed",
            "metric": metric,
            "n": n_s,
            "spearman_r": r_s,
            "spearman_p": p_s,
            "spearman_ci95_lo": lo,
            "spearman_ci95_hi": hi,
            "pearson_r": r_p,
            "pearson_p": p_p,
        })
    return pd.DataFrame(rows)


def analysis_code_transition_validation(trajectories, encounter_records, output_dir, cfg):
    banner("ANALYSIS B · CODE-LEVEL VALIDATION OF LATENT TRANSITIONS")
    df = transition_rows_from_trajectories(trajectories, encounter_records, cfg)
    if df.empty:
        print("  no transitions found; skipping.")
        return {"skipped": True}, df, pd.DataFrame()

    transition_csv = os.path.join(output_dir, "B_transition_validation_rows.csv")
    df.to_csv(transition_csv, index=False)

    corr_df = compute_transition_correlations(df, cfg)
    corr_csv = os.path.join(output_dir, "B_transition_correlations.csv")
    corr_df.to_csv(corr_csv, index=False)

    large = df[df["is_large_jump"]]
    nonlarge = df[~df["is_large_jump"]]
    group_rows = []
    for col in [
        "code_jaccard_distance", "n_new_codes", "n_dropped_codes", "n_new_icd",
        "n_new_ops", "encounter_type_switch", "time_delta_days",
    ]:
        if col not in df:
            continue
        lv = pd.to_numeric(large[col], errors="coerce").dropna()
        nv = pd.to_numeric(nonlarge[col], errors="coerce").dropna()
        if col == "time_delta_days":
            lv = lv.abs(); nv = nv.abs()
        group_rows.append({
            "metric": col,
            "large_jump_mean": float(lv.mean()) if len(lv) else np.nan,
            "nonlarge_mean": float(nv.mean()) if len(nv) else np.nan,
            "large_jump_median": float(lv.median()) if len(lv) else np.nan,
            "nonlarge_median": float(nv.median()) if len(nv) else np.nan,
            "difference_mean": float(lv.mean() - nv.mean()) if len(lv) and len(nv) else np.nan,
            "n_large": int(len(lv)),
            "n_nonlarge": int(len(nv)),
        })
    group_df = pd.DataFrame(group_rows)
    group_csv = os.path.join(output_dir, "B_large_vs_nonlarge_transition_metrics.csv")
    group_df.to_csv(group_csv, index=False)

    print(f"  transitions:             {len(df)}")
    print(f"  large jump threshold q{cfg['large_jump_quantile']:.2f}: "
          f"{df['large_jump_threshold'].iloc[0]:.4f}")
    print("  key correlations with latent_step:")
    for _, r in corr_df.head(8).iterrows():
        print(f"    {r['metric']:<24} Spearman r={r['spearman_r']:.4f}  "
              f"CI=[{r['spearman_ci95_lo']:.4f}, {r['spearman_ci95_hi']:.4f}]  n={int(r['n'])}")
    print(f"  saved: {transition_csv}")
    print(f"  saved: {corr_csv}")

    pdf_path = os.path.join(output_dir, "B_code_transition_validation.pdf")
    rng = np.random.default_rng(cfg.get("seed", 42))
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(df["latent_step"], bins=70, alpha=0.85)
        ax.axvline(df["large_jump_threshold"].iloc[0], linestyle="--", label="large-jump threshold")
        ax.axvline(df["small_jump_threshold"].iloc[0], linestyle=":", label="small-jump threshold")
        ax.set_xlabel(r"Latent transition size $||z_{t+1}-z_t||$")
        ax.set_ylabel("Transitions")
        ax.set_title("Distribution of latent encounter-transition sizes")
        ax.legend()
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        plot_df = df.copy()
        if len(plot_df) > cfg.get("scatter_max_points", 6000):
            plot_df = plot_df.sample(cfg.get("scatter_max_points", 6000), random_state=cfg.get("seed", 42))
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(plot_df["code_jaccard_distance"], plot_df["latent_step"], s=7, alpha=0.25)
        dec = df.groupby("latent_step_decile", dropna=True).agg(
            code_jaccard_distance=("code_jaccard_distance", "mean"),
            latent_step=("latent_step", "mean"),
        ).dropna()
        ax.plot(dec["code_jaccard_distance"], dec["latent_step"], "o-", linewidth=2, label="decile means")
        ax.set_xlabel("Code Jaccard distance between consecutive encounters")
        ax.set_ylabel("Latent transition size")
        ax.set_title("Do larger latent jumps reflect larger semantic/code changes?")
        ax.legend()
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.8))
        cdf = corr_df.dropna(subset=["spearman_r"]).copy()
        cdf = cdf.sort_values("spearman_r")
        y = np.arange(len(cdf))
        ax.barh(y, cdf["spearman_r"])
        ax.set_yticks(y)
        ax.set_yticklabels(cdf["metric"], fontsize=9)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Spearman r with latent transition size")
        ax.set_title("Code-change metrics associated with latent jumps")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        box_metrics = ["code_jaccard_distance", "n_new_codes", "n_new_icd", "n_new_ops"]
        for metric in box_metrics:
            if metric not in df:
                continue
            fig, ax = plt.subplots(figsize=(6, 4.5))
            data = [
                pd.to_numeric(nonlarge[metric], errors="coerce").dropna().to_numpy(),
                pd.to_numeric(large[metric], errors="coerce").dropna().to_numpy(),
            ]
            ax.boxplot(data, labels=["non-large", "large"], showfliers=False)
            ax.set_ylabel(metric)
            ax.set_title(f"{metric}: large latent jumps vs. other transitions")
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        dec_metrics = ["code_jaccard_distance", "n_new_codes", "n_new_icd", "n_new_ops"]
        decile_df = df.groupby("latent_step_decile")[dec_metrics + ["latent_step"]].mean(numeric_only=True).reset_index()
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for metric in dec_metrics:
            if metric in decile_df:
                vals = decile_df[metric].to_numpy(dtype=float)
                if np.nanmax(vals) > 0:
                    vals = vals / np.nanmax(vals)
                ax.plot(decile_df["latent_step_decile"], vals, "o-", label=metric)
        ax.set_xlabel("Latent transition-size decile")
        ax.set_ylabel("Metric normalized by its decile max")
        ax.set_title("Semantic/code change increases across latent-step deciles")
        ax.legend(fontsize=8)
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    print(f"  saved: {pdf_path}")
    summary = {
        "n_transitions": int(len(df)),
        "large_jump_threshold": float(df["large_jump_threshold"].iloc[0]),
        "small_jump_threshold": float(df["small_jump_threshold"].iloc[0]),
        "correlations": corr_df.to_dict(orient="records"),
        "large_vs_nonlarge": group_df.to_dict(orient="records"),
        "csv_files": [transition_csv, corr_csv, group_csv],
        "pdf": pdf_path,
    }
    write_json(os.path.join(output_dir, "B_transition_validation_summary.json"), summary)
    return summary, df, corr_df



def split_code_string(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return []
    return [c for c in str(s).split("|") if is_real_code(c)]


def analysis_large_jump_semantics(transition_df, output_dir, cfg):
    banner("ANALYSIS C · LARGE-JUMP SEMANTIC ENRICHMENT")
    if transition_df is None or transition_df.empty:
        print("  no transition dataframe; skipping.")
        return {"skipped": True}

    large = transition_df[transition_df["is_large_jump"]]
    nonlarge = transition_df[~transition_df["is_large_jump"]]
    print(f"  large jumps:       {len(large)}")
    print(f"  non-large jumps:   {len(nonlarge)}")

    target_sets_all = [set(split_code_string(x)) for x in transition_df["target_codes"]]
    target_sets_large = [set(split_code_string(x)) for x in large["target_codes"]]
    added_sets_all = [set(split_code_string(x)) for x in transition_df["added_codes"]]
    added_sets_large = [set(split_code_string(x)) for x in large["added_codes"]]

    target_enrich = log_odds_enrichment(
        target_sets_large, target_sets_all, min_count=cfg.get("min_token_count", 20), alpha=0.5)
    added_enrich = log_odds_enrichment(
        added_sets_large, added_sets_all, min_count=cfg.get("min_token_count", 20), alpha=0.5)

    target_csv = os.path.join(output_dir, "C_large_jump_target_code_enrichment.csv")
    added_csv = os.path.join(output_dir, "C_large_jump_added_code_enrichment.csv")
    target_enrich.to_csv(target_csv, index=False)
    added_enrich.to_csv(added_csv, index=False)

    examples = transition_df.sort_values("latent_step", ascending=False).head(
        cfg.get("transition_examples_top_n", 80)).copy()
    keep_cols = [
        "patient_hash", "t", "source_time", "target_time", "latent_step",
        "code_jaccard_distance", "n_new_codes", "n_new_icd", "n_new_ops",
        "source_encounter_type", "target_encounter_type",
        "added_codes", "dropped_codes", "source_codes", "target_codes",
    ]
    examples = examples[[c for c in keep_cols if c in examples.columns]]
    examples_csv = os.path.join(output_dir, "C_top_large_jump_examples_anonymized.csv")
    examples.to_csv(examples_csv, index=False)

    print("  top target-code enrichments after large jumps:")
    for _, r in target_enrich.head(12).iterrows():
        print(f"    {r['code']:<12} log_odds={r['log_odds']:.3f}  "
              f"P_large={r['p_group']:.3f}  P_rest={r['p_rest']:.3f}")
    print("  top added-code enrichments in large jumps:")
    for _, r in added_enrich.head(12).iterrows():
        print(f"    {r['code']:<12} log_odds={r['log_odds']:.3f}  "
              f"P_large={r['p_group']:.3f}  P_rest={r['p_rest']:.3f}")
    print(f"  saved: {target_csv}")
    print(f"  saved: {added_csv}")
    print(f"  saved: {examples_csv}")

    pdf_path = os.path.join(output_dir, "C_large_jump_semantics.pdf")
    with PdfPages(pdf_path) as pdf:
        for title, edf in [
            ("Target codes enriched after large latent jumps", target_enrich),
            ("Newly added codes enriched in large latent jumps", added_enrich),
        ]:
            fig, ax = plt.subplots(figsize=(8, 7))
            top = edf.head(25).iloc[::-1]
            if len(top) == 0:
                ax.text(0.5, 0.5, "No enriched codes above threshold", ha="center", va="center")
                ax.axis("off")
            else:
                ax.barh(np.arange(len(top)), top["log_odds"])
                ax.set_yticks(np.arange(len(top)))
                ax.set_yticklabels(top["code"], fontsize=9)
                ax.axvline(0, color="black", linewidth=0.8)
                ax.set_xlabel("Log-odds enrichment vs. all transitions")
                ax.set_title(title)
                for y, (_, r) in enumerate(top.iterrows()):
                    ax.text(r["log_odds"], y, f" {r['p_group']:.2f}", va="center", fontsize=8)
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4.8))
        ax.scatter(transition_df["n_new_codes"], transition_df["latent_step"], s=8, alpha=0.25)
        ax.set_xlabel("Number of newly appearing codes")
        ax.set_ylabel("Latent transition size")
        ax.set_title("Large latent jumps and semantic novelty")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    print(f"  saved: {pdf_path}")
    summary = {
        "n_large_jumps": int(len(large)),
        "n_nonlarge_jumps": int(len(nonlarge)),
        "target_enrichment_top20": target_enrich.head(20).to_dict(orient="records"),
        "added_enrichment_top20": added_enrich.head(20).to_dict(orient="records"),
        "csv_files": [target_csv, added_csv, examples_csv],
        "pdf": pdf_path,
    }
    write_json(os.path.join(output_dir, "C_large_jump_semantics_summary.json"), summary)
    return summary



def compute_step_metric_arrays(trajectories, encounter_records, metric="code_jaccard_distance"):
    steps = []
    vals = []
    for Z, recs in zip(trajectories, encounter_records):
        T = min(Z.shape[0], len(recs))
        for t in range(T - 1):
            c0 = set(recs[t].get("unique_codes", recs[t].get("codes", [])))
            c1 = set(recs[t + 1].get("unique_codes", recs[t + 1].get("codes", [])))
            steps.append(float(np.linalg.norm(Z[t + 1] - Z[t])))
            if metric == "code_jaccard_distance":
                vals.append(jaccard_distance(c0, c1))
            elif metric == "n_new_codes":
                vals.append(len(c1 - c0))
            elif metric == "n_new_ops":
                vals.append(sum(1 for c in (c1 - c0) if infer_code_family(c, CONFIG.get("setting_tokens")) == "OPS"))
            elif metric == "n_new_icd":
                vals.append(sum(1 for c in (c1 - c0) if infer_code_family(c, CONFIG.get("setting_tokens")) == "ICD"))
            else:
                raise ValueError(metric)
    return np.asarray(steps, dtype=float), np.asarray(vals, dtype=float)


def shuffled_code_records_within_patient(encounter_records, rng):
    out = []
    for recs in encounter_records:
        recs_new = [dict(r) for r in recs]
        code_sets = [list(r.get("unique_codes", r.get("codes", []))) for r in recs]
        perm = rng.permutation(len(code_sets))
        for i, p in enumerate(perm):
            recs_new[i]["codes"] = list(code_sets[p])
            recs_new[i]["unique_codes"] = sorted(set(code_sets[p]))
        out.append(recs_new)
    return out


def temporal_shuffle_trajectories(trajectories, rng):
    shuffled = []
    for Z in trajectories:
        if Z.shape[0] <= 1:
            shuffled.append(Z.copy())
        else:
            shuffled.append(Z[rng.permutation(Z.shape[0])].copy())
    return shuffled


def compute_jump_persistence_curves(trajectories, max_lag=8, large_q=0.90, small_q=0.50):
    all_steps = []
    records = []
    for pi, Z in enumerate(trajectories):
        if Z.shape[0] < max_lag + 2:
            continue
        step_norms = np.linalg.norm(np.diff(Z, axis=0), axis=1)
        for t, step in enumerate(step_norms):
            if t + max_lag < Z.shape[0]:
                all_steps.append(float(step))
                records.append((pi, t, float(step)))
    if not all_steps:
        return None
    all_steps = np.asarray(all_steps, dtype=float)
    q_large = np.quantile(all_steps, large_q)
    q_small = np.quantile(all_steps, small_q)
    big = []
    small = []
    for pi, t, step in records:
        Z = trajectories[pi]
        z0 = Z[t]
        fut = [float(np.linalg.norm(Z[t + lag] - z0)) for lag in range(1, max_lag + 1)]
        if step >= q_large:
            big.append(fut)
        elif step <= q_small:
            small.append(fut)
    big = np.asarray(big, dtype=float)
    small = np.asarray(small, dtype=float)
    if big.size == 0 or small.size == 0:
        return None
    return {
        "all_steps": all_steps,
        "q_large": float(q_large),
        "q_small": float(q_small),
        "large_curve": big.mean(axis=0),
        "small_curve": small.mean(axis=0),
        "gap_curve": big.mean(axis=0) - small.mean(axis=0),
        "n_large": int(big.shape[0]),
        "n_small": int(small.shape[0]),
    }


def cluster_trajectory_labels(trajectories, cfg):
    Z_all = np.vstack(trajectories)
    lengths = [Z.shape[0] for Z in trajectories]
    n_comp = min(cfg.get("n_pca_components", 10), Z_all.shape[1], Z_all.shape[0])
    pca = PCA(n_components=n_comp, random_state=cfg.get("seed", 42))
    Zp = pca.fit_transform(Z_all)
    K = min(cfg.get("n_attractors", 5), len(Z_all))
    km = KMeans(n_clusters=K, random_state=cfg.get("seed", 42), n_init=20)
    labels_flat = km.fit_predict(Zp)
    labels_by_traj = []
    start = 0
    for L in lengths:
        labels_by_traj.append(labels_flat[start:start + L])
        start += L
    return labels_flat, labels_by_traj, pca, km


def dwell_statistics(labels_by_traj):
    dwell_lengths = []
    self_transitions = 0
    total_transitions = 0
    trans_counter = Counter()
    for seq in labels_by_traj:
        seq = list(map(int, seq))
        if not seq:
            continue
        run_label = seq[0]
        run_len = 1
        for a, b in zip(seq[:-1], seq[1:]):
            total_transitions += 1
            trans_counter[(int(a), int(b))] += 1
            if int(a) == int(b):
                self_transitions += 1
            if int(b) == int(run_label):
                run_len += 1
            else:
                dwell_lengths.append(run_len)
                run_label = int(b)
                run_len = 1
        dwell_lengths.append(run_len)
    dwell_lengths = np.asarray(dwell_lengths, dtype=float)
    probs = np.array(list(trans_counter.values()), dtype=float)
    probs = probs / probs.sum() if probs.sum() else probs
    return {
        "mean_dwell": float(np.mean(dwell_lengths)) if len(dwell_lengths) else np.nan,
        "median_dwell": float(np.median(dwell_lengths)) if len(dwell_lengths) else np.nan,
        "max_dwell": float(np.max(dwell_lengths)) if len(dwell_lengths) else np.nan,
        "self_transition_rate": safe_div(self_transitions, total_transitions, np.nan),
        "transition_entropy": float(-(probs * np.log2(probs)).sum()) if len(probs) else np.nan,
        "n_runs": int(len(dwell_lengths)),
        "n_transitions": int(total_transitions),
    }


def shuffle_labels_within_patient(labels_by_traj, rng):
    out = []
    for seq in labels_by_traj:
        seq = np.asarray(seq, dtype=int)
        if len(seq) <= 1:
            out.append(seq.copy())
        else:
            out.append(seq[rng.permutation(len(seq))].copy())
    return out


def analysis_null_models(trajectories, encounter_records, output_dir, cfg):
    banner("ANALYSIS D · NULL MODELS FOR TRANSITION INTERPRETATION")
    rng = np.random.default_rng(cfg.get("seed", 42))
    n_perm = int(cfg.get("n_permutations", 100))

    null_rows = []
    for metric in ["code_jaccard_distance", "n_new_codes", "n_new_icd", "n_new_ops"]:
        steps, vals = compute_step_metric_arrays(trajectories, encounter_records, metric=metric)
        r, p, n = corr_pair(steps, vals, method="spearman")
        null_rows.append({"null_type": "observed", "metric": metric, "spearman_r": r, "p": p, "n": n})

    code_null = defaultdict(list)
    print(f"  running code-shuffle nulls: n={n_perm}")
    for i in range(n_perm):
        shuffled_records = shuffled_code_records_within_patient(encounter_records, rng)
        for metric in ["code_jaccard_distance", "n_new_codes", "n_new_icd", "n_new_ops"]:
            steps, vals = compute_step_metric_arrays(trajectories, shuffled_records, metric=metric)
            r, _, _ = corr_pair(steps, vals, method="spearman")
            if np.isfinite(r):
                code_null[metric].append(r)
    for metric, vals in code_null.items():
        vals = np.asarray(vals, dtype=float)
        obs = [r for r in null_rows if r["null_type"] == "observed" and r["metric"] == metric][0]["spearman_r"]
        p_emp = float((np.sum(np.abs(vals) >= abs(obs)) + 1) / (len(vals) + 1)) if len(vals) else np.nan
        null_rows.append({
            "null_type": "code_shuffle_within_patient",
            "metric": metric,
            "spearman_r_mean": float(np.mean(vals)) if len(vals) else np.nan,
            "spearman_r_std": float(np.std(vals)) if len(vals) else np.nan,
            "spearman_r_ci95_lo": float(np.percentile(vals, 2.5)) if len(vals) else np.nan,
            "spearman_r_ci95_hi": float(np.percentile(vals, 97.5)) if len(vals) else np.nan,
            "empirical_p_abs_ge_observed": p_emp,
            "n_permutations": int(len(vals)),
        })

    real_jp = compute_jump_persistence_curves(
        trajectories, max_lag=cfg.get("jump_persistence_max_lag", 8),
        large_q=cfg.get("large_jump_quantile", 0.90), small_q=cfg.get("small_jump_quantile", 0.50))
    jp_null_gaps = []
    print(f"  running temporal-shuffle jump-persistence nulls: n={n_perm}")
    for i in range(n_perm):
        shuffled_traj = temporal_shuffle_trajectories(trajectories, rng)
        s_jp = compute_jump_persistence_curves(
            shuffled_traj, max_lag=cfg.get("jump_persistence_max_lag", 8),
            large_q=cfg.get("large_jump_quantile", 0.90), small_q=cfg.get("small_jump_quantile", 0.50))
        if s_jp is not None:
            jp_null_gaps.append(s_jp["gap_curve"])
    jp_null_gaps = np.asarray(jp_null_gaps, dtype=float)

    labels_flat, labels_by_traj, pca, km = cluster_trajectory_labels(trajectories, cfg)
    real_dwell = dwell_statistics(labels_by_traj)
    dwell_null_rows = []
    for i in range(n_perm):
        shuf_labels = shuffle_labels_within_patient(labels_by_traj, rng)
        st = dwell_statistics(shuf_labels)
        st["perm"] = i
        dwell_null_rows.append(st)
    dwell_null_df = pd.DataFrame(dwell_null_rows)

    dwell_summary = {"observed": real_dwell}
    for key in ["mean_dwell", "median_dwell", "max_dwell", "self_transition_rate", "transition_entropy"]:
        vals = pd.to_numeric(dwell_null_df[key], errors="coerce").dropna().to_numpy()
        obs = real_dwell.get(key, np.nan)
        dwell_summary[f"{key}_null_mean"] = float(np.mean(vals)) if len(vals) else np.nan
        dwell_summary[f"{key}_null_ci95_lo"] = float(np.percentile(vals, 2.5)) if len(vals) else np.nan
        dwell_summary[f"{key}_null_ci95_hi"] = float(np.percentile(vals, 97.5)) if len(vals) else np.nan
        if len(vals) and np.isfinite(obs):
            dwell_summary[f"{key}_empirical_p_ge_observed"] = float((np.sum(vals >= obs) + 1) / (len(vals) + 1))
        else:
            dwell_summary[f"{key}_empirical_p_ge_observed"] = np.nan

    null_df = pd.DataFrame(null_rows)
    null_csv = os.path.join(output_dir, "D_null_model_code_correlations.csv")
    null_df.to_csv(null_csv, index=False)
    dwell_csv = os.path.join(output_dir, "D_null_model_dwell_statistics.csv")
    dwell_null_df.to_csv(dwell_csv, index=False)

    labels_csv = os.path.join(output_dir, "D_kmeans_regime_labels_per_encounter.csv")
    label_rows = []
    for pi, seq in enumerate(labels_by_traj):
        for t, lab in enumerate(seq):
            label_rows.append({"patient_index": pi, "t": t, "cluster": int(lab)})
    pd.DataFrame(label_rows).to_csv(labels_csv, index=False)

    print("  observed code-correlation metrics:")
    for row in null_rows:
        if row.get("null_type") == "observed":
            print(f"    {row['metric']:<24} r={row['spearman_r']:.4f}  n={row['n']}")
    print("  observed dwell stats:")
    for k, v in real_dwell.items():
        if isinstance(v, float):
            print(f"    {k:<24} {v:.4f}")
        else:
            print(f"    {k:<24} {v}")
    print(f"  saved: {null_csv}")
    print(f"  saved: {dwell_csv}")
    print(f"  saved: {labels_csv}")

    pdf_path = os.path.join(output_dir, "D_null_models.pdf")
    with PdfPages(pdf_path) as pdf:
        for metric, vals in code_null.items():
            vals = np.asarray(vals, dtype=float)
            obs = [r for r in null_rows if r.get("null_type") == "observed" and r.get("metric") == metric][0]["spearman_r"]
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.hist(vals, bins=35, alpha=0.85, label="code-shuffle null")
            ax.axvline(obs, linestyle="--", label=f"observed r={obs:.3f}")
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Spearman r")
            ax.set_ylabel("Permutations")
            ax.set_title(f"Null test: latent_step vs {metric}")
            ax.legend()
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        if real_jp is not None:
            xs = np.arange(1, cfg.get("jump_persistence_max_lag", 8) + 1)
            fig, ax = plt.subplots(figsize=(7, 4.8))
            ax.plot(xs, real_jp["gap_curve"], "o-", label="observed large-small gap")
            if len(jp_null_gaps):
                lo = np.percentile(jp_null_gaps, 2.5, axis=0)
                hi = np.percentile(jp_null_gaps, 97.5, axis=0)
                mean = jp_null_gaps.mean(axis=0)
                ax.plot(xs, mean, "--", label="temporal-shuffle null mean")
                ax.fill_between(xs, lo, hi, alpha=0.25, label="null 95% interval")
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Lag after transition")
            ax.set_ylabel("Future-distance gap: large - small jumps")
            ax.set_title("Jump persistence under temporal-shuffle null")
            ax.legend(fontsize=8)
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        for key in ["mean_dwell", "self_transition_rate", "transition_entropy"]:
            vals = pd.to_numeric(dwell_null_df[key], errors="coerce").dropna().to_numpy()
            obs = real_dwell.get(key, np.nan)
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.hist(vals, bins=35, alpha=0.85, label="within-patient label-shuffle null")
            if np.isfinite(obs):
                ax.axvline(obs, linestyle="--", label=f"observed={obs:.3f}")
            ax.set_xlabel(key)
            ax.set_ylabel("Permutations")
            ax.set_title(f"Regime stability null: {key}")
            ax.legend(fontsize=8)
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    print(f"  saved: {pdf_path}")

    summary = {
        "code_correlation_nulls": null_df.to_dict(orient="records"),
        "jump_persistence_observed": real_jp,
        "jump_persistence_null_gap_mean": jp_null_gaps.mean(axis=0).tolist() if len(jp_null_gaps) else None,
        "jump_persistence_null_gap_ci95_lo": np.percentile(jp_null_gaps, 2.5, axis=0).tolist() if len(jp_null_gaps) else None,
        "jump_persistence_null_gap_ci95_hi": np.percentile(jp_null_gaps, 97.5, axis=0).tolist() if len(jp_null_gaps) else None,
        "dwell_summary": dwell_summary,
        "cluster_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "csv_files": [null_csv, dwell_csv, labels_csv],
        "pdf": pdf_path,
    }
    write_json(os.path.join(output_dir, "D_null_models_summary.json"), summary)
    return summary, labels_flat, labels_by_traj



def flatten_encounter_records(encounter_records, labels_by_traj=None):
    rows = []
    for pi, recs in enumerate(encounter_records):
        for t, r in enumerate(recs):
            codes = sorted(set([c for c in r.get("unique_codes", r.get("codes", [])) if is_real_code(c)]))
            row = {
                "patient_index": pi,
                "patient_hash": r.get("patient_hash"),
                "t": t,
                "encounter_name": r.get("encounter_name"),
                "encounter_time": r.get("encounter_time"),
                "encounter_type": r.get("encounter_type"),
                "n_codes": len(codes),
                "codes": "|".join(codes),
            }
            if labels_by_traj is not None and pi < len(labels_by_traj) and t < len(labels_by_traj[pi]):
                row["cluster"] = int(labels_by_traj[pi][t])
            rows.append(row)
    return pd.DataFrame(rows)


def token_context_stability(token_data, cfg):
    if token_data is None or len(token_data.get("codes", [])) == 0:
        return pd.DataFrame(), pd.DataFrame()
    X = np.asarray(token_data["embeddings"], dtype=float)
    codes = np.asarray(token_data["codes"], dtype=object)
    counts = Counter(codes.tolist())
    vocab = [c for c, n in counts.items() if n >= cfg.get("min_context_count", 20)]
    rows = []
    centroids = []
    centroid_codes = []
    for code in sorted(vocab):
        idx = np.where(codes == code)[0]
        Xi = X[idx]
        centroid = Xi.mean(axis=0)
        d = np.linalg.norm(Xi - centroid, axis=1)
        rows.append({
            "code": code,
            "family": infer_code_family(code, cfg.get("setting_tokens", [])),
            "count": int(len(idx)),
            "context_dispersion_mean": float(d.mean()),
            "context_dispersion_median": float(np.median(d)),
            "context_dispersion_std": float(d.std()),
            "centroid_norm": float(np.linalg.norm(centroid)),
        })
        centroids.append(centroid)
        centroid_codes.append(code)
    stability_df = pd.DataFrame(rows)

    nn_rows = []
    if len(centroids) >= 2:
        C = np.asarray(centroids, dtype=float)
        Cn = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        sim = Cn @ Cn.T
        np.fill_diagonal(sim, -np.inf)
        for i, code in enumerate(centroid_codes):
            j = int(np.argmax(sim[i]))
            nn_rows.append({
                "code": code,
                "nearest_code": centroid_codes[j],
                "cosine_similarity": float(sim[i, j]),
                "code_count": int(counts[code]),
                "nearest_count": int(counts[centroid_codes[j]]),
                "family": infer_code_family(code, cfg.get("setting_tokens", [])),
                "nearest_family": infer_code_family(centroid_codes[j], cfg.get("setting_tokens", [])),
            })
    nn_df = pd.DataFrame(nn_rows).sort_values("cosine_similarity", ascending=False) if nn_rows else pd.DataFrame()
    return stability_df, nn_df


def token_cooccurrence(encounter_records, cfg):
    encounter_sets = []
    freq = Counter()
    for recs in encounter_records:
        for r in recs:
            s = set([c for c in r.get("unique_codes", r.get("codes", [])) if is_real_code(c)])
            if s:
                encounter_sets.append(s)
                freq.update(s)
    n_enc = len(encounter_sets)
    vocab = [c for c, _ in freq.most_common(cfg.get("cooc_top_vocab", 350))]
    vocab = set(vocab)
    pair_counts = Counter()
    for s in encounter_sets:
        ss = sorted(s & vocab)
        for a, b in combinations(ss, 2):
            pair_counts[(a, b)] += 1
    rows = []
    for (a, b), n_ab in pair_counts.items():
        p_ab = n_ab / max(n_enc, 1)
        p_a = freq[a] / max(n_enc, 1)
        p_b = freq[b] / max(n_enc, 1)
        pmi = math.log2(p_ab / max(p_a * p_b, 1e-12)) if p_ab > 0 else np.nan
        rows.append({
            "code_a": a,
            "code_b": b,
            "family_a": infer_code_family(a, cfg.get("setting_tokens", [])),
            "family_b": infer_code_family(b, cfg.get("setting_tokens", [])),
            "count_pair": int(n_ab),
            "count_a": int(freq[a]),
            "count_b": int(freq[b]),
            "pmi": float(pmi),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["pmi", "count_pair"], ascending=[False, False]).head(cfg.get("cooc_top_pairs", 500))
    return df


def analysis_nlp_token_outputs(encounter_records, token_data, labels_by_traj, output_dir, cfg):
    banner("ANALYSIS E · NLP/TOKEN GEOMETRY AND SYMBOLIC CONTEXT")
    flat = flatten_encounter_records(encounter_records, labels_by_traj=labels_by_traj)
    flat_csv = os.path.join(output_dir, "E_flat_encounter_token_records.csv")
    flat.to_csv(flat_csv, index=False)

    token_counter = Counter()
    encounter_entropy = []
    for recs in encounter_records:
        for r in recs:
            codes = [c for c in r.get("unique_codes", r.get("codes", [])) if is_real_code(c)]
            token_counter.update(codes)
            encounter_entropy.append(shannon_entropy(Counter(codes)))

    freq_rows = []
    total_occ = sum(token_counter.values())
    for rank, (code, count) in enumerate(token_counter.most_common(), start=1):
        freq_rows.append({
            "rank": rank,
            "code": code,
            "family": infer_code_family(code, cfg.get("setting_tokens", [])),
            "count": int(count),
            "frequency": float(count / max(total_occ, 1)),
        })
    freq_df = pd.DataFrame(freq_rows)
    freq_csv = os.path.join(output_dir, "E_token_frequency.csv")
    freq_df.to_csv(freq_csv, index=False)

    stability_df, nn_df = token_context_stability(token_data, cfg)
    stability_csv = os.path.join(output_dir, "E_token_context_stability.csv")
    nn_csv = os.path.join(output_dir, "E_token_nearest_neighbors.csv")
    stability_df.to_csv(stability_csv, index=False)
    nn_df.to_csv(nn_csv, index=False)

    cooc_df = token_cooccurrence(encounter_records, cfg)
    cooc_csv = os.path.join(output_dir, "E_token_cooccurrence_pmi.csv")
    cooc_df.to_csv(cooc_csv, index=False)

    regime_csvs = []
    regime_top = []
    if labels_by_traj is not None and "cluster" in flat.columns:
        all_sets = [set(split_code_string(x)) for x in flat["codes"]]
        K = int(flat["cluster"].max()) + 1 if len(flat) else 0
        for k in range(K):
            group_sets = [set(split_code_string(x)) for x in flat.loc[flat["cluster"] == k, "codes"]]
            edf = log_odds_enrichment(group_sets, all_sets, min_count=cfg.get("min_token_count", 20), alpha=0.5)
            path = os.path.join(output_dir, f"E_regime_{k}_token_enrichment.csv")
            edf.to_csv(path, index=False)
            regime_csvs.append(path)
            regime_top.extend([{**r, "cluster": k} for r in edf.head(10).to_dict(orient="records")])

    print(f"  encounters/token records:  {len(flat)}")
    print(f"  unique tokens:             {len(freq_df)}")
    print(f"  mean encounter entropy:    {np.mean(encounter_entropy) if encounter_entropy else np.nan:.3f}")
    print(f"  context-stability codes:   {len(stability_df)}")
    print(f"  co-occurrence pairs:       {len(cooc_df)}")
    print("  top tokens:")
    for _, r in freq_df.head(12).iterrows():
        print(f"    {r['rank']:>3d}. {r['code']:<12} count={int(r['count'])} family={r['family']}")

    pdf_path = os.path.join(output_dir, "E_nlp_token_analysis.pdf")
    with PdfPages(pdf_path) as pdf:
        if len(freq_df):
            fig, ax = plt.subplots(figsize=(7, 4.8))
            ax.plot(freq_df["rank"], freq_df["count"], ".", alpha=0.7)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Token rank")
            ax.set_ylabel("Count")
            ax.set_title("Token frequency distribution in structured clinical language")
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

            top = freq_df.head(cfg.get("top_n_tokens", 40)).iloc[::-1]
            fig, ax = plt.subplots(figsize=(8, 9))
            ax.barh(np.arange(len(top)), top["count"])
            ax.set_yticks(np.arange(len(top)))
            ax.set_yticklabels(top["code"], fontsize=8)
            ax.set_xlabel("Encounter-level occurrences")
            ax.set_title(f"Top {len(top)} clinical tokens")
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        if encounter_entropy:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.hist(encounter_entropy, bins=50, alpha=0.85)
            ax.set_xlabel("Shannon entropy of unique codes per encounter")
            ax.set_ylabel("Encounters")
            ax.set_title("Within-encounter symbolic diversity")
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        if len(stability_df):
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.scatter(stability_df["count"], stability_df["context_dispersion_mean"], s=18, alpha=0.5)
            ax.set_xscale("log")
            ax.set_xlabel("Token count")
            ax.set_ylabel("Mean distance to token centroid")
            ax.set_title("Context stability of repeated clinical tokens")
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

            top_stable = stability_df.sort_values("context_dispersion_mean").head(25).iloc[::-1]
            fig, ax = plt.subplots(figsize=(8, 7))
            ax.barh(np.arange(len(top_stable)), top_stable["context_dispersion_mean"])
            ax.set_yticks(np.arange(len(top_stable)))
            ax.set_yticklabels(top_stable["code"], fontsize=9)
            ax.set_xlabel("Mean distance to centroid")
            ax.set_title("Most context-stable repeated tokens")
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        if len(cooc_df):
            top_pairs = cooc_df.head(25).iloc[::-1].copy()
            labels = [f"{a} + {b}" for a, b in zip(top_pairs["code_a"], top_pairs["code_b"])]
            fig, ax = plt.subplots(figsize=(9, 8))
            ax.barh(np.arange(len(top_pairs)), top_pairs["pmi"])
            ax.set_yticks(np.arange(len(top_pairs)))
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel("PMI")
            ax.set_title("Top token co-occurrences by PMI")
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    print(f"  saved: {flat_csv}")
    print(f"  saved: {freq_csv}")
    print(f"  saved: {stability_csv}")
    print(f"  saved: {nn_csv}")
    print(f"  saved: {cooc_csv}")
    print(f"  saved: {pdf_path}")

    summary = {
        "n_encounter_records": int(len(flat)),
        "n_unique_tokens": int(len(freq_df)),
        "mean_encounter_entropy": float(np.mean(encounter_entropy)) if encounter_entropy else None,
        "median_encounter_entropy": float(np.median(encounter_entropy)) if encounter_entropy else None,
        "top_tokens": freq_df.head(30).to_dict(orient="records"),
        "context_stability_top_stable": stability_df.sort_values("context_dispersion_mean").head(20).to_dict(orient="records") if len(stability_df) else [],
        "nearest_neighbors_top": nn_df.head(30).to_dict(orient="records") if len(nn_df) else [],
        "cooccurrence_top": cooc_df.head(30).to_dict(orient="records") if len(cooc_df) else [],
        "regime_top_tokens": regime_top[:100],
        "csv_files": [flat_csv, freq_csv, stability_csv, nn_csv, cooc_csv] + regime_csvs,
        "pdf": pdf_path,
    }
    write_json(os.path.join(output_dir, "E_nlp_token_analysis_summary.json"), summary)
    return summary



def run_model_variant_robustness_later(cfg):
    banner("OPTIONAL MODEL-VARIANT ROBUSTNESS — CURRENTLY DISABLED")
    print("  You asked to postpone point 4. This script therefore runs only active_model_key.")
    print("  Later: set CONFIG['run_model_variant_robustness'] = True and implement/enable")
    print("  a loop over CONFIG['model_variant_keys']. The registry is already prepared:")
    for key, val in MODEL_REGISTRY.items():
        print(f"    {key:<16} model_type={val['model_type']:<18} checkpoint={val['checkpoint_subdir']}")



def write_clinical_use_warning(output_dir):
    txt = (
        "Clinical-use and societal-impact warning\n"
        "=======================================\n\n"
        "These analyses test whether learned latent patient representations exhibit "
        "structured geometry and whether large latent transitions are associated with "
        "changes in documented ICD/OPS/encounter tokens. They do not validate causal "
        "clinical mechanisms, treatment effects, prognosis, or decision support. Any "
        "dynamical-system language such as attractor, transition, regime, or instability "
        "must be interpreted as representation-level terminology unless separately "
        "validated against clinical ground truth and prospective outcomes. The results "
        "should not be used to guide diagnosis, triage, treatment escalation, or patient "
        "management.\n"
    )
    path = os.path.join(output_dir, "clinical_use_warning.txt")
    write_text(path, txt)
    return path


def print_final_summary(results):
    banner("FINAL SUMMARY — COPY CONSOLE OUTPUT HERE FOR INTERPRETATION", char="#")
    print("\n[META]")
    meta = results.get("extraction", {})
    print(f"  active_model_key          : {results.get('active_model_key')}")
    print(f"  model_type                : {results.get('model_type')}")
    print(f"  checkpoint_subdir         : {results.get('checkpoint_subdir')}")
    print(f"  n_patients                : {meta.get('n_patients')}")
    print(f"  total_encounter_states    : {meta.get('total_encounter_states')}")
    print(f"  latent_dim                : {meta.get('latent_dim')}")

    print("\n[SCHEMA AUDIT]")
    schema = results.get("schema_audit", {})
    for key in ["n_files_loaded", "total_nodes", "total_edges", "total_encounter_nodes",
                "unique_codes_global", "missing_code_rate_weighted", "patients_with_schema_errors",
                "invalid_edges_total"]:
        print(f"  {key:<28}: {schema.get(key)}")

    print("\n[TRANSITION VALIDATION]")
    tv = results.get("transition_validation", {})
    print(f"  n_transitions             : {tv.get('n_transitions')}")
    print(f"  large_jump_threshold      : {tv.get('large_jump_threshold')}")
    for row in tv.get("correlations", [])[:6]:
        print(f"  {row.get('metric'):<28}: Spearman={row.get('spearman_r')} "
              f"CI=[{row.get('spearman_ci95_lo')}, {row.get('spearman_ci95_hi')}] n={row.get('n')}")

    print("\n[LARGE-JUMP SEMANTICS]")
    ljs = results.get("large_jump_semantics", {})
    print(f"  n_large_jumps             : {ljs.get('n_large_jumps')}")
    print("  top target-code enrichments:")
    for row in ljs.get("target_enrichment_top20", [])[:8]:
        print(f"    {row.get('code'):<14} log_odds={row.get('log_odds')} "
              f"P_large={row.get('p_group')} P_rest={row.get('p_rest')}")
    print("  top added-code enrichments:")
    for row in ljs.get("added_enrichment_top20", [])[:8]:
        print(f"    {row.get('code'):<14} log_odds={row.get('log_odds')} "
              f"P_large={row.get('p_group')} P_rest={row.get('p_rest')}")

    print("\n[NULL MODELS]")
    nm = results.get("null_models", {})
    dwell = nm.get("dwell_summary", {})
    obs_dwell = dwell.get("observed", {}) if isinstance(dwell, dict) else {}
    print(f"  observed mean_dwell       : {obs_dwell.get('mean_dwell')}")
    print(f"  null mean_dwell mean      : {dwell.get('mean_dwell_null_mean') if isinstance(dwell, dict) else None}")
    print(f"  observed self_trans_rate  : {obs_dwell.get('self_transition_rate')}")
    print(f"  null self_trans_rate mean : {dwell.get('self_transition_rate_null_mean') if isinstance(dwell, dict) else None}")
    if nm.get("jump_persistence_observed"):
        print(f"  jump gap observed         : {nm['jump_persistence_observed'].get('gap_curve')}")
        print(f"  jump gap null mean        : {nm.get('jump_persistence_null_gap_mean')}")

    print("\n[NLP/TOKEN ANALYSIS]")
    nlp = results.get("nlp_token_analysis", {})
    print(f"  n_unique_tokens           : {nlp.get('n_unique_tokens')}")
    print(f"  mean_encounter_entropy    : {nlp.get('mean_encounter_entropy')}")
    print("  top tokens:")
    for row in nlp.get("top_tokens", [])[:10]:
        print(f"    {row.get('rank'):>3}. {row.get('code'):<14} count={row.get('count')} family={row.get('family')}")

    print("\n[OUTPUT]")
    print(f"  output_dir                : {results.get('output_dir')}")
    print(f"  summary_json              : {os.path.join(results.get('output_dir'), 'all_results_summary.json')}")
    print(f"  clinical_warning          : {results.get('clinical_warning_path')}")
    print("\nInterpretation target:")
    print("  Paste this console block back into chat. I will turn it into reviewer-response text, ")
    print("  paper edits, and a compact result interpretation.")



def main():
    cfg = apply_active_model_to_config(CONFIG)
    random.seed(cfg.get("seed", 42))
    np.random.seed(cfg.get("seed", 42))
    torch.manual_seed(cfg.get("seed", 42))

    output_dir = ensure_dir(cfg["output_dir"])
    tee = Tee(os.path.join(output_dir, "results_summary.txt"))
    old_stdout = sys.stdout
    sys.stdout = tee

    results = {
        "output_dir": output_dir,
        "active_model_key": cfg["active_model_key"],
        "model_type": cfg["model_type"],
        "checkpoint_subdir": cfg["checkpoint_subdir"],
        "config": {k: v for k, v in cfg.items() if k not in {"model_registry"}},
    }

    try:
        banner("REVIEWER-RESPONSE VALIDATION ANALYSIS")
        print("This run computes schema audit, code-transition validation, null models, and NLP/token outputs.")
        print("Model-variant robustness is prepared but disabled by default, as requested.")

        model, dataset, device, model_config, data_path = load_model_and_data(cfg)
        results["data_path"] = data_path
        results["model_config"] = model_config

        results["schema_audit"] = analysis_schema_audit(data_path, output_dir, cfg)

        trajectories, patient_ids, token_data, encounter_records, extraction_info = extract_per_encounter_embeddings(
            model, dataset, device, cfg)
        results["extraction"] = extraction_info

        if cfg.get("save_latent_npz", True) and trajectories:
            npz_path = os.path.join(output_dir, "latent_trajectories_and_patient_hashes.npz")
            np.savez_compressed(
                npz_path,
                trajectories=np.array(trajectories, dtype=object),
                patient_hashes=np.array([stable_hash(x) for x in patient_ids], dtype=object),
            )
            print(f"  saved latent trajectories: {npz_path}")
            results["latent_npz"] = npz_path

        tv_summary, transition_df, corr_df = analysis_code_transition_validation(
            trajectories, encounter_records, output_dir, cfg)
        results["transition_validation"] = tv_summary

        results["large_jump_semantics"] = analysis_large_jump_semantics(
            transition_df, output_dir, cfg)

        null_summary, labels_flat, labels_by_traj = analysis_null_models(
            trajectories, encounter_records, output_dir, cfg)
        results["null_models"] = null_summary

        results["nlp_token_analysis"] = analysis_nlp_token_outputs(
            encounter_records, token_data, labels_by_traj, output_dir, cfg)

        if cfg.get("run_model_variant_robustness", False):
            run_model_variant_robustness_later(cfg)
        else:
            run_model_variant_robustness_later(cfg)

        warning_path = write_clinical_use_warning(output_dir)
        results["clinical_warning_path"] = warning_path

        write_json(os.path.join(output_dir, "all_results_summary.json"), results)
        print_final_summary(results)

    except Exception as e:
        print("\nFATAL ERROR")
        print(type(e).__name__, str(e))
        traceback.print_exc()
        results["fatal_error"] = {"type": type(e).__name__, "message": str(e), "traceback": traceback.format_exc()}
        write_json(os.path.join(output_dir, "all_results_summary.ERROR.json"), results)
        raise
    finally:
        sys.stdout = old_stdout
        tee.close()


if __name__ == "__main__":
    main()
