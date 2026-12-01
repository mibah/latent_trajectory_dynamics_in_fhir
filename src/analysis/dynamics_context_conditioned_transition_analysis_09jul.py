import os
import sys
import json
import glob
import hashlib
import importlib.util
import warnings
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(13)


CONFIG = {
    "pipeline_file": "dynamics_of_semantic_patient_networks_extended_ci.py",

    "raw_json_dir": None,

    "output_subdir": os.path.join("reviewer_response", "context_conditioned"),

    "large_jump_pctile": 90,
    "small_jump_pctile": 50,
    "max_lag": 8,

    "n_boot": 1000,
    "n_perm": 1000,
    "min_transition_count": 50,
    "min_context_class_count": 20,

    "match_with_replacement": True,
    "max_matching_controls": None,

    "run_w5_attribution": True,
    "run_w6_transition_vectors": True,
    "run_w7_matching": True,
    "run_w8_density_confounder": True,
    "run_w9_claim_decomposition": True,

    "override_max_patients": None,
}


def banner(title, char="="):
    print("\n" + char * 82)
    print(f"  {title}")
    print(char * 82)


def stable_hash(x, n=12):
    return hashlib.sha256(str(x).encode("utf-8")).hexdigest()[:n]


def _resolve_local_file(fname):
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        fname,
        os.path.join(here, fname),
        os.path.join(os.getcwd(), fname),
        os.path.join("/mnt/data", fname),
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    raise FileNotFoundError(f"Could not find {fname}. Set CONFIG['pipeline_file'] to an absolute path.")


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_date_days(s):
    if s is None or s == "":
        return np.nan
    try:
        return datetime.fromisoformat(str(s)[:10]).toordinal()
    except Exception:
        return np.nan


def safe_log1p(x):
    try:
        if x is None or np.isnan(x):
            return np.nan
    except TypeError:
        pass
    return np.log1p(max(float(x), 0.0))


def code_family(code):
    if code is None:
        return "Missing"
    c = str(code)
    if c.startswith("OPS"):
        return "OPS"
    if c in {"AMB", "IMP", "EMER", "OBS", "OTH", "UNK", "NA"}:
        return "Encounter"
    if len(c) >= 2 and c[0].isalpha() and any(ch.isdigit() for ch in c[1:3]):
        return "ICD"
    return "Other"


def codes_to_str(codes):
    if not codes:
        return ""
    return ";".join(sorted(map(str, codes)))


def jaccard_distance(a, b):
    a = set(a); b = set(b)
    u = len(a | b)
    if u == 0:
        return 0.0
    return 1.0 - len(a & b) / u


def zscore_matrix(X):
    X = np.asarray(X, dtype=float)
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd < 1e-12] = 1.0
    return (X - mu) / sd, mu, sd


def bootstrap_ci(values, n_boot=None, alpha=0.05):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    n_boot = n_boot or CONFIG["n_boot"]
    idx = RNG.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def patient_block_bootstrap_coefficients(df, predictors, y_col, model_kind="linear", n_boot=None):
    """Bootstrap standardized linear/logistic coefficients by resampling patients."""
    n_boot = n_boot or CONFIG["n_boot"]
    import pandas as pd
    try:
        from sklearn.linear_model import LinearRegression, LogisticRegression
    except Exception as e:
        raise RuntimeError("scikit-learn is required for W5. Install scikit-learn or skip W5.") from e

    work = df[["patient_hash", y_col] + predictors].copy()
    for c in predictors + [y_col]:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan).dropna()
    if len(work) < 100:
        raise ValueError("Too few rows for model after dropping missing values.")

    def fit_one(d):
        X = d[predictors].to_numpy(dtype=float)
        X, _, _ = zscore_matrix(X)
        if model_kind == "linear":
            y = d[y_col].to_numpy(dtype=float)
            y = (y - y.mean()) / (y.std() + 1e-12)
            m = LinearRegression().fit(X, y)
            return np.asarray(m.coef_, dtype=float)
        elif model_kind == "logistic":
            y = d[y_col].to_numpy(dtype=int)
            if len(np.unique(y)) < 2:
                return np.full(len(predictors), np.nan)
            m = LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs")
            m.fit(X, y)
            return np.asarray(m.coef_[0], dtype=float)
        else:
            raise ValueError(model_kind)

    coef_obs = fit_one(work)
    patients = work["patient_hash"].unique()
    by_patient = {p: work[work["patient_hash"] == p] for p in patients}
    boot = []
    for _ in range(n_boot):
        sampled = RNG.choice(patients, size=len(patients), replace=True)
        d = pd.concat([by_patient[p] for p in sampled], ignore_index=True)
        boot.append(fit_one(d))
    boot = np.vstack(boot)
    rows = []
    for j, pred in enumerate(predictors):
        vals = boot[:, j]
        vals = vals[np.isfinite(vals)]
        rows.append({
            "predictor": pred,
            "coef": float(coef_obs[j]),
            "ci_lo": float(np.percentile(vals, 2.5)) if vals.size else np.nan,
            "ci_hi": float(np.percentile(vals, 97.5)) if vals.size else np.nan,
            "model": model_kind,
            "outcome": y_col,
            "n_rows": int(len(work)),
            "n_patients": int(len(patients)),
        })
    return rows


def parse_events_from_jsons(raw_dir):
    """
    Parse raw patient JSON files into patient_ref -> encounter_key -> event dict.
    Conditions and Procedures are attached to encounters via graph edges.
    """
    banner("PART 0 · PARSING CLINICAL EVENTS FROM RAW JSON GRAPHS")
    files = sorted(glob.glob(os.path.join(raw_dir, "*.json")))
    print(f"  raw_dir:          {raw_dir}")
    print(f"  raw json files:   {len(files)}")
    if not files:
        raise FileNotFoundError(f"No *.json files found in {raw_dir}")

    patients = {}
    n_enc = 0
    n_bad = 0
    for i, fp in enumerate(files):
        try:
            with open(fp, "r") as f:
                g = json.load(f)
        except Exception:
            n_bad += 1
            continue

        pref = str(g.get("attributes", {}).get("patient_reference", os.path.basename(fp)))
        node_info = {}
        enc = {}

        for nd in g.get("nodes", []):
            key = nd.get("key")
            if key is None:
                continue
            attr = nd.get("attributes", {}) or {}
            typ = str(key).split(":")[0]
            code = attr.get("code")
            time = attr.get("time")
            node_info[key] = {"type": typ, "code": code, "time": time}
            if typ == "Encounter":
                enc[key] = {
                    "time": time,
                    "enc_code": code,
                    "procedures": [],
                    "diagnoses": [],
                    "other_codes": [],
                }

        for ed in g.get("edges", []):
            src = ed.get("source")
            tgt = ed.get("target")
            if src not in node_info or tgt not in node_info:
                continue
            if src in enc and tgt not in enc:
                enc_key, other = src, tgt
            elif tgt in enc and src not in enc:
                enc_key, other = tgt, src
            else:
                continue
            o = node_info.get(other, {})
            if o.get("type") == "Procedure":
                enc[enc_key]["procedures"].append(o.get("code"))
            elif o.get("type") == "Condition":
                enc[enc_key]["diagnoses"].append(o.get("code"))
            elif o.get("code") is not None:
                enc[enc_key]["other_codes"].append(o.get("code"))

        enc = {k: v for k, v in enc.items() if v.get("time")}
        patients[pref] = enc
        n_enc += len(enc)
        if (i + 1) % 1000 == 0:
            print(f"  parsed {i+1}/{len(files)} JSONs …")

    print(f"  patients parsed:  {len(patients)}")
    print(f"  bad json files:   {n_bad}")
    print(f"  encounters:       {n_enc}")
    return patients


def sorted_encounter_keys(enc_dict):
    return sorted(enc_dict.keys(), key=lambda k: str(enc_dict[k].get("time", "")))


def encounter_code_set(e):
    codes = []
    if e.get("enc_code") is not None:
        codes.append(e.get("enc_code"))
    codes.extend([c for c in e.get("diagnoses", []) if c is not None])
    codes.extend([c for c in e.get("procedures", []) if c is not None])
    codes.extend([c for c in e.get("other_codes", []) if c is not None])
    return set(map(str, codes))


def build_transition_table(trajectories, patient_ids, events_by_patient, out_dir, max_lag=None):
    """
    Returns:
        rows: list of dicts for CSV/modeling
        deltas: np.ndarray [n_transitions, latent_dim]
        z_before: np.ndarray [n_transitions, latent_dim]
        z_after: np.ndarray [n_transitions, latent_dim]
    """
    banner("BUILDING ALIGNED TRANSITION TABLE")
    max_lag = max_lag or CONFIG["max_lag"]
    rows = []
    deltas = []
    z_before = []
    z_after = []
    n_missing = 0
    n_aligned_patients = 0

    for traj, pid in zip(trajectories, patient_ids):
        enc_dict = events_by_patient.get(str(pid))
        if enc_dict is None:
            n_missing += 1
            continue
        order = sorted_encounter_keys(enc_dict)
        T = min(len(traj), len(order))
        if T < 3:
            continue
        n_aligned_patients += 1
        traj = np.asarray(traj[:T], dtype=float)
        dz = np.diff(traj, axis=0)
        step_norms = np.linalg.norm(dz, axis=1)

        for t in range(T - 1):
            prev_key = order[t]
            tgt_key = order[t + 1]
            prev = enc_dict[prev_key]
            tgt = enc_dict[tgt_key]

            prev_codes = encounter_code_set(prev)
            tgt_codes = encounter_code_set(tgt)
            new_codes = tgt_codes - prev_codes
            dropped_codes = prev_codes - tgt_codes
            retained_codes = prev_codes & tgt_codes
            time_gap = parse_date_days(tgt.get("time")) - parse_date_days(prev.get("time"))
            if not np.isfinite(time_gap):
                time_gap = np.nan

            new_families = Counter(code_family(c) for c in new_codes)
            prev_class = str(prev.get("enc_code")) if prev.get("enc_code") is not None else "UNK"
            tgt_class = str(tgt.get("enc_code")) if tgt.get("enc_code") is not None else "UNK"
            transition_label = f"{prev_class}→{tgt_class}"

            future_disp = np.nan
            future_dir_cos = np.nan
            if t + max_lag < T:
                future_disp = float(np.linalg.norm(traj[t + max_lag] - traj[t]))
                post_vec = traj[t + max_lag] - traj[t + 1]
                denom = np.linalg.norm(dz[t]) * np.linalg.norm(post_vec)
                if denom > 1e-12:
                    future_dir_cos = float(np.dot(dz[t], post_vec) / denom)

            row = {
                "patient_id": str(pid),
                "patient_hash": stable_hash(pid),
                "t": int(t),
                "source_encounter_key": prev_key,
                "target_encounter_key": tgt_key,
                "source_time": prev.get("time"),
                "target_time": tgt.get("time"),
                "time_gap_days": float(time_gap) if np.isfinite(time_gap) else np.nan,
                "log_time_gap_days": safe_log1p(time_gap),
                "latent_step": float(step_norms[t]),
                "future_disp_lag": future_disp,
                "future_dir_cos_lag": future_dir_cos,
                "prev_class": prev_class,
                "target_class": tgt_class,
                "class_transition": transition_label,
                "class_change": int(prev_class != tgt_class),
                "n_proc_prev": int(len([c for c in prev.get("procedures", []) if c is not None])),
                "n_proc_target": int(len([c for c in tgt.get("procedures", []) if c is not None])),
                "n_diag_prev": int(len([c for c in prev.get("diagnoses", []) if c is not None])),
                "n_diag_target": int(len([c for c in tgt.get("diagnoses", []) if c is not None])),
                "n_codes_prev": int(len(prev_codes)),
                "n_codes_target": int(len(tgt_codes)),
                "documentation_delta": int(len(tgt_codes) - len(prev_codes)),
                "code_jaccard_distance": float(jaccard_distance(prev_codes, tgt_codes)),
                "n_new_codes": int(len(new_codes)),
                "n_dropped_codes": int(len(dropped_codes)),
                "n_retained_codes": int(len(retained_codes)),
                "n_new_icd": int(new_families.get("ICD", 0)),
                "n_new_ops": int(new_families.get("OPS", 0)),
                "n_new_encounter_tokens": int(new_families.get("Encounter", 0)),
                "n_new_other": int(new_families.get("Other", 0)),
                "prev_codes": codes_to_str(prev_codes),
                "target_codes": codes_to_str(tgt_codes),
                "new_codes": codes_to_str(new_codes),
                "dropped_codes": codes_to_str(dropped_codes),
            }
            rows.append(row)
            deltas.append(dz[t])
            z_before.append(traj[t])
            z_after.append(traj[t + 1])

    if not rows:
        raise RuntimeError("No aligned transition rows. Check patient_ids vs patient_reference.")

    import pandas as pd
    df = pd.DataFrame(rows)
    q_large = float(np.percentile(df["latent_step"], CONFIG["large_jump_pctile"]))
    q_small = float(np.percentile(df["latent_step"], CONFIG["small_jump_pctile"]))
    df["is_large_jump"] = (df["latent_step"] >= q_large).astype(int)
    df["is_small_jump"] = (df["latent_step"] <= q_small).astype(int)

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "all_aligned_transition_records.csv")
    df.to_csv(csv_path, index=False)
    npz_path = os.path.join(out_dir, "transition_vectors_for_W6.npz")
    np.savez_compressed(
        npz_path,
        deltas=np.asarray(deltas, dtype=np.float32),
        z_before=np.asarray(z_before, dtype=np.float32),
        z_after=np.asarray(z_after, dtype=np.float32),
        class_transition=df["class_transition"].astype(str).to_numpy(),
        patient_hash=df["patient_hash"].astype(str).to_numpy(),
    )

    print(f"  aligned patients:   {n_aligned_patients}  (missing: {n_missing})")
    print(f"  transitions:        {len(df)}")
    print(f"  large threshold:    {q_large:.4f}  (p{CONFIG['large_jump_pctile']})")
    print(f"  small threshold:    {q_small:.4f}  (p{CONFIG['small_jump_pctile']})")
    print(f"  saved:              {csv_path}")
    print(f"  saved vectors:      {npz_path}")
    return df, np.asarray(deltas, dtype=float), q_large, q_small


def analysis_w5_attribution(df, out_dir):
    banner("W5 · MULTIVARIATE JUMP ATTRIBUTION")
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    work = df.copy()
    top_prev = set(work["prev_class"].value_counts().head(6).index)
    top_target = set(work["target_class"].value_counts().head(6).index)
    for c in sorted(top_prev):
        work[f"prev_class={c}"] = (work["prev_class"] == c).astype(int)
    for c in sorted(top_target):
        work[f"target_class={c}"] = (work["target_class"] == c).astype(int)

    base_predictors = [
        "code_jaccard_distance",
        "n_new_codes",
        "n_new_icd",
        "n_new_ops",
        "n_dropped_codes",
        "n_retained_codes",
        "class_change",
        "n_codes_prev",
        "n_codes_target",
        "documentation_delta",
        "n_proc_target",
        "n_diag_target",
        "log_time_gap_days",
        "t",
    ]
    cat_predictors = [c for c in work.columns if c.startswith("prev_class=") or c.startswith("target_class=")]
    predictors = base_predictors + cat_predictors

    for c in predictors:
        work[c] = pd.to_numeric(work[c], errors="coerce")
        med = work[c].median(skipna=True)
        work[c] = work[c].fillna(0.0 if not np.isfinite(med) else med)

    linear_rows = patient_block_bootstrap_coefficients(
        work, predictors, "latent_step", model_kind="linear", n_boot=CONFIG["n_boot"])
    logit_rows = patient_block_bootstrap_coefficients(
        work, predictors, "is_large_jump", model_kind="logistic", n_boot=CONFIG["n_boot"])

    lin = pd.DataFrame(linear_rows).sort_values("coef", key=lambda s: s.abs(), ascending=False)
    logi = pd.DataFrame(logit_rows).sort_values("coef", key=lambda s: s.abs(), ascending=False)
    lin_path = os.path.join(out_dir, "W5_jump_attribution_linear.csv")
    log_path = os.path.join(out_dir, "W5_large_jump_logistic.csv")
    lin.to_csv(lin_path, index=False)
    logi.to_csv(log_path, index=False)

    print("  strongest standardized linear effects on latent_step:")
    for _, r in lin.head(12).iterrows():
        print(f"    {r['predictor']:<28s} beta={r['coef']:+.3f} CI=[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]")
    print("  strongest logistic effects on large-jump probability:")
    for _, r in logi.head(12).iterrows():
        print(f"    {r['predictor']:<28s} logOR={r['coef']:+.3f} CI=[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]")

    focused = [
        "code_jaccard_distance", "n_new_codes", "n_new_icd", "n_new_ops",
        "class_change", "n_codes_target", "documentation_delta",
        "n_proc_target", "n_diag_target", "log_time_gap_days"
    ]
    focused_rows = []
    for pred in focused:
        lr = lin[lin["predictor"] == pred].iloc[0].to_dict() if pred in set(lin["predictor"]) else {}
        gr = logi[logi["predictor"] == pred].iloc[0].to_dict() if pred in set(logi["predictor"]) else {}
        focused_rows.append({
            "predictor": pred,
            "linear_beta": lr.get("coef", np.nan),
            "linear_ci_lo": lr.get("ci_lo", np.nan),
            "linear_ci_hi": lr.get("ci_hi", np.nan),
            "largejump_logOR": gr.get("coef", np.nan),
            "largejump_ci_lo": gr.get("ci_lo", np.nan),
            "largejump_ci_hi": gr.get("ci_hi", np.nan),
        })
    focus_df = pd.DataFrame(focused_rows)
    focus_path = os.path.join(out_dir, "W5_focused_attribution_summary.csv")
    focus_df.to_csv(focus_path, index=False)

    pdf_path = os.path.join(out_dir, "W5_jump_attribution_model.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(9, 6))
        plot_df = focus_df.iloc[::-1]
        y = np.arange(len(plot_df))
        ax.errorbar(
            plot_df["linear_beta"], y,
            xerr=[plot_df["linear_beta"] - plot_df["linear_ci_lo"], plot_df["linear_ci_hi"] - plot_df["linear_beta"]],
            fmt="o", capsize=3
        )
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(plot_df["predictor"])
        ax.set_xlabel("Standardized beta for latent step")
        ax.set_title("W5: Multivariate attribution of latent step size")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.errorbar(
            plot_df["largejump_logOR"], y,
            xerr=[plot_df["largejump_logOR"] - plot_df["largejump_ci_lo"], plot_df["largejump_ci_hi"] - plot_df["largejump_logOR"]],
            fmt="o", capsize=3
        )
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(plot_df["predictor"])
        ax.set_xlabel("Standardized log-odds for top-decile large jump")
        ax.set_title("W5: Multivariate attribution of large-jump probability")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    print(f"  saved: {lin_path}")
    print(f"  saved: {log_path}")
    print(f"  saved: {focus_path}")
    print(f"  saved: {pdf_path}")
    return {"linear_csv": lin_path, "logistic_csv": log_path, "focused_csv": focus_path}


def cosine_alignment_to_prototype(D, proto):
    proto_norm = np.linalg.norm(proto)
    if proto_norm < 1e-12 or D.shape[0] == 0:
        return np.full(D.shape[0], np.nan)
    norms = np.linalg.norm(D, axis=1)
    denom = norms * proto_norm
    ok = denom > 1e-12
    out = np.full(D.shape[0], np.nan)
    out[ok] = (D[ok] @ proto) / denom[ok]
    return out


def analysis_w6_transition_vectors(df, deltas, out_dir):
    banner("W6 · ENCOUNTER-TRANSITION VECTOR FIELDS")
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    labels = df["class_transition"].astype(str).to_numpy()
    all_D = np.asarray(deltas, dtype=float)
    rows = []
    min_n = CONFIG["min_transition_count"]
    n_perm = CONFIG["n_perm"]

    counts = Counter(labels)
    kept = [lab for lab, n in counts.items() if n >= min_n]
    print(f"  transitions total:    {len(counts)}")
    print(f"  transitions kept n≥{min_n}: {len(kept)}")

    n_all = all_D.shape[0]
    for lab in sorted(kept, key=lambda x: counts[x], reverse=True):
        idx = np.where(labels == lab)[0]
        D = all_D[idx]
        n = D.shape[0]
        proto = D.mean(axis=0)
        proto_norm = float(np.linalg.norm(proto))
        mean_step = float(np.linalg.norm(D, axis=1).mean())
        align = cosine_alignment_to_prototype(D, proto)
        mean_align = float(np.nanmean(align))
        lo_align, hi_align = bootstrap_ci(align, n_boot=min(CONFIG["n_boot"], 500))

        null_norm = []
        null_align = []
        for _ in range(n_perm):
            ridx = RNG.choice(n_all, size=n, replace=False if n <= n_all else True)
            R = all_D[ridx]
            rproto = R.mean(axis=0)
            null_norm.append(np.linalg.norm(rproto))
            null_align.append(np.nanmean(cosine_alignment_to_prototype(R, rproto)))
        null_norm = np.asarray(null_norm)
        null_align = np.asarray(null_align)
        p_norm = (np.sum(null_norm >= proto_norm) + 1) / (n_perm + 1)
        p_align = (np.sum(null_align >= mean_align) + 1) / (n_perm + 1)

        rows.append({
            "class_transition": lab,
            "n": int(n),
            "mean_step": mean_step,
            "prototype_norm": proto_norm,
            "prototype_norm_null_mean": float(null_norm.mean()),
            "prototype_norm_p": float(p_norm),
            "mean_alignment": mean_align,
            "alignment_ci_lo": lo_align,
            "alignment_ci_hi": hi_align,
            "alignment_null_mean": float(null_align.mean()),
            "alignment_p": float(p_align),
        })

    res = pd.DataFrame(rows).sort_values(["prototype_norm_p", "prototype_norm"], ascending=[True, False])
    csv_path = os.path.join(out_dir, "W6_context_transition_vectors.csv")
    res.to_csv(csv_path, index=False)

    print("  top transition prototypes:")
    for _, r in res.head(12).iterrows():
        print(f"    {r['class_transition']:<12s} n={int(r['n']):5d} proto_norm={r['prototype_norm']:.3f} "
              f"align={r['mean_alignment']:.3f} p_norm={r['prototype_norm_p']:.4f}")

    pdf_path = os.path.join(out_dir, "W6_context_transition_vector_fields.pdf")
    with PdfPages(pdf_path) as pdf:
        top = res.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(top["class_transition"], top["prototype_norm"])
        ax.set_xlabel("|| mean Δz for transition class ||")
        ax.set_title("W6: Context-transition prototype strength")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.errorbar(
            top["mean_alignment"], np.arange(len(top)),
            xerr=[top["mean_alignment"] - top["alignment_ci_lo"], top["alignment_ci_hi"] - top["mean_alignment"]],
            fmt="o", capsize=3
        )
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(np.arange(len(top)))
        ax.set_yticklabels(top["class_transition"])
        ax.set_xlabel("Mean cosine alignment to transition prototype")
        ax.set_title("W6: Directional consistency within context transitions")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    print(f"  saved: {csv_path}")
    print(f"  saved: {pdf_path}")
    return {"csv": csv_path, "n_kept": int(len(kept))}


def nearest_neighbor_matching(treated, controls, covariates, exact_col=None):
    """Return matched pairs DataFrame index_treated/index_control."""
    import pandas as pd
    try:
        from sklearn.neighbors import NearestNeighbors
    except Exception as e:
        raise RuntimeError("scikit-learn is required for W7 matching.") from e

    pairs = []
    controls_pool = controls.copy()
    if CONFIG["max_matching_controls"] is not None:
        controls_pool = controls_pool.sample(
            min(CONFIG["max_matching_controls"], len(controls_pool)), random_state=13)

    for group_val, t_group in treated.groupby(exact_col) if exact_col else [(None, treated)]:
        if exact_col:
            c_group = controls_pool[controls_pool[exact_col] == group_val]
            if len(c_group) < 5:
                c_group = controls_pool
        else:
            c_group = controls_pool
        if len(c_group) == 0 or len(t_group) == 0:
            continue
        Xc = c_group[covariates].to_numpy(dtype=float)
        Xt = t_group[covariates].to_numpy(dtype=float)
        X_all = np.vstack([Xc, Xt])
        X_all, mu, sd = zscore_matrix(X_all)
        Xc_z = X_all[:len(Xc)]
        Xt_z = X_all[len(Xc):]
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(Xc_z)
        dist, ind = nn.kneighbors(Xt_z)
        for i, ridx in enumerate(ind[:, 0]):
            pairs.append({
                "treated_index": t_group.index[i],
                "control_index": c_group.index[ridx],
                "distance": float(dist[i, 0]),
                "exact_group": group_val,
            })
    return pd.DataFrame(pairs)


def analysis_w7_matching(df, out_dir):
    banner("W7 · MATCHED CONTEXT-CHANGE ANALYSIS")
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    work = df.copy()
    covariates = [
        "code_jaccard_distance", "n_codes_prev", "n_codes_target",
        "n_new_codes", "n_dropped_codes", "log_time_gap_days", "t"
    ]
    for c in covariates:
        work[c] = pd.to_numeric(work[c], errors="coerce")
        med = work[c].median(skipna=True)
        work[c] = work[c].fillna(0.0 if not np.isfinite(med) else med)

    treated = work[work["class_change"] == 1].copy()
    controls = work[work["class_change"] == 0].copy()
    print(f"  treated class-change transitions: {len(treated)}")
    print(f"  control no-change transitions:    {len(controls)}")

    pairs = nearest_neighbor_matching(treated, controls, covariates, exact_col="prev_class")
    if pairs.empty:
        print("  ⚠ no matched pairs found")
        return None

    tdf = work.loc[pairs["treated_index"].values].reset_index(drop=True)
    cdf = work.loc[pairs["control_index"].values].reset_index(drop=True)
    pair_df = pairs.reset_index(drop=True).copy()
    pair_df["treated_patient_hash"] = tdf["patient_hash"].values
    pair_df["control_patient_hash"] = cdf["patient_hash"].values
    pair_df["treated_prev_class"] = tdf["prev_class"].values
    pair_df["treated_target_class"] = tdf["target_class"].values
    pair_df["control_prev_class"] = cdf["prev_class"].values
    pair_df["control_target_class"] = cdf["target_class"].values

    outcomes = ["latent_step", "future_disp_lag", "future_dir_cos_lag"]
    rows = []
    for out in outcomes:
        tv = pd.to_numeric(tdf[out], errors="coerce").to_numpy(dtype=float)
        cv = pd.to_numeric(cdf[out], errors="coerce").to_numpy(dtype=float)
        diff = tv - cv
        diff = diff[np.isfinite(diff)]
        lo, hi = bootstrap_ci(diff, n_boot=CONFIG["n_boot"])
        rows.append({
            "outcome": out,
            "n_pairs": int(diff.size),
            "treated_mean": float(np.nanmean(tv)),
            "control_mean": float(np.nanmean(cv)),
            "mean_diff": float(np.nanmean(diff)),
            "ci_lo": lo,
            "ci_hi": hi,
        })
        pair_df[f"diff_{out}"] = tv - cv

    res = pd.DataFrame(rows)
    csv_pairs = os.path.join(out_dir, "W7_matched_context_change_pairs.csv")
    csv_eff = os.path.join(out_dir, "W7_matched_context_change_effects.csv")
    pair_df.to_csv(csv_pairs, index=False)
    res.to_csv(csv_eff, index=False)

    print("  matched effects:")
    for _, r in res.iterrows():
        print(f"    {r['outcome']:<18s} diff={r['mean_diff']:+.3f} CI=[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] n={int(r['n_pairs'])}")

    pdf_path = os.path.join(out_dir, "W7_matched_context_change_analysis.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        plot = res.iloc[::-1]
        y = np.arange(len(plot))
        ax.errorbar(
            plot["mean_diff"], y,
            xerr=[plot["mean_diff"] - plot["ci_lo"], plot["ci_hi"] - plot["mean_diff"]],
            fmt="o", capsize=3
        )
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(plot["outcome"])
        ax.set_xlabel("Matched mean difference: context-change − no-change")
        ax.set_title("W7: Matched effect of encounter-class changes")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(pair_df["distance"], bins=40)
        ax.set_xlabel("Nearest-neighbor matching distance")
        ax.set_ylabel("Pairs")
        ax.set_title("W7: Matching diagnostics")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    print(f"  saved: {csv_pairs}")
    print(f"  saved: {csv_eff}")
    print(f"  saved: {pdf_path}")
    return {"pairs_csv": csv_pairs, "effects_csv": csv_eff}


def analysis_w8_density_confounder(df, out_dir):
    banner("W8 · DOCUMENTATION-DENSITY CONFOUNDER TEST")
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    cols = [
        "latent_step", "is_large_jump", "n_codes_target", "n_codes_prev",
        "documentation_delta", "n_proc_target", "n_diag_target",
        "code_jaccard_distance", "n_new_codes", "class_change", "log_time_gap_days"
    ]
    work = df[cols].copy()
    for c in cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    corr_rows = []
    for c in cols[2:]:
        s = work[["latent_step", c]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) < 10:
            rho = np.nan
        else:
            rho = float(s["latent_step"].corr(s[c], method="spearman"))
        corr_rows.append({"variable": c, "spearman_with_latent_step": rho, "n": int(len(s))})
    corr_df = pd.DataFrame(corr_rows).sort_values("spearman_with_latent_step", key=lambda x: x.abs(), ascending=False)

    large = df[df["is_large_jump"] == 1]
    small = df[df["is_small_jump"] == 1]
    comp_rows = []
    for c in ["n_codes_target", "n_codes_prev", "documentation_delta", "n_proc_target", "n_diag_target", "code_jaccard_distance", "class_change"]:
        lv = pd.to_numeric(large[c], errors="coerce").dropna().to_numpy(dtype=float)
        sv = pd.to_numeric(small[c], errors="coerce").dropna().to_numpy(dtype=float)
        diff = lv.mean() - sv.mean()
        lo, hi = bootstrap_ci(lv[:, None].flatten() * 0 + diff, n_boot=10) if False else (np.nan, np.nan)
        diffs = []
        for _ in range(CONFIG["n_boot"]):
            lbi = RNG.choice(lv, size=len(lv), replace=True)
            sbi = RNG.choice(sv, size=len(sv), replace=True)
            diffs.append(lbi.mean() - sbi.mean())
        comp_rows.append({
            "variable": c,
            "large_mean": float(lv.mean()),
            "small_mean": float(sv.mean()),
            "large_minus_small": float(diff),
            "ci_lo": float(np.percentile(diffs, 2.5)),
            "ci_hi": float(np.percentile(diffs, 97.5)),
            "n_large": int(len(lv)),
            "n_small": int(len(sv)),
        })
    comp_df = pd.DataFrame(comp_rows)

    corr_path = os.path.join(out_dir, "W8_density_spearman_correlations.csv")
    comp_path = os.path.join(out_dir, "W8_large_vs_small_density_comparison.csv")
    corr_df.to_csv(corr_path, index=False)
    comp_df.to_csv(comp_path, index=False)

    print("  Spearman correlations with latent_step:")
    for _, r in corr_df.iterrows():
        print(f"    {r['variable']:<24s} rho={r['spearman_with_latent_step']:+.3f} n={int(r['n'])}")
    print("  large vs small jump comparison:")
    for _, r in comp_df.iterrows():
        print(f"    {r['variable']:<24s} large={r['large_mean']:.3f} small={r['small_mean']:.3f} diff={r['large_minus_small']:+.3f}")

    pdf_path = os.path.join(out_dir, "W8_documentation_density_confounder.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        plot = corr_df.iloc[::-1]
        ax.barh(plot["variable"], plot["spearman_with_latent_step"])
        ax.axvline(0, color="black", lw=1)
        ax.set_xlabel("Spearman rho with latent step")
        ax.set_title("W8: Is latent movement explained by documentation density?")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5.5))
        plot = comp_df.iloc[::-1]
        y = np.arange(len(plot))
        ax.errorbar(
            plot["large_minus_small"], y,
            xerr=[plot["large_minus_small"] - plot["ci_lo"], plot["ci_hi"] - plot["large_minus_small"]],
            fmt="o", capsize=3
        )
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(plot["variable"])
        ax.set_xlabel("Mean difference: large jumps − small jumps")
        ax.set_title("W8: Documentation/content differences in large jumps")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        x = pd.to_numeric(df["n_codes_target"], errors="coerce")
        yv = pd.to_numeric(df["latent_step"], errors="coerce")
        ok = np.isfinite(x) & np.isfinite(yv)
        bins = np.quantile(x[ok], np.linspace(0, 1, 11))
        bins = np.unique(bins)
        mids, means, los, his = [], [], [], []
        for lo_b, hi_b in zip(bins[:-1], bins[1:]):
            m = ok & (x >= lo_b) & (x <= hi_b)
            vals = yv[m].to_numpy(dtype=float)
            if len(vals) < 10:
                continue
            mids.append((lo_b + hi_b) / 2)
            means.append(vals.mean())
            lci, hci = bootstrap_ci(vals, n_boot=min(CONFIG["n_boot"], 500))
            los.append(lci); his.append(hci)
        ax.errorbar(mids, means, yerr=[np.array(means) - np.array(los), np.array(his) - np.array(means)], fmt="o-", capsize=3)
        ax.set_xlabel("Target encounter code count (binned)")
        ax.set_ylabel("Mean latent step")
        ax.set_title("W8: Target documentation density vs latent step")
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    print(f"  saved: {corr_path}")
    print(f"  saved: {comp_path}")
    print(f"  saved: {pdf_path}")
    return {"correlations_csv": corr_path, "comparison_csv": comp_path}


def analysis_w9_claim_decomposition(out_dir, summaries):
    banner("W9 · CLAIM DECOMPOSITION SUMMARY")
    import pandas as pd

    rows = [
        {
            "claim": "Low-dimensional latent geometry",
            "status": "weak / prior-sensitive",
            "supporting_evidence": "Prior W4 should be used: intrinsic dimensionality is point-cloud/architecture dependent and not a temporal-order result.",
            "recommended_wording": "Report compressed geometry descriptively, not as proof of learned clinical regimes.",
        },
        {
            "claim": "Metastable clinical regimes / attractors",
            "status": "not validated as clinical states",
            "supporting_evidence": "Cluster separation can survive controls and may be stronger in untrained encoders; do not over-interpret KMeans basins.",
            "recommended_wording": "Use 'cluster-like regions' or 'latent regimes' only as descriptive geometry; avoid clinical attractor claims.",
        },
        {
            "claim": "Latent step reflects symbolic clinical change",
            "status": "supported if W5/W8 show positive code-change effects",
            "supporting_evidence": "W5/W8 quantify code-jaccard, new ICD/OPS, retained codes, and documentation density jointly.",
            "recommended_wording": "Latent motion is associated with documented code-set change, not necessarily causal clinical transition.",
        },
        {
            "claim": "Large jumps are care-context transitions",
            "status": "supported if W5/W6/W7 positive",
            "supporting_evidence": "W5 class_change effect, W6 transition-vector prototypes, W7 matched class-change effect.",
            "recommended_wording": "Large jumps are better characterized as care-context-conditioned transitions than as code-count spikes.",
        },
        {
            "claim": "Temporal persistence is learned / temporally ordered",
            "status": "strongest surviving claim",
            "supporting_evidence": "Prior W1/W4: persistence gap exceeds untrained and time-shuffled controls.",
            "recommended_wording": "Training amplifies temporally persistent structure in encounter-level latent trajectories.",
        },
        {
            "claim": "Clinical decision support relevance",
            "status": "not established",
            "supporting_evidence": "All analyses are representation-level; no prospective or causal validation.",
            "recommended_wording": "Explicitly state that latent dynamics are not validated for individual patient management.",
        },
    ]
    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "W9_claim_decomposition_summary.csv")
    txt_path = os.path.join(out_dir, "W9_rebuttal_ready_claim_decomposition.txt")
    df.to_csv(csv_path, index=False)

    with open(txt_path, "w") as f:
        f.write("W9 CLAIM DECOMPOSITION — REBUTTAL / PAPER TEXT\n")
        f.write("=" * 62 + "\n\n")
        for _, r in df.iterrows():
            f.write(f"CLAIM: {r['claim']}\n")
            f.write(f"STATUS: {r['status']}\n")
            f.write(f"EVIDENCE: {r['supporting_evidence']}\n")
            f.write(f"WORDING: {r['recommended_wording']}\n\n")

        f.write("Suggested synthesis paragraph:\n")
        f.write("The additional context-conditioned analyses separate static latent geometry from temporally ordered clinical structure. "
                "While low-dimensional geometry and cluster-like regions should be treated as descriptive and prior-sensitive rather than as validated clinical attractors, "
                "the transition-level analyses test whether latent movement is tied to observed symbolic clinical context. "
                "The appropriate revised claim is therefore that the model captures care-context-conditioned temporal structure in FHIR-based encounter trajectories, "
                "not that it discovers clinically validated metastable disease states.\n")

    print(f"  saved: {csv_path}")
    print(f"  saved: {txt_path}")
    return {"csv": csv_path, "txt": txt_path}


def main():
    banner("CONTEXT-CONDITIONED TRANSITION ANALYSIS")
    pipe_path = _resolve_local_file(CONFIG["pipeline_file"])
    pipe = _load_module(pipe_path, "pipeline_context_conditioned")
    cfg = dict(pipe.CONFIG)
    if CONFIG["override_max_patients"] is not None:
        cfg["max_patients"] = CONFIG["override_max_patients"]

    out_dir = os.path.join(cfg["output_dir"], CONFIG["output_subdir"])
    os.makedirs(out_dir, exist_ok=True)
    print(f"  pipeline:     {pipe_path}")
    print(f"  output_dir:   {out_dir}")

    banner("STEP 1 · LOADING MODEL/DATA AND EXTRACTING TRAJECTORIES")
    model, dataset, device, _model_config = pipe.load_model_and_data(cfg)
    extracted = pipe.extract_per_encounter_embeddings(model, dataset, device, cfg)
    if len(extracted) == 3:
        trajectories, patient_ids, _token_data = extracted
    elif len(extracted) >= 4:
        trajectories, patient_ids = extracted[0], extracted[1]
    else:
        raise RuntimeError("Unexpected return from extract_per_encounter_embeddings")
    print(f"  trajectories: {len(trajectories)} patients")
    print(f"  states:       {sum(t.shape[0] for t in trajectories)} encounter states")

    raw_dir = CONFIG["raw_json_dir"]
    if raw_dir is None:
        raw_dir = os.path.join(cfg.get("data_path_fallback", ""), "raw")
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(
            f"Raw JSON dir not found: {raw_dir}. Set CONFIG['raw_json_dir'] manually."
        )
    events_by_patient = parse_events_from_jsons(raw_dir)

    df, deltas, q_large, q_small = build_transition_table(
        trajectories, patient_ids, events_by_patient, out_dir, max_lag=CONFIG["max_lag"])

    summaries = {
        "n_transitions": int(len(df)),
        "q_large": float(q_large),
        "q_small": float(q_small),
    }

    if CONFIG["run_w5_attribution"]:
        summaries["W5"] = analysis_w5_attribution(df, out_dir)
    if CONFIG["run_w6_transition_vectors"]:
        summaries["W6"] = analysis_w6_transition_vectors(df, deltas, out_dir)
    if CONFIG["run_w7_matching"]:
        summaries["W7"] = analysis_w7_matching(df, out_dir)
    if CONFIG["run_w8_density_confounder"]:
        summaries["W8"] = analysis_w8_density_confounder(df, out_dir)
    if CONFIG["run_w9_claim_decomposition"]:
        summaries["W9"] = analysis_w9_claim_decomposition(out_dir, summaries)

    summary_json = os.path.join(out_dir, "context_conditioned_summary.json")
    with open(summary_json, "w") as f:
        json.dump(summaries, f, indent=2)

    summary_txt = os.path.join(out_dir, "context_conditioned_console_summary.txt")
    with open(summary_txt, "w") as f:
        f.write("CONTEXT-CONDITIONED TRANSITION ANALYSIS — SUMMARY\n")
        f.write("=" * 62 + "\n\n")
        f.write(f"n_transitions: {len(df)}\n")
        f.write(f"large_jump_threshold: {q_large:.6f}\n")
        f.write(f"small_jump_threshold: {q_small:.6f}\n")
        f.write(f"output_dir: {out_dir}\n\n")
        f.write("Paste the console output and these key CSV rows back into chat for interpretation.\n")
        f.write("Priority files:\n")
        for fn in [
            "W5_focused_attribution_summary.csv",
            "W6_context_transition_vectors.csv",
            "W7_matched_context_change_effects.csv",
            "W8_large_vs_small_density_comparison.csv",
            "W9_rebuttal_ready_claim_decomposition.txt",
        ]:
            f.write(f"  - {os.path.join(out_dir, fn)}\n")

    banner("DONE")
    print(f"  summary_json: {summary_json}")
    print(f"  summary_txt:  {summary_txt}")
    print("\nInterpretation target:")
    print("  Paste the W5/W6/W7/W8 console blocks here. I will turn them into the")
    print("  revised paper/rebuttal story: geometry prior vs learned temporal context.")


if __name__ == "__main__":
    main()
