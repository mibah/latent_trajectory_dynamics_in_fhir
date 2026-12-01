import os
import sys
import json
import glob
import copy
import warnings
from collections import defaultdict, Counter

import numpy as np

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(42)


PIPELINE_FILE = "dynamics_of_semantic_patient_networks_extended_ci.py"

RAW_JSON_DIR = None

EVENT_PREFIXES = {
    "procedure": "Procedure:",
    "diagnosis": "Condition:",
    "encounter": "Encounter:",
}

LARGE_JUMP_PCTILE = 90
SMALL_JUMP_PCTILE = 50

N_PERMUTATIONS = 1000
N_NULL_REPEATS = 10
K_SWEEP = list(range(2, 13))

OUTPUT_SUBDIR = "reviewer_response"


def _load_pipeline_module():
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, PIPELINE_FILE)
    if not os.path.isfile(path):
        alt = os.path.join(os.getcwd(), PIPELINE_FILE)
        if os.path.isfile(alt):
            path = alt
        else:
            raise FileNotFoundError(
                f"Could not find {PIPELINE_FILE}. Set PIPELINE_FILE to its "
                f"absolute path."
            )
    spec = importlib.util.spec_from_file_location("pipeline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def banner(t, c="="):
    print("\n" + c * 74 + f"\n{t}\n" + c * 74)


def parse_events_from_jsons(raw_dir):
    """
    For every patient JSON, return:
        patient_ref -> { encounter_key -> {
                            "time": <date str>,
                            "procedures": [codes],
                            "diagnoses":  [codes],
                            "enc_code":   <AMB/IMP/...>,
                        } }
    We attach each Condition/Procedure to the Encounter it links to via edges,
    exactly the same grouping the model sees.
    """
    banner("PART 0 · PARSING CLINICAL EVENTS FROM RAW JSON GRAPHS")
    files = sorted(glob.glob(os.path.join(raw_dir, "*.json")))
    print(f"  raw json files found:  {len(files)}")
    if not files:
        raise FileNotFoundError(f"No JSON files in {raw_dir}")

    patients = {}
    n_enc_total = 0
    for fp in files:
        try:
            with open(fp) as f:
                g = json.load(f)
        except Exception:
            continue

        pref = str(g.get("attributes", {}).get("patient_reference", os.path.basename(fp)))

        node_info = {}
        enc_keys = []
        for nd in g.get("nodes", []):
            key = nd["key"]
            attr = nd.get("attributes", {})
            code = attr.get("code")
            time = attr.get("time")
            ntype = key.split(":")[0]
            node_info[key] = (ntype, code, time)
            if ntype == "Encounter":
                enc_keys.append(key)

        enc = {}
        for ek in enc_keys:
            _, ecode, etime = node_info[ek]
            enc[ek] = {"time": etime, "enc_code": ecode,
                       "procedures": [], "diagnoses": []}

        for ed in g.get("edges", []):
            src = ed.get("source")
            tgt = ed.get("target")
            enc_key = tgt if tgt in enc else (src if src in enc else None)
            other   = src if enc_key == tgt else tgt
            if enc_key is None or other not in node_info:
                continue
            otype, ocode, _ = node_info[other]
            if otype == "Procedure":
                enc[enc_key]["procedures"].append(ocode)
            elif otype == "Condition":
                enc[enc_key]["diagnoses"].append(ocode)

        enc = {k: v for k, v in enc.items() if v["time"]}
        patients[pref] = enc
        n_enc_total += len(enc)

    print(f"  patients parsed:       {len(patients)}")
    print(f"  encounters w/ events:  {n_enc_total}")
    return patients


def _sorted_encounters(enc_dict):
    """Return encounter keys sorted by date (chronological)."""
    def _key(k):
        t = enc_dict[k]["time"]
        return t
    return sorted(enc_dict.keys(), key=_key)


def analysis_v1_jump_event(trajectories, patient_ids, events_by_patient,
                           out_dir):
    """
    Align each latent trajectory with its patient's chronologically ordered
    encounters, compute per-step jump magnitude, and test whether the events
    that co-occur with LARGE jumps differ from those with SMALL jumps.

    Key idea: the jump is a property of the embedding; the event is a property
    of the raw record. Enrichment of, e.g., surgery codes in large-jump target
    encounters is direct evidence that transitions are event-driven.
    """
    banner("ANALYSIS V1 · JUMP ↔ EVENT CORRESPONDENCE  (Point 1)")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    large_events = {"procedure": Counter(), "diagnosis": Counter(),
                    "enc_change": 0, "n": 0}
    small_events = {"procedure": Counter(), "diagnosis": Counter(),
                    "enc_change": 0, "n": 0}

    all_jump_records = []
    n_aligned = 0
    n_missing = 0

    for traj, pid in zip(trajectories, patient_ids):
        enc_dict = events_by_patient.get(str(pid))
        if enc_dict is None:
            n_missing += 1
            continue
        enc_order = _sorted_encounters(enc_dict)
        T = min(len(traj), len(enc_order))
        if T < 3:
            continue
        n_aligned += 1

        dz = np.diff(traj[:T], axis=0)
        jump_mag = np.linalg.norm(dz, axis=1)
        for s in range(len(jump_mag)):
            tgt_enc = enc_order[s + 1]
            all_jump_records.append((pid, s, jump_mag[s], tgt_enc))

    if not all_jump_records:
        print("  ⚠ no alignable jumps — check that patient_ids match "
              "patient_reference in the JSONs.")
        return None

    mags = np.array([r[2] for r in all_jump_records])
    q_large = np.percentile(mags, LARGE_JUMP_PCTILE)
    q_small = np.percentile(mags, SMALL_JUMP_PCTILE)
    print(f"  aligned patients:      {n_aligned}  (missing: {n_missing})")
    print(f"  total jumps:           {len(all_jump_records)}")
    print(f"  large-jump threshold:  {q_large:.4f}  (>= p{LARGE_JUMP_PCTILE})")
    print(f"  small-jump threshold:  {q_small:.4f}  (<= p{SMALL_JUMP_PCTILE})")

    for pid, s, mag, tgt_enc in all_jump_records:
        enc_dict = events_by_patient[str(pid)]
        enc_order = _sorted_encounters(enc_dict)
        prev_enc = enc_order[s]
        rec = enc_dict[tgt_enc]
        bucket = None
        if mag >= q_large:
            bucket = large_events
        elif mag <= q_small:
            bucket = small_events
        if bucket is None:
            continue
        bucket["n"] += 1
        for p in rec["procedures"]:
            bucket["procedure"][p] += 1
        for d in rec["diagnoses"]:
            bucket["diagnosis"][d] += 1
        if enc_dict[prev_enc]["enc_code"] != rec["enc_code"]:
            bucket["enc_change"] += 1

    def _rate(bucket, kind):
        return (sum(bucket[kind].values()) / bucket["n"]) if bucket["n"] else 0.0

    print("\n  mean events per TARGET encounter:")
    print(f"    {'':22s}{'large jumps':>14s}{'small jumps':>14s}")
    for kind in ["procedure", "diagnosis"]:
        print(f"    {kind:22s}{_rate(large_events, kind):>14.3f}"
              f"{_rate(small_events, kind):>14.3f}")
    la_change = large_events["enc_change"] / max(large_events["n"], 1)
    sm_change = small_events["enc_change"] / max(small_events["n"], 1)
    print(f"    {'enc-type change frac':22s}{la_change:>14.3f}{sm_change:>14.3f}")

    proc_per_jump = []
    label = []
    for pid, s, mag, tgt_enc in all_jump_records:
        if mag >= q_large:
            lab = 1
        elif mag <= q_small:
            lab = 0
        else:
            continue
        enc_dict = events_by_patient[str(pid)]
        nproc = len(enc_dict[tgt_enc]["procedures"])
        proc_per_jump.append(nproc)
        label.append(lab)
    proc_per_jump = np.array(proc_per_jump)
    label = np.array(label)

    obs = proc_per_jump[label == 1].mean() - proc_per_jump[label == 0].mean()
    null = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        perm = RNG.permutation(label)
        null[i] = proc_per_jump[perm == 1].mean() - proc_per_jump[perm == 0].mean()
    p_val = (np.sum(np.abs(null) >= abs(obs)) + 1) / (N_PERMUTATIONS + 1)
    print(f"\n  permutation test (procedure-rate diff, large-small):")
    print(f"    observed diff:       {obs:+.4f}")
    print(f"    null 95% interval:   [{np.percentile(null,2.5):+.4f}, "
          f"{np.percentile(null,97.5):+.4f}]")
    print(f"    p-value:             {p_val:.4f}")
    if p_val < 0.05 and obs > 0:
        print("    → large latent jumps carry SIGNIFICANTLY more documented")
        print("      procedures at the target encounter: event-driven ✓")

    def _odds(code_kind):
        rows = []
        all_codes = set(large_events[code_kind]) | set(small_events[code_kind])
        La = large_events["n"] or 1
        Sm = small_events["n"] or 1
        for c in all_codes:
            a = large_events[code_kind][c] / La
            b = small_events[code_kind][c] / Sm
            orat = (a + 1e-6) / (b + 1e-6)
            rows.append((c, large_events[code_kind][c],
                         small_events[code_kind][c], orat))
        rows.sort(key=lambda r: r[3], reverse=True)
        return rows

    proc_odds = _odds("procedure")
    print("\n  TOP procedures enriched in large jumps (code, n_large, "
          "n_small, odds):")
    for c, nl, ns, orr in proc_odds[:10]:
        print(f"    {str(c):16s}  {nl:5d}  {ns:5d}   OR={orr:6.2f}")

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "V1_jump_event_correspondence.csv")
    with open(csv_path, "w") as f:
        f.write("kind,code,n_large,n_small,odds_ratio\n")
        for kind, odds in [("procedure", proc_odds),
                           ("diagnosis", _odds("diagnosis"))]:
            for c, nl, ns, orr in odds:
                f.write(f"{kind},{c},{nl},{ns},{orr:.4f}\n")
    print(f"\n  wrote {csv_path}")

    pdf_path = os.path.join(out_dir, "V1_jump_event_correspondence.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].hist(null, bins=40, color="0.7", label="permutation null")
        axes[0].axvline(obs, color="crimson", lw=2,
                        label=f"observed (p={p_val:.3f})")
        axes[0].set_xlabel("procedure-rate diff (large − small)")
        axes[0].set_ylabel("count")
        axes[0].set_title("Event-driven test: procedures at target encounter")
        axes[0].legend()
        top = proc_odds[:12]
        axes[1].barh([str(c) for c, *_ in top][::-1],
                     [o for *_, o in top][::-1], color="steelblue")
        axes[1].set_xlabel("odds ratio (large vs small jump)")
        axes[1].set_title("Procedures enriched at large-jump targets")
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)
    print(f"  wrote {pdf_path}")

    return {"p_value": float(p_val), "obs_diff": float(obs),
            "n_large": large_events["n"], "n_small": small_events["n"],
            "top_procedures": proc_odds[:10]}


def _core_geometry_stats(trajectories, n_pca=10, k=5, max_tau=8):
    """Compact fingerprint of the dynamics: intrinsic dim, metastability
    (silhouette of k-means), Lyapunov slope, jump-persistence gap."""
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    X = np.vstack(trajectories)
    n_pca_eff = min(n_pca, X.shape[1], X.shape[0] - 1)
    pca = PCA(n_components=n_pca_eff).fit(X)
    evr = pca.explained_variance_ratio_
    intrinsic_dim = int(np.searchsorted(np.cumsum(evr), 0.90) + 1)

    Z = pca.transform(X)
    kk = min(k, max(2, Z.shape[0] // 50))
    try:
        lab = KMeans(n_clusters=kk, n_init=5, random_state=0).fit_predict(Z)
        sil = silhouette_score(Z, lab) if len(set(lab)) > 1 else 0.0
    except Exception:
        sil = 0.0

    div = []
    for traj in trajectories:
        if traj.shape[0] < max_tau + 2:
            continue
        for t in range(traj.shape[0] - max_tau - 1):
            d0 = np.linalg.norm(traj[t + 1] - traj[t]) + 1e-9
            dT = np.linalg.norm(traj[t + max_tau] - traj[t]) + 1e-9
            div.append(np.log(dT / d0) / max_tau)
    lyap = float(np.mean(div)) if div else 0.0

    big, small = [], []
    for traj in trajectories:
        if traj.shape[0] < max_tau + 2:
            continue
        steps = np.linalg.norm(np.diff(traj, axis=0), axis=1)
        q90 = np.percentile(steps, 90)
        med = np.percentile(steps, 50)
        for t in range(len(steps) - max_tau):
            fut = np.linalg.norm(traj[t + max_tau] - traj[t])
            if steps[t] >= q90:
                big.append(fut)
            elif steps[t] <= med:
                small.append(fut)
    gap = (np.mean(big) - np.mean(small)) if big and small else 0.0

    return {"intrinsic_dim": intrinsic_dim, "silhouette": float(sil),
            "lyapunov": lyap, "persistence_gap": float(gap)}


def analysis_v2_null_models(trajectories, rebuild_untrained_fn, out_dir):
    """
    Compare the real embedding fingerprint against null models. rebuild_
    untrained_fn() should return trajectories from a freshly re-initialised
    (untrained) encoder, or None if unavailable (then we skip that null only).
    """
    banner("ANALYSIS V2 · NULL-MODEL BATTERY  (Point 2)")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    real = _core_geometry_stats(trajectories)
    print("  REAL trained embedding:")
    for k, v in real.items():
        print(f"    {k:18s} {v:.4f}")

    results = {"real": real}

    def _shuffled():
        out = []
        for traj in trajectories:
            idx = RNG.permutation(traj.shape[0])
            out.append(traj[idx])
        return out

    def _gaussian():
        X = np.vstack(trajectories)
        mu = X.mean(0); cov = np.cov(X.T)
        out = []
        for traj in trajectories:
            out.append(RNG.multivariate_normal(mu, cov, size=traj.shape[0]))
        return out

    null_specs = [("shuffled", _shuffled), ("gaussian", _gaussian)]
    if rebuild_untrained_fn is not None:
        null_specs.insert(0, ("untrained", rebuild_untrained_fn))

    for name, fn in null_specs:
        stats_reps = defaultdict(list)
        reps = N_NULL_REPEATS if name != "untrained" else max(3, N_NULL_REPEATS // 3)
        for _ in range(reps):
            try:
                trs = fn()
            except Exception as e:
                print(f"  ⚠ null '{name}' failed: {e}")
                trs = None
            if trs is None:
                break
            s = _core_geometry_stats(trs)
            for kk, vv in s.items():
                stats_reps[kk].append(vv)
        if stats_reps:
            summ = {kk: (float(np.mean(v)), float(np.std(v)))
                    for kk, v in stats_reps.items()}
            results[name] = summ
            print(f"\n  NULL '{name}'  (mean ± sd over {reps} reps):")
            for kk, (m, sd) in summ.items():
                z = (real[kk] - m) / (sd + 1e-9)
                flag = "  ← real stands out" if abs(z) > 2 else ""
                print(f"    {kk:18s} {m:8.4f} ± {sd:6.4f}   z(real)={z:+.2f}{flag}")

    os.makedirs(out_dir, exist_ok=True)
    metrics = ["intrinsic_dim", "silhouette", "lyapunov", "persistence_gap"]
    models = ["real"] + [n for n, _ in null_specs if n in results]
    pdf_path = os.path.join(out_dir, "V2_null_model_battery.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, axes = plt.subplots(1, 4, figsize=(17, 4))
        for ax, m in zip(axes, metrics):
            vals, errs = [], []
            for mod in models:
                if mod == "real":
                    vals.append(real[m]); errs.append(0)
                else:
                    mm, sd = results[mod][m]; vals.append(mm); errs.append(sd)
            colors = ["crimson"] + ["0.6"] * (len(models) - 1)
            ax.bar(models, vals, yerr=errs, color=colors)
            ax.set_title(m); ax.tick_params(axis="x", rotation=30)
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)
    print(f"\n  wrote {pdf_path}")

    csv_path = os.path.join(out_dir, "V2_null_model_battery.csv")
    with open(csv_path, "w") as f:
        f.write("model,metric,mean,sd\n")
        for m in metrics:
            f.write(f"real,{m},{real[m]:.6f},0\n")
        for mod in models[1:]:
            for m in metrics:
                mm, sd = results[mod][m]
                f.write(f"{mod},{m},{mm:.6f},{sd:.6f}\n")
    print(f"  wrote {csv_path}")
    return results


def analysis_v3_cluster_robustness(trajectories, out_dir):
    banner("ANALYSIS V3 · CLUSTER-COUNT & REDUCTION ROBUSTNESS  (Point 3)")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import silhouette_score
    from sklearn.random_projection import GaussianRandomProjection

    X_full = np.vstack(trajectories)
    MAX_PTS = 15000
    if X_full.shape[0] > MAX_PTS:
        sub = RNG.choice(X_full.shape[0], MAX_PTS, replace=False)
        X = X_full[sub]
        print(f"  subsampled {MAX_PTS} of {X_full.shape[0]} points for sweep")
    else:
        X = X_full

    reductions = {}
    for d in (2, 10):
        d_eff = min(d, X.shape[1], X.shape[0] - 1)
        reductions[f"PCA-{d_eff}"] = PCA(n_components=d_eff).fit_transform(X)
    try:
        import umap
        reductions["UMAP-2"] = umap.UMAP(n_components=2,
                                         random_state=0).fit_transform(X)
        print("  UMAP reduction computed")
    except Exception:
        d_eff = min(2, X.shape[1])
        reductions["RandProj-2"] = GaussianRandomProjection(
            n_components=d_eff, random_state=0).fit_transform(X)
        print("  UMAP unavailable → using random projection")

    print(f"  reductions: {list(reductions.keys())}")
    print(f"  k sweep:    {K_SWEEP}")

    table = {}
    for name, Z in reductions.items():
        print(f"  sweeping {name} ...", flush=True)
        sils, bics = [], []
        for k in K_SWEEP:
            print(f"    k={k}", flush=True)
            try:
                lab = KMeans(n_clusters=k, n_init=5,
                             random_state=0).fit_predict(Z)
                sils.append(silhouette_score(Z, lab)
                            if len(set(lab)) > 1 else np.nan)
            except Exception:
                sils.append(np.nan)
            try:
                gm = GaussianMixture(n_components=k, random_state=0).fit(Z)
                bics.append(gm.bic(Z))
            except Exception:
                bics.append(np.nan)
        table[name] = {"sil": sils, "bic": bics}
        best_sil_k = K_SWEEP[int(np.nanargmax(sils))]
        best_bic_k = K_SWEEP[int(np.nanargmin(bics))]
        print(f"    {name:14s}  best-k(silhouette)={best_sil_k}  "
              f"best-k(BIC)={best_bic_k}")

    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, "V3_cluster_robustness.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for name, d in table.items():
            axes[0].plot(K_SWEEP, d["sil"], marker="o", label=name)
            axes[1].plot(K_SWEEP, d["bic"], marker="s", label=name)
        axes[0].set_xlabel("k"); axes[0].set_ylabel("silhouette")
        axes[0].set_title("Cluster separation vs k"); axes[0].legend()
        axes[1].set_xlabel("k"); axes[1].set_ylabel("BIC (lower=better)")
        axes[1].set_title("GMM BIC vs k"); axes[1].legend()
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)
    print(f"\n  wrote {pdf_path}")

    csv_path = os.path.join(out_dir, "V3_cluster_robustness.csv")
    with open(csv_path, "w") as f:
        f.write("reduction,k,silhouette,bic\n")
        for name, d in table.items():
            for i, k in enumerate(K_SWEEP):
                f.write(f"{name},{k},{d['sil'][i]:.6f},{d['bic'][i]:.6f}\n")
    print(f"  wrote {csv_path}")
    return table


def main():
    pipe = _load_pipeline_module()
    cfg = pipe.CONFIG

    out_root = os.path.join(cfg["output_dir"], OUTPUT_SUBDIR)
    os.makedirs(out_root, exist_ok=True)

    model, dataset, device, _model_config = pipe.load_model_and_data(cfg)
    trajectories, patient_ids, token_data = \
        pipe.extract_per_encounter_embeddings(model, dataset, device, cfg)

    raw_dir = RAW_JSON_DIR
    if raw_dir is None:
        base = cfg.get("data_path_fallback")
        cand = os.path.join(base, "raw") if base else None
        if cand and os.path.isdir(cand):
            raw_dir = cand
    if raw_dir is None or not os.path.isdir(raw_dir):
        print("\n  ⚠ RAW_JSON_DIR not found. Set it at the top of this script "
              "to the folder with your patient JSON graphs. Skipping V1.")
        events = None
    else:
        events = parse_events_from_jsons(raw_dir)

    summary = {}

    if events is not None:
        summary["V1"] = analysis_v1_jump_event(
            trajectories, patient_ids, events, out_root)

    def _rebuild_untrained():
        """Freshly re-initialise the encoder weights and re-extract.

        IMPORTANT: we must NOT zero the 1-D params (biases, norm weights).
        Zeroing LayerNorm/BatchNorm gains collapses the encoder output to a
        constant (mu = 0), which is a dead network, not an untrained one.
        We reset via each module's own reset_parameters() where available,
        which yields a live-but-untrained encoder — the correct null.
        """
        import torch
        m2 = copy.deepcopy(model)

        def _reset(module):
            if hasattr(module, "reset_parameters"):
                try:
                    module.reset_parameters()
                except Exception:
                    pass
        m2.apply(_reset)

        for name, p in m2.named_parameters():
            if p.dim() == 1 and ("norm" in name.lower() or "bn" in name.lower()):
                with torch.no_grad():
                    if float(p.abs().sum()) == 0.0:
                        p.fill_(1.0)

        trs, _, _ = pipe.extract_per_encounter_embeddings(
            m2, dataset, device, cfg)
        allv = np.vstack(trs) if trs else np.zeros((1, 1))
        if float(np.abs(allv).sum()) == 0.0:
            print("  ⚠ untrained encoder still all-zero; reset_parameters may "
                  "not cover custom layers. Skipping this null.")
            return None
        return trs

    summary["V2"] = analysis_v2_null_models(
        trajectories, _rebuild_untrained, out_root)

    summary["V3"] = analysis_v3_cluster_robustness(trajectories, out_root)

    sp = os.path.join(out_root, "reviewer_response_summary.txt")
    with open(sp, "w") as f:
        f.write("REVIEWER-RESPONSE ANALYSES · SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        if "V1" in summary and summary["V1"]:
            v1 = summary["V1"]
            f.write("POINT 1 — Jump ↔ Event correspondence\n")
            f.write(f"  permutation p-value : {v1['p_value']:.4f}\n")
            f.write(f"  observed diff       : {v1['obs_diff']:+.4f}\n")
            f.write(f"  n large / small     : {v1['n_large']} / {v1['n_small']}\n")
            f.write("  top enriched procedures (code, n_large, n_small, OR):\n")
            for c, nl, ns, orr in v1["top_procedures"]:
                f.write(f"    {c}  {nl}  {ns}  {orr:.2f}\n")
            f.write("\n")
        f.write("POINT 2 — Null-model battery: see V2_*.csv/pdf\n")
        f.write("POINT 3 — Cluster robustness: see V3_*.csv/pdf\n")
    print(f"\n  wrote {sp}")
    banner("DONE")


if __name__ == "__main__":
    main()