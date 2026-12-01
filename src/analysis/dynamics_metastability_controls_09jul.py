import os
import copy
import importlib.util
import warnings
from collections import defaultdict

import numpy as np

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(11)

PIPELINE_FILE = "dynamics_of_semantic_patient_networks_extended_ci.py"

K_REGIMES = 5
K_SWEEP = [3, 4, 5, 6, 8, 10]
N_UNTRAINED = 5
N_SHUFFLE_REPS = 20
PCA_DIM = 10
MAX_PTS_FIT = 20000
OUTPUT_SUBDIR = os.path.join("reviewer_response", "metastability")


def banner(t, c="="):
    print("\n" + c * 74 + f"\n{t}\n" + c * 74)


def _resolve(fname):
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (here, os.getcwd()):
        p = os.path.join(base, fname)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find {fname}")


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fit_regimes(trajectories, k, pca_dim=PCA_DIM):
    """
    Fit PCA + k-means on THIS embedding's own point cloud, then return the
    per-trajectory regime label sequences. Never reuse labels across encoders.
    """
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans

    X = np.vstack(trajectories)
    d = min(pca_dim, X.shape[1], X.shape[0] - 1)
    pca = PCA(n_components=d).fit(X)
    Z = pca.transform(X)

    if Z.shape[0] > MAX_PTS_FIT:
        sub = RNG.choice(Z.shape[0], MAX_PTS_FIT, replace=False)
        km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(Z[sub])
    else:
        km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(Z)

    seqs, off = [], 0
    for traj in trajectories:
        n = traj.shape[0]
        seqs.append(km.predict(Z[off:off + n]))
        off += n
    return seqs


def dwell_stats(label_seqs, k):
    """mean/median dwell, self-transition rate, transition entropy, n_runs."""
    dwells, n_self, n_trans = [], 0, 0
    trans_counts = np.zeros((k, k), dtype=float)

    for seq in label_seqs:
        if len(seq) < 2:
            continue
        run = 1
        for i in range(1, len(seq)):
            trans_counts[seq[i - 1], seq[i]] += 1
            n_trans += 1
            if seq[i] == seq[i - 1]:
                n_self += 1
                run += 1
            else:
                dwells.append(run)
                run = 1
        dwells.append(run)

    dwells = np.array(dwells) if dwells else np.array([0])
    P = trans_counts / max(trans_counts.sum(), 1)
    nz = P[P > 0]
    entropy = float(-(nz * np.log(nz)).sum())

    return {
        "mean_dwell": float(dwells.mean()),
        "median_dwell": float(np.median(dwells)),
        "self_transition_rate": float(n_self / max(n_trans, 1)),
        "transition_entropy": entropy,
        "n_runs": int(len(dwells)),
    }


def null_none(trajectories):
    return trajectories


def null_within_patient(trajectories):
    """Destroys temporal order, PRESERVES patient identity. The decisive null."""
    return [t[RNG.permutation(t.shape[0])] for t in trajectories]


def null_global(trajectories):
    """Destroys order AND identity. This is the null the original analysis used."""
    X = np.vstack(trajectories)
    perm = RNG.permutation(X.shape[0])
    Xs = X[perm]
    out, off = [], 0
    for t in trajectories:
        n = t.shape[0]
        out.append(Xs[off:off + n])
        off += n
    return out


NULLS = {
    "observed": null_none,
    "within_patient_shuffle": null_within_patient,
    "global_shuffle": null_global,
}


def make_untrained_trajectories(pipe, model, dataset, device, cfg):
    import torch
    m2 = copy.deepcopy(model)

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

    trs, _, _ = pipe.extract_per_encounter_embeddings(m2, dataset, device, cfg)
    allv = np.vstack(trs)
    if float(np.abs(allv).sum()) == 0.0:
        raise RuntimeError("untrained encoder collapsed to zeros")
    return trs


def analysis_m1(trained, untrained_list, out_dir):
    banner("M1 · DWELL / SELF-TRANSITION  ×  ENCODER  ×  NULL")
    rows = []

    def _run(enc_name, trajs, rep):
        for null_name, null_fn in NULLS.items():
            reps = 1 if null_name == "observed" else N_SHUFFLE_REPS
            acc = defaultdict(list)
            for _ in range(reps):
                trs = null_fn(trajs)
                seqs = fit_regimes(trs, K_REGIMES)
                st = dwell_stats(seqs, K_REGIMES)
                for kk, vv in st.items():
                    acc[kk].append(vv)
            row = {"encoder": enc_name, "rep": rep, "null": null_name}
            for kk, vv in acc.items():
                row[kk] = float(np.mean(vv))
                row[kk + "_sd"] = float(np.std(vv))
            rows.append(row)
            print(f"  {enc_name:12s} rep{rep} {null_name:24s} "
                  f"dwell={row['mean_dwell']:.3f}  "
                  f"self={row['self_transition_rate']:.3f}", flush=True)

    _run("trained", trained, 0)
    for i, ut in enumerate(untrained_list):
        _run("untrained", ut, i)

    def _get(enc, null, metric):
        vals = [r[metric] for r in rows
                if r["encoder"] == enc and r["null"] == null]
        return float(np.mean(vals)), float(np.std(vals))

    banner("VERDICT", "-")
    t_obs, _ = _get("trained", "observed", "mean_dwell")
    t_wp, t_wp_sd = _get("trained", "within_patient_shuffle", "mean_dwell")
    t_gl, t_gl_sd = _get("trained", "global_shuffle", "mean_dwell")
    u_obs, u_obs_sd = _get("untrained", "observed", "mean_dwell")
    u_wp, _ = _get("untrained", "within_patient_shuffle", "mean_dwell")

    print(f"  trained   observed dwell      : {t_obs:.3f}")
    print(f"  trained   within-patient null : {t_wp:.3f} ± {t_wp_sd:.3f}")
    print(f"  trained   global null         : {t_gl:.3f} ± {t_gl_sd:.3f}")
    print(f"  untrained observed dwell      : {u_obs:.3f} ± {u_obs_sd:.3f}")
    print(f"  untrained within-patient null : {u_wp:.3f}")

    z_wp = (t_obs - t_wp) / (t_wp_sd + 1e-9)
    z_gl = (t_obs - t_gl) / (t_gl_sd + 1e-9)
    z_vs_untrained = (t_obs - u_obs) / (u_obs_sd + 1e-9)

    print(f"\n  z(observed vs within-patient null) = {z_wp:+.2f}")
    print(f"  z(observed vs global null)         = {z_gl:+.2f}")
    print(f"  z(trained vs untrained, observed)  = {z_vs_untrained:+.2f}")

    print("\n  reading:")
    if z_gl > 2 and z_wp <= 2:
        print("    ✗ dwell beats the GLOBAL null only → the effect is PATIENT")
        print("      IDENTITY, not temporal regime structure. The metastability")
        print("      claim is NOT supported by this statistic.")
    elif z_wp > 2 and z_vs_untrained <= 2:
        print("    ~ dwell beats the within-patient null, but the UNTRAINED")
        print("      encoder shows the same → temporal regime occupancy is an")
        print("      architecture prior, not learned.")
    elif z_wp > 2 and z_vs_untrained > 2:
        print("    ✓ dwell beats the within-patient null AND exceeds the")
        print("      untrained encoder → genuinely LEARNED temporal regime")
        print("      structure. The metastability claim survives.")
    else:
        print("    ✗ dwell does not clearly exceed its nulls.")

    os.makedirs(out_dir, exist_ok=True)
    csv = os.path.join(out_dir, "M1_dwell_by_encoder_and_null.csv")
    keys = ["encoder", "rep", "null", "mean_dwell", "mean_dwell_sd",
            "median_dwell", "self_transition_rate", "self_transition_rate_sd",
            "transition_entropy", "n_runs"]
    with open(csv, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    print(f"\n  wrote {csv}")
    return rows, {"z_within": float(z_wp), "z_global": float(z_gl),
                  "z_vs_untrained": float(z_vs_untrained),
                  "trained_observed": t_obs, "untrained_observed": u_obs}


def analysis_m2_k_robustness(trained, untrained_list, out_dir):
    banner("M2 · IS THE DWELL EFFECT STABLE ACROSS k?")
    rows = []
    for k in K_SWEEP:
        seqs_t = fit_regimes(trained, k)
        st_t = dwell_stats(seqs_t, k)

        wp = []
        for _ in range(max(5, N_SHUFFLE_REPS // 2)):
            seqs = fit_regimes(null_within_patient(trained), k)
            wp.append(dwell_stats(seqs, k)["mean_dwell"])
        wp_m, wp_sd = float(np.mean(wp)), float(np.std(wp))

        ut = []
        for u in untrained_list:
            ut.append(dwell_stats(fit_regimes(u, k), k)["mean_dwell"])
        ut_m, ut_sd = float(np.mean(ut)), float(np.std(ut))

        z_wp = (st_t["mean_dwell"] - wp_m) / (wp_sd + 1e-9)
        z_ut = (st_t["mean_dwell"] - ut_m) / (ut_sd + 1e-9)
        rows.append((k, st_t["mean_dwell"], wp_m, wp_sd, ut_m, ut_sd, z_wp, z_ut))
        print(f"  k={k:2d}  trained={st_t['mean_dwell']:.3f}  "
              f"within-null={wp_m:.3f}±{wp_sd:.3f} (z={z_wp:+.1f})  "
              f"untrained={ut_m:.3f}±{ut_sd:.3f} (z={z_ut:+.1f})", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    csv = os.path.join(out_dir, "M2_dwell_k_robustness.csv")
    with open(csv, "w") as f:
        f.write("k,trained_dwell,within_null_mean,within_null_sd,"
                "untrained_mean,untrained_sd,z_within,z_untrained\n")
        for r in rows:
            f.write(",".join(f"{x:.5f}" if isinstance(x, float) else str(x)
                             for x in r) + "\n")
    print(f"\n  wrote {csv}")
    return rows


def make_plot(m1_rows, m2_rows, out_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    def _agg(enc, null, metric):
        v = [r[metric] for r in m1_rows if r["encoder"] == enc and r["null"] == null]
        return float(np.mean(v)), float(np.std(v))

    pdf = os.path.join(out_dir, "M_metastability_controls.pdf")
    with PdfPages(pdf) as pp:
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))

        nulls = list(NULLS.keys())
        w = 0.35
        xs = np.arange(len(nulls))
        for i, enc in enumerate(["trained", "untrained"]):
            means = [_agg(enc, n, "mean_dwell")[0] for n in nulls]
            sds = [_agg(enc, n, "mean_dwell")[1] for n in nulls]
            ax[0].bar(xs + i * w, means, w, yerr=sds,
                      label=enc, color=["crimson", "0.6"][i])
        ax[0].set_xticks(xs + w / 2)
        ax[0].set_xticklabels(nulls, rotation=20, fontsize=8)
        ax[0].set_ylabel("mean dwell"); ax[0].legend()
        ax[0].set_title("Dwell: encoder × null")

        for i, enc in enumerate(["trained", "untrained"]):
            means = [_agg(enc, n, "self_transition_rate")[0] for n in nulls]
            sds = [_agg(enc, n, "self_transition_rate")[1] for n in nulls]
            ax[1].bar(xs + i * w, means, w, yerr=sds,
                      label=enc, color=["crimson", "0.6"][i])
        ax[1].set_xticks(xs + w / 2)
        ax[1].set_xticklabels(nulls, rotation=20, fontsize=8)
        ax[1].set_ylabel("self-transition rate"); ax[1].legend()
        ax[1].set_title("Self-transition: encoder × null")

        ks = [r[0] for r in m2_rows]
        ax[2].plot(ks, [r[6] for r in m2_rows], "-o", label="z vs within-null")
        ax[2].plot(ks, [r[7] for r in m2_rows], "-s", label="z vs untrained")
        ax[2].axhline(2, ls="--", c="k", lw=1)
        ax[2].axhline(-2, ls="--", c="k", lw=1)
        ax[2].set_xlabel("k"); ax[2].set_ylabel("z")
        ax[2].set_title("Dwell effect vs k"); ax[2].legend()

        plt.tight_layout(); pp.savefig(fig); plt.close(fig)
    print(f"  wrote {pdf}")


def main():
    pipe = _load_module(_resolve(PIPELINE_FILE), "pipeline")
    cfg = pipe.CONFIG
    out_dir = os.path.join(cfg["output_dir"], OUTPUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    model, dataset, device, _ = pipe.load_model_and_data(cfg)
    trained, _, _ = pipe.extract_per_encounter_embeddings(
        model, dataset, device, cfg)
    print(f"\n  trained trajectories: {len(trained)}")

    banner("Building untrained encoders")
    untrained_list = []
    for i in range(N_UNTRAINED):
        untrained_list.append(
            make_untrained_trajectories(pipe, model, dataset, device, cfg))
        print(f"  untrained encoder {i+1}/{N_UNTRAINED} ready", flush=True)

    m1_rows, verdict = analysis_m1(trained, untrained_list, out_dir)
    m2_rows = analysis_m2_k_robustness(trained, untrained_list, out_dir)
    make_plot(m1_rows, m2_rows, out_dir)

    sp = os.path.join(out_dir, "metastability_summary.txt")
    with open(sp, "w") as f:
        f.write("METASTABILITY CONTROLS — SUMMARY\n" + "=" * 45 + "\n\n")
        f.write("Question: does the dwell/self-transition result support\n")
        f.write("*learned* metastability, or is it patient identity / an\n")
        f.write("architecture prior?\n\n")
        f.write(f"trained observed dwell    : {verdict['trained_observed']:.4f}\n")
        f.write(f"untrained observed dwell  : {verdict['untrained_observed']:.4f}\n")
        f.write(f"z vs within-patient null  : {verdict['z_within']:+.3f}\n")
        f.write(f"z vs global null          : {verdict['z_global']:+.3f}\n")
        f.write(f"z trained vs untrained    : {verdict['z_vs_untrained']:+.3f}\n\n")
        f.write("Decision rule:\n")
        f.write("  beats global only              -> patient identity\n")
        f.write("  beats within-null, not untrained -> architecture prior\n")
        f.write("  beats within-null AND untrained  -> learned metastability\n")
    print(f"  wrote {sp}")
    banner("DONE")


if __name__ == "__main__":
    main()
