import os
import sys
import json
import glob
import copy
import importlib.util
import warnings
from collections import defaultdict, Counter

import numpy as np

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(7)

FIRST_SCRIPT = "reviewer_response_analyses.py"
PIPELINE_FILE = "dynamics_of_semantic_patient_networks_extended_ci.py"
RAW_JSON_DIR = None

MAX_LAG = 8
LARGE_JUMP_PCTILE = 90
SMALL_JUMP_PCTILE = 50
N_SHUFFLE = 200
N_BOOT = 1000
N_UNTRAINED_REPS = 10
OUTPUT_SUBDIR = os.path.join("reviewer_response", "supporting")


def banner(t, c="="):
    print("\n" + c * 74 + f"\n{t}\n" + c * 74)


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _resolve(fname):
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (here, os.getcwd()):
        p = os.path.join(base, fname)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find {fname}")


def _sorted_encounters(enc_dict):
    return sorted(enc_dict.keys(), key=lambda k: enc_dict[k]["time"])


def build_aligned_records(trajectories, patient_ids, events_by_patient):
    """
    Returns a list of per-step records with everything W1-W3 need:
        dict(pid, step, jump, z_before, z_after,
             prev_class, tgt_class, class_change(bool),
             n_proc, n_diag)
    plus the global large/small thresholds.
    """
    recs = []
    for traj, pid in zip(trajectories, patient_ids):
        enc_dict = events_by_patient.get(str(pid))
        if enc_dict is None:
            continue
        order = _sorted_encounters(enc_dict)
        T = min(len(traj), len(order))
        if T < 3:
            continue
        dz = np.diff(traj[:T], axis=0)
        mags = np.linalg.norm(dz, axis=1)
        for s in range(len(mags)):
            prev_e, tgt_e = order[s], order[s + 1]
            pc = enc_dict[prev_e]["enc_code"]
            tc = enc_dict[tgt_e]["enc_code"]
            recs.append({
                "pid": pid, "step": s, "jump": float(mags[s]),
                "z_before": traj[s], "z_after": traj[s + 1],
                "prev_class": pc, "tgt_class": tc,
                "class_change": (pc != tc),
                "n_proc": len(enc_dict[tgt_e]["procedures"]),
                "n_diag": len(enc_dict[tgt_e]["diagnoses"]),
            })
    mags = np.array([r["jump"] for r in recs])
    q_large = np.percentile(mags, LARGE_JUMP_PCTILE)
    q_small = np.percentile(mags, SMALL_JUMP_PCTILE)
    return recs, q_large, q_small


def analysis_w1_persistence(trajectories, out_dir):
    """
    Clean, rebuttal-ready version of the surviving persistence result.
    Reports, per lag, the mean future displacement after large vs small jumps,
    with bootstrap CIs, plus a per-patient time-shuffle null band. Also gives a
    single headline effect size: normalised persistence gap at lag=MAX_LAG.
    """
    banner("W1 · JUMP PERSISTENCE — EFFECT SIZE (surviving claim)")
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    def _curves(trajs):
        big, small = [], []
        for traj in trajs:
            if traj.shape[0] < MAX_LAG + 2:
                continue
            steps = np.linalg.norm(np.diff(traj, axis=0), axis=1)
            q90 = np.percentile(steps, 90); med = np.percentile(steps, 50)
            for t in range(len(steps) - MAX_LAG):
                fut = [np.linalg.norm(traj[t + lag] - traj[t])
                       for lag in range(1, MAX_LAG + 1)]
                if steps[t] >= q90:
                    big.append(fut)
                elif steps[t] <= med:
                    small.append(fut)
        return np.array(big), np.array(small)

    big, small = _curves(trajectories)
    mean_big, mean_small = big.mean(0), small.mean(0)
    print(f"  large-jump curves: {big.shape[0]}   small: {small.shape[0]}")

    def _boot(curves):
        n = curves.shape[0]
        idx = RNG.integers(0, n, size=(N_BOOT, n))
        bm = curves[idx].mean(1)
        return np.percentile(bm, 2.5, 0), np.percentile(bm, 97.5, 0)
    big_lo, big_hi = _boot(big)
    small_lo, small_hi = _boot(small)

    gaps_shuf = []
    for _ in range(N_SHUFFLE):
        shuf = [t[RNG.permutation(t.shape[0])] for t in trajectories]
        b, s = _curves(shuf)
        if b.shape[0] and s.shape[0]:
            gaps_shuf.append(b.mean(0) - s.mean(0))
    gaps_shuf = np.array(gaps_shuf)
    real_gap = mean_big - mean_small
    shuf_lo = np.percentile(gaps_shuf, 2.5, 0)
    shuf_hi = np.percentile(gaps_shuf, 97.5, 0)

    pooled_sd = np.sqrt((big[:, -1].var() + small[:, -1].var()) / 2)
    cohens_d = real_gap[-1] / (pooled_sd + 1e-9)
    print(f"\n  persistence gap at lag={MAX_LAG}: {real_gap[-1]:+.3f}")
    print(f"  shuffle 95% CI at that lag:    [{shuf_lo[-1]:+.3f}, {shuf_hi[-1]:+.3f}]")
    print(f"  standardized effect (Cohen d): {cohens_d:+.3f}")
    outside = real_gap[-1] > shuf_hi[-1]
    print(f"  → real gap {'OUTSIDE' if outside else 'inside'} shuffle null "
          f"= persistence is {'temporal ✓' if outside else 'not distinguishable'}")

    os.makedirs(out_dir, exist_ok=True)
    xs = np.arange(1, MAX_LAG + 1)
    pdf = os.path.join(out_dir, "W1_persistence_effectsize.pdf")
    with PdfPages(pdf) as pp:
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        ax[0].plot(xs, mean_big, "-o", color="crimson", label="large jumps")
        ax[0].fill_between(xs, big_lo, big_hi, color="crimson", alpha=0.2)
        ax[0].plot(xs, mean_small, "-o", color="steelblue", label="small jumps")
        ax[0].fill_between(xs, small_lo, small_hi, color="steelblue", alpha=0.2)
        ax[0].set_xlabel("lag (encounters)"); ax[0].set_ylabel("dist from pre-jump state")
        ax[0].set_title("Persistence of large vs small jumps (95% boot CI)")
        ax[0].legend()
        ax[1].plot(xs, real_gap, "-o", color="black", label="real gap")
        ax[1].fill_between(xs, shuf_lo, shuf_hi, color="0.7", alpha=0.6,
                           label="time-shuffle null 95%")
        ax[1].set_xlabel("lag (encounters)"); ax[1].set_ylabel("gap (large − small)")
        ax[1].set_title("Real persistence gap vs shuffled null")
        ax[1].legend()
        plt.tight_layout(); pp.savefig(fig); plt.close(fig)
    print(f"  wrote {pdf}")

    csv = os.path.join(out_dir, "W1_persistence_effectsize.csv")
    with open(csv, "w") as f:
        f.write("lag,mean_big,mean_small,real_gap,shuf_lo,shuf_hi\n")
        for i, lag in enumerate(xs):
            f.write(f"{lag},{mean_big[i]:.5f},{mean_small[i]:.5f},"
                    f"{real_gap[i]:.5f},{shuf_lo[i]:.5f},{shuf_hi[i]:.5f}\n")
    print(f"  wrote {csv}")
    return {"cohens_d": float(cohens_d), "gap_final": float(real_gap[-1]),
            "outside_null": bool(outside)}


def analysis_w2_directional(trajectories, out_dir):
    """
    Sharper temporal claim: after a LARGE jump, subsequent motion continues in
    the SAME direction (the state does not snap back). We measure the cosine
    between the jump vector and the net displacement over the next MAX_LAG
    steps, for large vs small jumps, against a time-shuffle null.

    A positive directional persistence that beats the shuffle null is strong,
    training-dependent temporal structure — exactly the surviving claim.
    """
    banner("W2 · DIRECTIONAL PERSISTENCE OF JUMPS (surviving claim, sharpened)")
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    def _cosines(trajs):
        big, small = [], []
        for traj in trajs:
            if traj.shape[0] < MAX_LAG + 2:
                continue
            dz = np.diff(traj, axis=0)
            steps = np.linalg.norm(dz, axis=1)
            q90 = np.percentile(steps, 90); med = np.percentile(steps, 50)
            for t in range(len(steps) - MAX_LAG):
                jump_vec = dz[t]
                net = traj[t + 1 + MAX_LAG - 1] - traj[t + 1]
                denom = (np.linalg.norm(jump_vec) * np.linalg.norm(net))
                if denom < 1e-9:
                    continue
                cos = float(np.dot(jump_vec, net) / denom)
                if steps[t] >= q90:
                    big.append(cos)
                elif steps[t] <= med:
                    small.append(cos)
        return np.array(big), np.array(small)

    big, small = _cosines(trajectories)
    print(f"  large-jump cosines: {len(big)}   small: {len(small)}")
    print(f"  mean cos (large):   {big.mean():+.4f}")
    print(f"  mean cos (small):   {small.mean():+.4f}")

    null_means = []
    for _ in range(N_SHUFFLE):
        shuf = [t[RNG.permutation(t.shape[0])] for t in trajectories]
        b, _ = _cosines(shuf)
        if len(b):
            null_means.append(b.mean())
    null_means = np.array(null_means)
    p = (np.sum(np.abs(null_means - null_means.mean()) >=
                abs(big.mean() - null_means.mean())) + 1) / (len(null_means) + 1)
    print(f"  shuffle null mean:  {null_means.mean():+.4f} "
          f"[{np.percentile(null_means,2.5):+.4f}, {np.percentile(null_means,97.5):+.4f}]")
    print(f"  permutation p:      {p:.4f}")
    if big.mean() > np.percentile(null_means, 97.5):
        print("  → post-jump motion continues in the jump direction "
              "beyond chance: directed, non-reverting transitions ✓")

    os.makedirs(out_dir, exist_ok=True)
    pdf = os.path.join(out_dir, "W2_directional_drift.pdf")
    with PdfPages(pdf) as pp:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(null_means, bins=40, color="0.75", label="shuffle null (large)")
        ax.axvline(big.mean(), color="crimson", lw=2,
                   label=f"real large (p={p:.3f})")
        ax.axvline(small.mean(), color="steelblue", lw=2, ls="--",
                   label="real small")
        ax.set_xlabel("mean cosine(jump, post-jump net motion)")
        ax.set_ylabel("count"); ax.set_title("Directional persistence of large jumps")
        ax.legend(); plt.tight_layout(); pp.savefig(fig); plt.close(fig)
    print(f"  wrote {pdf}")

    csv = os.path.join(out_dir, "W2_directional_drift.csv")
    with open(csv, "w") as f:
        f.write("quantity,value\n")
        f.write(f"mean_cos_large,{big.mean():.5f}\n")
        f.write(f"mean_cos_small,{small.mean():.5f}\n")
        f.write(f"null_mean,{null_means.mean():.5f}\n")
        f.write(f"p_value,{p:.5f}\n")
    print(f"  wrote {csv}")
    return {"cos_large": float(big.mean()), "cos_small": float(small.mean()),
            "p_value": float(p)}


def analysis_w3_context(records, q_large, q_small, out_dir):
    """
    The refined, data-supported 'event-driven' result. Tests whether LARGE jumps
    are enriched for FHIR encounter-CLASS transitions (AMB<->IMP<->EMER ...)
    relative to small jumps, via a 2x2 contingency chi-square + odds ratio, and
    breaks it down by which specific class transitions dominate.
    """
    banner("W3 · CARE-CONTEXT TRANSITION ENRICHMENT (refined event-driven claim)")
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    try:
        from scipy.stats import chi2_contingency, fisher_exact
        have_scipy = True
    except Exception:
        have_scipy = False

    large = [r for r in records if r["jump"] >= q_large]
    small = [r for r in records if r["jump"] <= q_small]
    print(f"  large jumps: {len(large)}   small jumps: {len(small)}")

    a = sum(r["class_change"] for r in large)
    b = len(large) - a
    c = sum(r["class_change"] for r in small)
    d = len(small) - c
    print(f"\n  2x2 (class-change vs jump size):")
    print(f"                 change   no-change")
    print(f"    large jump   {a:6d}   {b:8d}")
    print(f"    small jump   {c:6d}   {d:8d}")

    p_change_large = a / max(len(large), 1)
    p_change_small = c / max(len(small), 1)
    odds = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    print(f"\n  P(class change | large jump): {p_change_large:.3f}")
    print(f"  P(class change | small jump): {p_change_small:.3f}")
    print(f"  odds ratio:                   {odds:.3f}")
    if have_scipy:
        chi2, pval, _, _ = chi2_contingency([[a, b], [c, d]])
        print(f"  chi-square:                   {chi2:.2f}   p={pval:.2e}")
    else:
        pval = None
        print("  (scipy unavailable — chi-square skipped; rates/odds still valid)")

    trans_large = Counter(f"{r['prev_class']}→{r['tgt_class']}"
                          for r in large if r["class_change"])
    trans_small = Counter(f"{r['prev_class']}→{r['tgt_class']}"
                          for r in small if r["class_change"])
    print("\n  top class transitions among LARGE-jump changes "
          "(transition, n_large, n_small, enrichment):")
    rows = []
    for tr, nl in trans_large.most_common(12):
        ns = trans_small.get(tr, 0)
        rate_l = nl / max(len(large), 1)
        rate_s = ns / max(len(small), 1)
        enr = (rate_l + 1e-6) / (rate_s + 1e-6)
        rows.append((tr, nl, ns, enr))
        print(f"    {tr:14s}  {nl:5d}  {ns:5d}   enr={enr:5.2f}")

    os.makedirs(out_dir, exist_ok=True)
    pdf = os.path.join(out_dir, "W3_context_transition_enrichment.pdf")
    with PdfPages(pdf) as pp:
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        ax[0].bar(["large jump", "small jump"],
                  [p_change_large, p_change_small],
                  color=["crimson", "steelblue"])
        ax[0].set_ylabel("P(encounter-class change)")
        ttl = "Care-context change by jump size"
        if pval is not None:
            ttl += f"\n(OR={odds:.2f}, p={pval:.1e})"
        ax[0].set_title(ttl)
        top = rows[:10][::-1]
        ax[1].barh([t for t, *_ in top], [e for *_, e in top], color="teal")
        ax[1].set_xlabel("enrichment (large vs small)")
        ax[1].set_title("Dominant class transitions in large jumps")
        plt.tight_layout(); pp.savefig(fig); plt.close(fig)
    print(f"  wrote {pdf}")

    csv = os.path.join(out_dir, "W3_context_transition_enrichment.csv")
    with open(csv, "w") as f:
        f.write("transition,n_large,n_small,enrichment\n")
        for tr, nl, ns, enr in rows:
            f.write(f"{tr},{nl},{ns},{enr:.4f}\n")
        f.write(f"#P_change_large,{p_change_large:.5f}\n")
        f.write(f"#P_change_small,{p_change_small:.5f}\n")
        f.write(f"#odds_ratio,{odds:.5f}\n")
        if pval is not None:
            f.write(f"#chi2_p,{pval:.3e}\n")
    print(f"  wrote {csv}")
    return {"p_change_large": p_change_large, "p_change_small": p_change_small,
            "odds": float(odds), "chi2_p": (float(pval) if pval else None),
            "top_transitions": rows[:10]}


def analysis_w4_geometry_prior(real_stats, untrained_reps, shuffled_reps, out_dir):
    """
    States the negative result cleanly: intrinsic dim + cluster separation are
    NOT training-dependent (present in untrained + shuffled), whereas persistence
    IS. Turns the V2 finding into an explicit, quantified paper claim so the
    contribution is 'controlled', not overclaimed.
    """
    banner("W4 · GEOMETRY IS A PRIOR, DYNAMICS ARE LEARNED (honest requalification)")
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    metrics = ["intrinsic_dim", "silhouette", "lyapunov", "persistence_gap"]
    verdict = {}
    print(f"  {'metric':18s}{'real':>8s}{'untrained':>18s}{'shuffled':>18s}"
          f"   verdict")
    for m in metrics:
        r = real_stats[m]
        um, usd = untrained_reps[m]
        sm, ssd = shuffled_reps[m]
        z_un = (r - um) / (usd + 1e-9)
        z_sh = (r - sm) / (ssd + 1e-9)
        learned = (abs(z_un) > 2) and (abs(z_sh) > 2)
        verdict[m] = "LEARNED" if learned else "prior/artifact"
        print(f"  {m:18s}{r:8.3f}{um:9.3f}±{usd:5.3f}{sm:9.3f}±{ssd:5.3f}"
              f"   {verdict[m]}  (z_un={z_un:+.1f}, z_sh={z_sh:+.1f})")

    os.makedirs(out_dir, exist_ok=True)
    pdf = os.path.join(out_dir, "W4_geometry_is_prior.pdf")
    with PdfPages(pdf) as pp:
        fig, axes = plt.subplots(1, 4, figsize=(17, 4))
        for ax, m in zip(axes, metrics):
            r = real_stats[m]
            um, usd = untrained_reps[m]; sm, ssd = shuffled_reps[m]
            ax.bar(["real", "untrained", "shuffled"], [r, um, sm],
                   yerr=[0, usd, ssd],
                   color=["crimson", "0.6", "0.4"])
            ax.set_title(f"{m}\n[{verdict[m]}]")
            ax.tick_params(axis="x", rotation=20)
        plt.tight_layout(); pp.savefig(fig); plt.close(fig)
    print(f"  wrote {pdf}")

    csv = os.path.join(out_dir, "W4_geometry_is_prior.csv")
    with open(csv, "w") as f:
        f.write("metric,real,untrained_mean,untrained_sd,"
                "shuffled_mean,shuffled_sd,verdict\n")
        for m in metrics:
            um, usd = untrained_reps[m]; sm, ssd = shuffled_reps[m]
            f.write(f"{m},{real_stats[m]:.5f},{um:.5f},{usd:.5f},"
                    f"{sm:.5f},{ssd:.5f},{verdict[m]}\n")
    print(f"  wrote {csv}")
    return verdict


def main():
    pipe = _load_module(_resolve(PIPELINE_FILE), "pipeline")
    first = _load_module(_resolve(FIRST_SCRIPT), "firstscript")
    cfg = pipe.CONFIG
    out_root = os.path.join(cfg["output_dir"], OUTPUT_SUBDIR)
    os.makedirs(out_root, exist_ok=True)

    model, dataset, device, _ = pipe.load_model_and_data(cfg)
    trajectories, patient_ids, _ = pipe.extract_per_encounter_embeddings(
        model, dataset, device, cfg)

    raw_dir = RAW_JSON_DIR or os.path.join(cfg["data_path_fallback"], "raw")
    events = first.parse_events_from_jsons(raw_dir)
    records, q_large, q_small = build_aligned_records(
        trajectories, patient_ids, events)
    print(f"\n  aligned step-records: {len(records)}  "
          f"(q_large={q_large:.3f}, q_small={q_small:.3f})")

    summary = {}
    summary["W1"] = analysis_w1_persistence(trajectories, out_root)
    summary["W2"] = analysis_w2_directional(trajectories, out_root)
    summary["W3"] = analysis_w3_context(records, q_large, q_small, out_root)

    banner("Collecting null-model stats for W4 (more reps → stable sd)")
    real_stats = first._core_geometry_stats(trajectories)

    def _reset_model():
        import torch
        m2 = copy.deepcopy(model)
        def _r(mod):
            if hasattr(mod, "reset_parameters"):
                try: mod.reset_parameters()
                except Exception: pass
        m2.apply(_r)
        for name, p in m2.named_parameters():
            if p.dim() == 1 and ("norm" in name.lower() or "bn" in name.lower()):
                import torch
                with torch.no_grad():
                    if float(p.abs().sum()) == 0.0:
                        p.fill_(1.0)
        trs, _, _ = pipe.extract_per_encounter_embeddings(m2, dataset, device, cfg)
        return trs

    keys = ["intrinsic_dim", "silhouette", "lyapunov", "persistence_gap"]
    unt = defaultdict(list); shf = defaultdict(list)
    for i in range(N_UNTRAINED_REPS):
        s = first._core_geometry_stats(_reset_model())
        for k in keys: unt[k].append(s[k])
        sh = [t[RNG.permutation(t.shape[0])] for t in trajectories]
        s2 = first._core_geometry_stats(sh)
        for k in keys: shf[k].append(s2[k])
        print(f"  rep {i+1}/{N_UNTRAINED_REPS} done", flush=True)

    untrained_reps = {k: (float(np.mean(unt[k])), float(np.std(unt[k]))) for k in keys}
    shuffled_reps = {k: (float(np.mean(shf[k])), float(np.std(shf[k]))) for k in keys}
    summary["W4"] = analysis_w4_geometry_prior(
        real_stats, untrained_reps, shuffled_reps, out_root)

    sp = os.path.join(out_root, "supporting_summary.txt")
    with open(sp, "w") as f:
        f.write("SUPPORTING & REQUALIFYING ANALYSES — SUMMARY\n" + "=" * 52 + "\n\n")
        f.write("SURVIVING CLAIMS (supported):\n")
        f.write(f"  W1 persistence Cohen d = {summary['W1']['cohens_d']:+.3f}, "
                f"outside shuffle null = {summary['W1']['outside_null']}\n")
        f.write(f"  W2 directional cos large = {summary['W2']['cos_large']:+.3f} "
                f"vs small {summary['W2']['cos_small']:+.3f}, "
                f"p = {summary['W2']['p_value']:.4f}\n\n")
        f.write("REFINED EVENT-DRIVEN CLAIM:\n")
        w3 = summary["W3"]
        f.write(f"  W3 P(class change|large)={w3['p_change_large']:.3f} vs "
                f"P(small)={w3['p_change_small']:.3f}, OR={w3['odds']:.2f}")
        if w3["chi2_p"] is not None:
            f.write(f", chi2 p={w3['chi2_p']:.2e}")
        f.write("\n  top transitions: "
                + ", ".join(f"{t}({nl})" for t, nl, ns, e in w3["top_transitions"][:5])
                + "\n\n")
        f.write("HONEST REQUALIFICATION:\n")
        for m, v in summary["W4"].items():
            f.write(f"  {m}: {v}\n")
    print(f"\n  wrote {sp}")
    banner("DONE")


if __name__ == "__main__":
    main()