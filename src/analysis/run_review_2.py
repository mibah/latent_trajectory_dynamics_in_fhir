"""Code for the review (JMIR AI, review round 2)."""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_CANDIDATES = [HERE / "review_2" / "jmir_review2_analyses.py", HERE / "jmir_review2_analyses.py"]
MODULE = next((p for p in _CANDIDATES if p.is_file()), _CANDIDATES[0])

CONFIG = {
    "output_dir": str(MODULE.parent / "output_adults"),
    "cache_dir": str(MODULE.parent / "output" / "cache"),

    "exclude_minors": True,
    "min_age_years": 18,

    "run": {
        "R": True,
        "AW1": True,
        "AW2": True,
        "AW3": True,
        "AW4": True,
        "AW5": True,
        "AW6": True,
        "AW7": True,
        "AW8": True,
        "P": True,
        "P2": True,
        "PU": True,
        "C": True,
    },

    "component_feature_cache": None,

    "max_patients": None,

    "untrained_method": "reset_parameters",
    "untrained_seeds": [0, 1, 2, 3, 4],

    "n_boot": 1000,
    "n_boot_attribution_untrained": 200,
    "n_boot_attribution_models": 1000,
    "n_boot_attribution_subsets": 500,
    "n_boot_paired": 500,
    "n_within_shuffles": 200,
    "n_within_shuffles_lyapunov": 20,
    "n_perm_prototypes": 1000,

    "force_reextract": False,

    "source_override": {
        "spearman": "rrv/rrv",
        "attribution": "pipe/ctx",
        "density": "pipe/ctx",
        "class_change": "pipe/rr2",
        "matched": "pipe/ctx",
        "prototypes": "pipe/ctx",
        "enrichment": "rrv/rrv",
        "geometry": "pipe/rr1_core",
        "persistence": "rrv/pp",
        "direction": "rrv/consec_pp",
        "lyapunov": "rrv/oa_rosenstein",
    },
}


def main():
    spec = importlib.util.spec_from_file_location("jmir_review2_analyses", str(MODULE))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r2 = mod.main(CONFIG)
    out = Path(r2.cfg["output_dir"])
    print("\n" + "=" * 86)
    print(f"  done. summary:    {out / 'R2_summary.txt'}")
    print(f"        values:     {out / 'P_manuscript_values.csv'}")
    print(f"        results:    {out / 'R2_results.json'}")
    print(f"        provenance: {out / 'R2_provenance.json'}")
    if r2.errors:
        print(f"  blocks with errors: {list(r2.errors)}  (see R2_run_log.txt)")
    print("=" * 86)


if __name__ == "__main__":
    main()
