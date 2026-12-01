import os
import sys
import json
import glob
import copy
import importlib.util
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


CONFIG = {
    "pipeline_file": "reviewer_response_validation_analysis.py",

    "output_dir": "jmir_table1_output",

    "expected_n_patients": 2997,
    "expected_total_encounter_states": 51702,

    "min_encounters": 3,
    "max_trajectory_length": 80,
    "max_patients": None,

    "named_regions": ["DE-NW", "DE-RP", "DE-NI", "DE-HE"],

    "include_procedures": True,
}


def resolve_file(fname):
    here = Path(__file__).resolve().parent
    candidates = [
        Path(fname),
        here / fname,
        Path.cwd() / fname,
        Path("src/analysis") / fname,
        Path("/mnt/data") / fname,
    ]
    for p in candidates:
        if p.is_file():
            return p.resolve()
    raise FileNotFoundError(
        f"Could not find {fname!r}. Put this script next to "
        f"reviewer_response_validation_analysis.py or set CONFIG['pipeline_file'] "
        f"to its absolute path."
    )


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean_numeric(series):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def fmt_n_pct(n, denom):
    pct = 100.0 * n / denom if denom else np.nan
    return f"{int(n):,} ({pct:.1f}%)"


def fmt_mean_sd(series):
    x = clean_numeric(series).dropna()
    if len(x) == 0:
        return "NA"
    return f"{x.mean():.1f} ± {x.std(ddof=1):.1f}"


def fmt_median_range(series):
    x = clean_numeric(series).dropna()
    if len(x) == 0:
        return "NA"
    return f"{x.median():.1f} ({x.min():.1f}, {x.max():.1f})"


def fmt_median_iqr(series, decimals=1):
    x = clean_numeric(series).dropna()
    if len(x) == 0:
        return "NA"
    q1 = x.quantile(0.25)
    med = x.median()
    q3 = x.quantile(0.75)
    if decimals == 0:
        return f"{med:.0f} ({q1:.0f}-{q3:.0f})"
    return f"{med:.{decimals}f} ({q1:.{decimals}f}-{q3:.{decimals}f})"


def normalize_sex(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Missing"
    s = str(value).strip()
    if not s or s.lower() in {"none", "nan", "na", "null", "unknown"}:
        return "Missing"

    low = s.lower()
    female = {"female", "f", "weiblich", "w"}
    male = {"male", "m", "männlich", "maennlich"}

    if low in female:
        return "Female"
    if low in male:
        return "Male"
    return s


def normalize_state(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "None"
    s = str(value).strip()
    if not s or s.lower() in {"none", "nan", "na", "null", "unknown"}:
        return "None"
    return s


def patient_date_range(obj, parse_date_maybe):
    dates = []
    for node in obj.get("nodes", []) if isinstance(obj, dict) else []:
        if not isinstance(node, dict):
            continue
        attrs = node.get("attributes", {}) or {}
        dt = parse_date_maybe(attrs.get("time"))
        if dt is not None:
            dates.append(dt)
    if not dates:
        return None, None
    return min(dates), max(dates)


def make_table_rows(df, study_start, study_end, named_regions, include_procedures):
    n = len(df)
    rows = []

    rows.append(("Total patients, n", f"{n:,}"))

    rows.append(("STUDY PERIOD", ""))
    if study_start is not None and study_end is not None:
        rows.append((
            "  Data collection period",
            f"{study_start.date().isoformat()} to {study_end.date().isoformat()}"
        ))
    else:
        rows.append(("  Data collection period", "NA"))

    rows.append(("DEMOGRAPHICS", ""))
    rows.append(("  Age, years", ""))
    rows.append(("    Mean ± SD", fmt_mean_sd(df["age"])))
    rows.append(("    Median (Range)", fmt_median_range(df["age"])))

    n_age_missing = int(clean_numeric(df["age"]).isna().sum())
    if n_age_missing:
        rows.append(("    Missing, n (%)", fmt_n_pct(n_age_missing, n)))

    rows.append(("  Sex, n (%)", ""))
    sex_counts = df["sex_normalized"].value_counts(dropna=False)
    for label in ["Female", "Male"]:
        if label in sex_counts:
            rows.append((f"    {label}", fmt_n_pct(int(sex_counts[label]), n)))
    other_sex = int(sum(
        count for label, count in sex_counts.items()
        if label not in {"Female", "Male", "Missing"}
    ))
    if other_sex:
        rows.append(("    Other", fmt_n_pct(other_sex, n)))
    missing_sex = int(sex_counts.get("Missing", 0))
    if missing_sex:
        rows.append(("    Missing", fmt_n_pct(missing_sex, n)))

    rows.append(("  Geographic region, n (%)", ""))
    state_counts = df["state_normalized"].value_counts(dropna=False)
    for region in named_regions:
        if region in state_counts:
            rows.append((f"    {region}", fmt_n_pct(int(state_counts[region]), n)))

    none_count = int(state_counts.get("None", 0))
    if none_count:
        rows.append(("    None", fmt_n_pct(none_count, n)))

    other_regions = int(sum(
        count for label, count in state_counts.items()
        if label not in set(named_regions) | {"None"}
    ))
    if other_regions:
        rows.append(("    Other", fmt_n_pct(other_regions, n)))

    rows.append(("CLINICAL DATA", ""))
    rows.append(("  Encounter resources per patient", ""))
    rows.append(("    Median (IQR)", fmt_median_iqr(df["n_encounter_nodes"], decimals=0)))

    rows.append(("  Analyzed encounter states per patient", ""))
    rows.append(("    Median (IQR)", fmt_median_iqr(df["n_analyzed_encounters"], decimals=0)))

    rows.append(("  Diagnoses per patient", ""))
    rows.append(("    Median (IQR)", fmt_median_iqr(df["n_condition_nodes"], decimals=0)))

    if include_procedures:
        rows.append(("  Procedures per patient", ""))
        rows.append(("    Median (IQR)", fmt_median_iqr(df["n_procedure_nodes"], decimals=0)))

    rows.append(("ANALYTIC COHORT DEFINITION", ""))
    rows.append(("  Minimum encounters required", f"≥{CONFIG['min_encounters']}"))
    rows.append((
        "  Maximum trajectory length analyzed",
        f"{CONFIG['max_trajectory_length']} encounters"
    ))

    return pd.DataFrame(rows, columns=["Characteristic", "Value"])


def main():
    pipeline_path = resolve_file(CONFIG["pipeline_file"])
    rrv = load_module(pipeline_path, "rrv_table1")

    print("=" * 82)
    print("  JMIR TABLE 1 · EXACT ANALYTIC COHORT")
    print("=" * 82)
    print(f"pipeline: {pipeline_path}")

    cfg = copy.deepcopy(rrv.CONFIG)
    cfg["max_patients"] = CONFIG["max_patients"]
    cfg["min_encounters"] = CONFIG["min_encounters"]
    cfg["max_trajectory_length"] = CONFIG["max_trajectory_length"]
    cfg = rrv.apply_active_model_to_config(cfg)

    model, dataset, device, model_config, data_path = rrv.load_model_and_data(cfg)
    trajectories, patient_ids, token_data, encounter_records, extraction_info = (
        rrv.extract_per_encounter_embeddings(model, dataset, device, cfg)
    )

    n_patients = len(patient_ids)
    total_states = int(sum(len(t) for t in trajectories))

    print("\nExact trajectory cohort:")
    print(f"  patients:               {n_patients}")
    print(f"  analyzed encounter states: {total_states}")

    exp_n = CONFIG["expected_n_patients"]
    exp_states = CONFIG["expected_total_encounter_states"]

    if exp_n is not None and n_patients != exp_n:
        raise RuntimeError(
            f"Cohort guardrail failed: got {n_patients} patients, expected {exp_n}. "
            "Do not use the resulting table until the pipeline/config mismatch is resolved."
        )
    if exp_states is not None and total_states != exp_states:
        raise RuntimeError(
            f"Encounter-state guardrail failed: got {total_states}, expected {exp_states}. "
            "Do not use the resulting table until the pipeline/config mismatch is resolved."
        )

    selected = {}
    for pid, traj in zip(patient_ids, trajectories):
        h = rrv.stable_hash(pid)
        if h in selected:
            raise RuntimeError(f"Duplicate selected patient hash: {h}")
        selected[h] = {
            "patient_id": pid,
            "n_analyzed_encounters": int(len(traj)),
        }

    raw_dir = os.path.join(data_path, "raw")
    paths = rrv.iter_raw_json_files(raw_dir, None)
    print(f"\nScanning raw JSONs: {raw_dir}")
    print(f"  files found: {len(paths)}")

    matched = {}
    unmatched_validator = 0

    for i, path in enumerate(paths, start=1):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)

        result = rrv.validate_patient_json_obj(
            obj,
            os.path.basename(path),
            cfg.get("setting_tokens", []),
        )
        if not isinstance(result, tuple) or len(result) != 4:
            unmatched_validator += 1
            continue

        row, errors, warnings_, counters = result
        if row is None:
            continue

        h = row["patient_hash"]
        if h not in selected:
            continue

        if h in matched:
            raise RuntimeError(
                f"More than one raw JSON matched selected patient hash {h}: "
                f"{matched[h]['source_file']} and {path}"
            )

        d0, d1 = patient_date_range(obj, rrv.parse_date_maybe)

        matched[h] = {
            "patient_hash": h,
            "source_file": os.path.basename(path),
            "age": row.get("age"),
            "sex_raw": row.get("sex"),
            "state_raw": row.get("state"),
            "sex_normalized": normalize_sex(row.get("sex")),
            "state_normalized": normalize_state(row.get("state")),
            "n_nodes": row.get("n_nodes"),
            "n_edges": row.get("n_edges"),
            "n_encounter_nodes": row.get("n_encounter_nodes"),
            "n_condition_nodes": row.get("n_condition_nodes"),
            "n_procedure_nodes": row.get("n_procedure_nodes"),
            "n_invalid_edges": row.get("n_invalid_edges"),
            "schema_error_count": row.get("schema_error_count"),
            "raw_first_date": d0.isoformat() if d0 is not None else None,
            "raw_last_date": d1.isoformat() if d1 is not None else None,
            "n_analyzed_encounters": selected[h]["n_analyzed_encounters"],
        }

        if i % 1000 == 0:
            print(f"  scanned {i}/{len(paths)}")

    missing_hashes = sorted(set(selected) - set(matched))
    if missing_hashes:
        preview = ", ".join(missing_hashes[:15])
        raise RuntimeError(
            f"Only matched {len(matched)}/{len(selected)} analytic patients back to raw JSONs. "
            f"First unmatched hashes: {preview}. "
            "This usually means patient_reference/id hashing differs between processed metadata "
            "and raw JSONs. Do not use partial demographics."
        )

    df = pd.DataFrame([matched[h] for h in sorted(matched)])

    for c in [
        "age", "n_nodes", "n_edges", "n_encounter_nodes",
        "n_condition_nodes", "n_procedure_nodes", "n_invalid_edges",
        "schema_error_count", "n_analyzed_encounters"
    ]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    all_starts = pd.to_datetime(df["raw_first_date"], errors="coerce")
    all_ends = pd.to_datetime(df["raw_last_date"], errors="coerce")
    study_start = all_starts.min()
    study_end = all_ends.max()
    study_start = None if pd.isna(study_start) else study_start.to_pydatetime()
    study_end = None if pd.isna(study_end) else study_end.to_pydatetime()

    table = make_table_rows(
        df,
        study_start,
        study_end,
        CONFIG["named_regions"],
        CONFIG["include_procedures"],
    )

    out_dir = Path(CONFIG["output_dir"])
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parent / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    per_patient_csv = out_dir / "table1_per_patient.csv"
    table_csv = out_dir / "table1_baseline_characteristics.csv"
    table_tsv = out_dir / "table1_baseline_characteristics.tsv"
    summary_json = out_dir / "table1_summary.json"
    diagnostics_txt = out_dir / "table1_diagnostics.txt"

    df.to_csv(per_patient_csv, index=False)
    table.to_csv(table_csv, index=False)
    table.to_csv(table_tsv, index=False, sep="\t")

    sex_raw_counts = Counter(df["sex_raw"].fillna("None").astype(str))
    state_raw_counts = Counter(df["state_raw"].fillna("None").astype(str))

    summary = {
        "pipeline_file": str(pipeline_path),
        "data_path": str(data_path),
        "n_analytic_patients": int(len(df)),
        "total_analyzed_encounter_states": int(df["n_analyzed_encounters"].sum()),
        "study_start": study_start.date().isoformat() if study_start else None,
        "study_end": study_end.date().isoformat() if study_end else None,
        "age_available_n": int(clean_numeric(df["age"]).notna().sum()),
        "age_missing_n": int(clean_numeric(df["age"]).isna().sum()),
        "sex_raw_counts": dict(sex_raw_counts),
        "state_raw_counts": dict(state_raw_counts),
        "encounter_resources_total_selected": int(df["n_encounter_nodes"].sum()),
        "condition_nodes_total_selected": int(df["n_condition_nodes"].sum()),
        "procedure_nodes_total_selected": int(df["n_procedure_nodes"].sum()),
        "invalid_edges_total_selected": int(df["n_invalid_edges"].sum()),
        "schema_error_patients_selected": int((df["schema_error_count"] > 0).sum()),
        "validator_nonstandard_returns": int(unmatched_validator),
        "table_rows": table.to_dict(orient="records"),
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    diagnostics = []
    diagnostics.append("JMIR TABLE 1 DIAGNOSTICS")
    diagnostics.append("=" * 72)
    diagnostics.append(f"Pipeline: {pipeline_path}")
    diagnostics.append(f"Raw data: {raw_dir}")
    diagnostics.append(f"Analytic patients: {len(df)}")
    diagnostics.append(f"Analyzed encounter states: {int(df['n_analyzed_encounters'].sum())}")
    diagnostics.append(f"Raw encounter resources in selected patients: {int(df['n_encounter_nodes'].sum())}")
    diagnostics.append(f"Condition nodes in selected patients: {int(df['n_condition_nodes'].sum())}")
    diagnostics.append(f"Procedure nodes in selected patients: {int(df['n_procedure_nodes'].sum())}")
    diagnostics.append(f"Study period: {summary['study_start']} to {summary['study_end']}")
    diagnostics.append(f"Age available/missing: {summary['age_available_n']} / {summary['age_missing_n']}")
    diagnostics.append(f"Raw sex values: {dict(sex_raw_counts)}")
    diagnostics.append(f"Raw state values: {dict(state_raw_counts)}")
    diagnostics.append(f"Patients with schema errors: {summary['schema_error_patients_selected']}")
    diagnostics.append(f"Invalid edges in selected patients: {summary['invalid_edges_total_selected']}")
    diagnostics.append("")
    diagnostics.append("IMPORTANT")
    diagnostics.append("- Demographics are computed only for patients that actually entered the trajectory analysis.")
    diagnostics.append("- 'Encounter resources' are raw JSON Encounter-node counts.")
    diagnostics.append("- 'Analyzed encounter states' are the exact post-selection/post-truncation counts used by the paper.")
    diagnostics.append("- If those two differ, do not silently substitute one for the other in the manuscript.")
    diagnostics.append("- This script does not infer or invent missing demographics.")

    diagnostics_txt.write_text("\n".join(diagnostics), encoding="utf-8")

    print("\n" + "=" * 82)
    print("TABLE 1")
    print("=" * 82)
    for _, r in table.iterrows():
        print(f"{r['Characteristic']:<44} {r['Value']}")

    print("\nSaved:")
    print(f"  {table_csv}")
    print(f"  {table_tsv}")
    print(f"  {per_patient_csv}")
    print(f"  {summary_json}")
    print(f"  {diagnostics_txt}")


if __name__ == "__main__":
    main()
