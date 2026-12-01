import os
import argparse
import json
import requests
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
from tqdm import tqdm


SKIP_TYPES = {'Encounter', 'End', 'None'}



def ask_ollama(prompt, ollama_url="http://localhost:11434", model="llama3:8b"):
    url = f"{ollama_url}/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        r = requests.post(url, json=payload, timeout=120)
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return "Ollama not reachable - is it running?"
    except Exception as e:
        return f"Error: {e}"



def load_encounters_from_raw(raw_dir):
    """
    For every patient JSON:
      - build node_id -> code lookup (skipping Encounter/End/None types)
      - use edges to map encounter_id -> set of codes
    Returns:
      encounters : list[set[str]]   one set per encounter
      code_freq  : Counter          global occurrence count
    """
    files = sorted(f for f in os.listdir(raw_dir) if f.endswith('.json'))
    print(f"\n{len(files)} patient files found in: {raw_dir}")

    encounters = []
    code_freq = Counter()

    for fname in tqdm(files, desc="Reading patients"):
        with open(os.path.join(raw_dir, fname)) as f:
            data = json.load(f)

        node_to_code = {}
        for node in data.get('nodes', []):
            parts = node['key'].split(":", 1)
            if len(parts) != 2:
                continue
            ntype, nid = parts
            if ntype in SKIP_TYPES:
                continue
            code = node.get('attributes', {}).get('code')
            if code and isinstance(code, str):
                node_to_code[nid] = code

        enc_to_codes = defaultdict(set)
        for edge in data.get('edges', []):
            sp = edge['source'].split(":", 1)
            tp = edge['target'].split(":", 1)
            if len(sp) != 2 or len(tp) != 2:
                continue
            src_type, src_id = sp
            tgt_type, tgt_id = tp

            if src_type == 'Encounter' and tgt_id in node_to_code:
                enc_to_codes[src_id].add(node_to_code[tgt_id])
            elif tgt_type == 'Encounter' and src_id in node_to_code:
                enc_to_codes[tgt_id].add(node_to_code[src_id])

        if not enc_to_codes and node_to_code:
            enc_to_codes['_all'] = set(node_to_code.values())

        for code_set in enc_to_codes.values():
            if code_set:
                encounters.append(code_set)
                code_freq.update(code_set)

    print(f"  Encounters collected : {len(encounters)}")
    print(f"  Unique medical codes : {len(code_freq)}")
    return encounters, code_freq



def build_cooccurrence(encounters, code_freq):
    all_codes = sorted(code_freq.keys())
    code_to_idx = {c: i for i, c in enumerate(all_codes)}
    n = len(all_codes)
    print(f"\nBuilding {n} x {n} co-occurrence matrix...")

    cooccur = np.zeros((n, n), dtype=np.float32)
    for code_set in tqdm(encounters, desc="Filling matrix"):
        codes = [c for c in code_set if c in code_to_idx]
        for i, ci in enumerate(codes):
            ii = code_to_idx[ci]
            for cj in codes[i:]:
                jj = code_to_idx[cj]
                cooccur[ii, jj] += 1
                if ii != jj:
                    cooccur[jj, ii] += 1

    print(f"  Co-occurrence mass: {cooccur.sum():.0f}")
    return cooccur, all_codes, code_to_idx



def ppmi(cooccur):
    print("\nApplying PPMI normalization...")
    total = cooccur.sum()
    row_sum = cooccur.sum(axis=1, keepdims=True)
    col_sum = cooccur.sum(axis=0, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        pmi = np.log((cooccur * total) / (row_sum * col_sum + 1e-10))
        pmi[~np.isfinite(pmi)] = 0.0
    return np.maximum(0, pmi)



def run_svd(matrix, max_components=50):
    from sklearn.decomposition import TruncatedSVD
    k = min(max_components, matrix.shape[0] - 1)
    print(f"\nRunning TruncatedSVD  k={k}...")
    svd = TruncatedSVD(n_components=k, random_state=42)
    embeddings = svd.fit_transform(matrix)
    print(f"  Embeddings shape     : {embeddings.shape}")
    print(f"  Top-5 singular values: {svd.singular_values_[:5].round(2)}")
    return embeddings, svd.singular_values_, svd.explained_variance_ratio_, svd



def find_elbow(singular_values):
    n = len(singular_values)
    x = np.linspace(0, 1, n)
    y = (singular_values - singular_values.min()) / (
        singular_values.max() - singular_values.min() + 1e-10)
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    line_len = np.hypot(dx, dy)
    dists = [
        abs(dy * x[i] - dx * y[i] + x[-1] * y[0] - y[-1] * x[0]) / (line_len + 1e-10)
        for i in range(n)
    ]
    return int(np.argmax(dists)) + 1


def plot_elbow(singular_values, elbow_k, explained_ratio):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(range(1, len(singular_values) + 1), singular_values,
             marker='o', markersize=4, color='steelblue')
    ax1.axvline(elbow_k, color='red', linestyle='--', label=f'Elbow k={elbow_k}')
    ax1.set_title('Singular Values')
    ax1.set_xlabel('Component')
    ax1.legend()
    ax1.grid(alpha=0.3)

    cumvar = np.cumsum(explained_ratio) * 100
    ax2.plot(range(1, len(cumvar) + 1), cumvar, marker='o', markersize=4, color='seagreen')
    ax2.axvline(elbow_k, color='red', linestyle='--', label=f'k={elbow_k}')
    ax2.axhline(cumvar[elbow_k - 1], color='orange', linestyle=':',
                label=f'{cumvar[elbow_k-1]:.1f}% var')
    ax2.set_title('Cumulative Explained Variance')
    ax2.set_xlabel('Components')
    ax2.set_ylabel('%')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('analysis/svd_elbow.png', dpi=150, bbox_inches='tight')
    print("  Saved: analysis/svd_elbow.png")
    plt.show()



def interpret_axes_with_ollama(svd_model, all_codes, elbow_k,
                                code_freq, top_n, ollama_url, model):
    print(f"\nInterpreting {elbow_k} axes with Ollama ({model})...")
    components = svd_model.components_
    interpretations = []

    for axis_idx in range(elbow_k):
        loadings = components[axis_idx]

        top_pos_idx = np.argsort(loadings)[::-1][:top_n]
        top_pos = [(all_codes[i], float(loadings[i]), code_freq.get(all_codes[i], 0))
                   for i in top_pos_idx]

        top_neg_idx = np.argsort(loadings)[:top_n]
        top_neg = [(all_codes[i], float(loadings[i]), code_freq.get(all_codes[i], 0))
                   for i in top_neg_idx]

        pos_str = "\n".join(
            f"  {c} (loading={l:.3f}, freq={fr})" for c, l, fr in top_pos)
        neg_str = "\n".join(
            f"  {c} (loading={l:.3f}, freq={fr})" for c, l, fr in top_neg)

        prompt = f"""You are a medical expert analysing patterns in electronic health records.

I applied SVD to a code co-occurrence matrix from real patient data.
Principal axis {axis_idx + 1} separates patients along this direction:

POSITIVE POLE (highest positive loading):
{pos_str}

NEGATIVE POLE (highest negative loading):
{neg_str}

Please:
1. Give this axis a short clinical name (3-5 words)
2. Describe in 2-3 sentences what clinical pattern it captures
3. Characterise a patient at the positive pole vs the negative pole

Be concise and clinically precise."""

        print(f"\n  Axis {axis_idx + 1}/{elbow_k}  "
              f"top codes: {[c for c, _, _ in top_pos[:5]]}")
        response = ask_ollama(prompt, ollama_url=ollama_url, model=model)
        preview = response[:300] + ('...' if len(response) > 300 else '')
        print(f"  Ollama: {preview}")

        interpretations.append({
            'axis': axis_idx + 1,
            'top_positive': top_pos,
            'top_negative': top_neg,
            'ollama_interpretation': response
        })

    return interpretations



def print_summary(interpretations, elbow_k, explained_ratio):
    cumvar = np.cumsum(explained_ratio)
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Elbow k = {elbow_k}  |  "
          f"Explained variance = {cumvar[elbow_k-1]*100:.1f}%\n")

    for item in interpretations:
        top5 = [c for c, _, _ in item['top_positive'][:5]]
        first_line = item['ollama_interpretation'].split('\n')[0]
        print(f"  Axis {item['axis']:2d}: {top5}")
        print(f"          -> {first_line}\n")

    print("=" * 70)

    with open('svd_axis_interpretations.json', 'w') as f:
        json.dump({
            'elbow_k': elbow_k,
            'explained_variance_at_k': float(cumvar[elbow_k - 1]),
            'axes': interpretations
        }, f, indent=2)
    print("  Saved: svd_axis_interpretations.json")



def main():
    parser = argparse.ArgumentParser(
        description="SVD co-occurrence + Ollama axis interpretation")
    parser.add_argument('--data_path', type=str, default='../data/paris',
                        help='Dataset root folder (must contain raw/ subfolder)')
    parser.add_argument('--ollama_url', type=str, default='http://localhost:11434')
    parser.add_argument('--model', type=str, default='llama3:8b')
    parser.add_argument('--max_components', type=int, default=50,
                        help='Max SVD components for elbow search')
    parser.add_argument('--top_n', type=int, default=10,
                        help='Top N codes per axis sent to Ollama')
    parser.add_argument('--no_plot', action='store_true',
                        help='Skip matplotlib elbow plot')
    args = parser.parse_args()

    raw_dir = os.path.join(args.data_path, "raw")

    encounters, code_freq = load_encounters_from_raw(raw_dir)

    cooccur, all_codes, code_to_idx = build_cooccurrence(encounters, code_freq)

    ppmi_matrix = ppmi(cooccur)

    embeddings, sing_vals, exp_ratio, svd_model = run_svd(
        ppmi_matrix, args.max_components)

    elbow_k = find_elbow(sing_vals)
    print(f"\nElbow at k={elbow_k}  "
          f"({np.cumsum(exp_ratio)[elbow_k-1]*100:.1f}% variance explained)")

    if not args.no_plot:
        plot_elbow(sing_vals, elbow_k, exp_ratio)

    interpretations = interpret_axes_with_ollama(
        svd_model, all_codes, elbow_k, code_freq,
        args.top_n, args.ollama_url, args.model)

    print_summary(interpretations, elbow_k, exp_ratio)
    print("\nDone!  ->  svd_elbow.png  +  svd_axis_interpretations.json")


if __name__ == "__main__":
    main()