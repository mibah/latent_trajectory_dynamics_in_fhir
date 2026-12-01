"""
svd_code_embeddings.py
======================
Baut Code-Level Embeddings indem es direkt die bereits funktionierenden
Funktionen aus analyze_code_svd_ollama.py importiert.

Ablegen nach: src/utils/svd_code_embeddings.py
(analyze_code_svd_ollama.py muss im Python-Path erreichbar sein,
 z.B. im Projektroot oder utils/)

Verwendung in pyg_loader.py:
    from src.utils.svd_code_embeddings import build_svd_code_embeddings
    svd_emb, code_to_idx = build_svd_code_embeddings(raw_dir, num_features=50)
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.analysis.analyze_code_svd_ollama import (
    load_encounters_from_raw,
    build_cooccurrence,
    ppmi,
    run_svd,
)


def build_svd_code_embeddings(
    raw_dir: str,
    num_features: int = 50,
    use_svd: bool = True,
) -> tuple:
    """
    Gibt zurueck:
        embedding   : nn.Embedding  [vocab_size + 10, num_features]
                      erste V Zeilen = SVD-Vektoren der Codes
                      Slot V   = "None"
                      Slot V+1 = "End"
                      Slot V+2 = "Encounter"
        code_to_idx : dict  str -> int   (lookup fuer pyg_loader)

    Falls use_svd=False: gibt (None, {}) zurueck -> pyg_loader nutzt Typ-Embeddings.
    """
    if not use_svd:
        return None, {}

    encounters, code_freq = load_encounters_from_raw(raw_dir)

    if len(code_freq) == 0:
        print("[SVD Embeddings] WARNUNG: Kein Vokabular gefunden -- "
              "nutze Typ-Embeddings als Fallback")
        return None, {}

    cooccur, all_codes, code_to_idx = build_cooccurrence(encounters, code_freq)

    ppmi_matrix = ppmi(cooccur)

    V = len(all_codes)
    k = min(num_features, V - 1)
    if k < 1:
        print(f"[SVD Embeddings] WARNUNG: Vokabular zu klein (V={V}) "
              f"-- nutze Typ-Embeddings als Fallback")
        return None, {}

    embeddings_np, sing_vals, exp_ratio, _ = run_svd(ppmi_matrix, max_components=k)

    if embeddings_np.shape[1] < num_features:
        pad = np.zeros((V, num_features - embeddings_np.shape[1]), dtype=np.float32)
        embeddings_np = np.hstack([embeddings_np, pad])

    norms = np.linalg.norm(embeddings_np, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    embeddings_np = (embeddings_np / norms).astype(np.float32)

    cum_var = float(np.cumsum(exp_ratio)[k - 1]) * 100
    print(f"[SVD Embeddings] {V} Codes | {num_features}d | "
          f"Explained Variance (k={k}): {cum_var:.1f}%")

    total_slots = V + 10
    embedding = nn.Embedding(total_slots, num_features)
    nn.init.xavier_uniform_(embedding.weight)

    with torch.no_grad():
        embedding.weight[:V] = torch.tensor(embeddings_np, dtype=torch.float32)

    code_to_idx["None"]      = V
    code_to_idx["End"]       = V + 1
    code_to_idx["Encounter"] = V + 2

    print(f"[SVD Embeddings] Embedding shape: {embedding.weight.shape} (lernbar)")
    return embedding, code_to_idx