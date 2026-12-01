from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
import traceback
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import LinearRegression

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

warnings.filterwarnings("ignore")



CONFIG: Dict[str, Any] = {
    "pipeline_file": None,
    "pipeline_candidates": [
        "reviewer_response_validation_analysis.py",
        "reviewer_response_validation_analysis(2).py",
        "dynamics_of_semantic_patient_networks_extended_ci.py",
        "dynamics_of_semantic_patient_networks_extended_ci(1).py",
    ],

    "output_subdir": os.path.join(
        "reviewer_response", "recurrent_nongraph_controls"
    ),

    "max_patients": None,
    "min_encounters": 3,
    "max_trajectory_length": 80,
    "rebuild_feature_cache": False,
    "save_feature_cache": True,

    "heldout_patient_ids_file": None,
    "test_fraction_if_no_file": 0.20,
    "validation_fraction_of_training_pool": 0.15,

    "epochs": 75,
    "batch_size": 15,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "patience": 12,
    "min_delta": 1e-4,
    "dropout": 0.10,
    "latent_dim": 256,
    "max_pos_weight": 20.0,
    "gradient_clip": 5.0,
    "num_workers": 0,

    "large_jump_quantile": 0.90,
    "small_jump_quantile": 0.50,
    "max_lag": 8,
    "primary_lag": 8,
    "n_bootstrap": 300,
    "n_shuffle": 100,
    "standardize_latents": True,

    "include_inference_reset_sensitivity": True,

    "seed": 73,
    "device": "auto",
}




def banner(title: str, char: str = "=") -> None:
    line = char * 88
    print(f"\n{line}\n  {title}\n{line}")


def subbanner(title: str) -> None:
    print(f"\n--- {title} ---")


def stable_hash(value: Any, n: int = 16) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:n]


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def to_builtin(obj: Any) -> Any:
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
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_builtin(obj), f, indent=2, ensure_ascii=False)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def resolve_device(requested: str) -> torch.device:
    requested = str(requested).lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CONFIG['device']='cuda' but CUDA is unavailable")
        return torch.device("cuda")
    if requested == "mps":
        if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available():
            raise RuntimeError("CONFIG['device']='mps' but MPS is unavailable")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_pipeline(cfg: Dict[str, Any]) -> str:
    explicit = cfg.get("pipeline_file")
    if explicit:
        p = os.path.abspath(os.path.expanduser(str(explicit)))
        if os.path.isfile(p):
            return p
        raise FileNotFoundError(f"Configured pipeline not found: {p}")

    here = os.path.dirname(os.path.abspath(__file__))
    bases = [here, os.getcwd(), "/mnt/data"]
    for candidate in cfg.get("pipeline_candidates", []):
        for base in bases:
            p = os.path.join(base, candidate)
            if os.path.isfile(p):
                return os.path.abspath(p)
    raise FileNotFoundError(
        "Could not find the reviewer-response pipeline. Set "
        "CONFIG['pipeline_file'] to its absolute path."
    )


def _load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pipeline_load_model_and_data(pipe, cfg: Dict[str, Any]):
    result = pipe.load_model_and_data(cfg)
    if not isinstance(result, tuple):
        raise TypeError("pipeline.load_model_and_data() must return a tuple")
    if len(result) == 5:
        model, dataset, device, model_cfg, data_path = result
    elif len(result) == 4:
        model, dataset, device, model_cfg = result
        data_path = cfg.get("data_path_fallback")
    else:
        raise ValueError(
            "Unexpected load_model_and_data return length: " + str(len(result))
        )
    return model, dataset, device, model_cfg, data_path


def _is_real_code(pipe, code: Any) -> bool:
    if hasattr(pipe, "is_real_code"):
        try:
            return bool(pipe.is_real_code(code))
        except Exception:
            pass
    if code is None:
        return False
    c = str(code).strip()
    return bool(c) and c.lower() not in {"none", "null", "nan"} and c not in {
        "End", "Encounter"
    }


def _safe_spearman(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return float("nan")
    return float(stats.spearmanr(x[mask], y[mask]).statistic)


def _cohen_d(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va = np.var(a, ddof=1)
    vb = np.var(b, ddof=1)
    pooled = ((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1)
    if pooled <= 1e-12:
        return float("nan")
    return float((np.mean(a) - np.mean(b)) / np.sqrt(pooled))


def _percentile_ci(values: Sequence[float], alpha: float = 0.05) -> Tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    return (
        float(np.percentile(v, 100 * alpha / 2)),
        float(np.percentile(v, 100 * (1 - alpha / 2))),
    )




@dataclass
class PatientSequence:
    patient_hash: str
    graph_x: np.ndarray
    bag_x: np.ndarray
    targets: np.ndarray
    paper_z: np.ndarray
    records: List[Dict[str, Any]]
    graph_input_source: str


def _find_encoder_gru(encoder: nn.Module) -> Tuple[str, nn.Module]:
    candidates: List[Tuple[int, str, nn.Module]] = []
    for name, module in encoder.named_modules():
        if isinstance(module, (nn.GRU, nn.GRUCell)):
            score = 0
            low = name.lower()
            if "enc" in low:
                score += 4
            if "gru" in low:
                score += 3
            if "decoder" in low:
                score -= 5
            candidates.append((score, name, module))
    if not candidates:
        raise RuntimeError(
            "No nn.GRU/nn.GRUCell found inside model.encoder. "
            "The recurrent-history experiment cannot be run automatically."
        )
    candidates.sort(key=lambda x: (x[0], len(x[1])), reverse=True)
    _, name, module = candidates[0]
    return name, module


def _tensor_to_sequence_rows(x: torch.Tensor, module: nn.Module) -> np.ndarray:
    """Convert one captured GRU input tensor to [sequence, input_dim]."""
    x = x.detach().cpu()
    if x.dim() == 1:
        return x.reshape(1, -1).numpy()
    if x.dim() == 2:
        return x.numpy()
    if x.dim() == 3:
        batch_first = bool(getattr(module, "batch_first", False))
        if batch_first:
            return x.reshape(-1, x.shape[-1]).numpy()
        return x.transpose(0, 1).reshape(-1, x.shape[-1]).numpy()
    return x.reshape(-1, x.shape[-1]).numpy()


def _unpack_captured_gru_inputs(
    captured: List[torch.Tensor], module: nn.Module, expected_t: int
) -> Optional[np.ndarray]:
    if not captured:
        return None
    rows = [_tensor_to_sequence_rows(x, module) for x in captured]
    rows = [r for r in rows if r.size > 0]
    if not rows:
        return None
    out = np.concatenate(rows, axis=0)
    if out.shape[0] < expected_t:
        return None
    return np.asarray(out[:expected_t], dtype=np.float32)


def _node_indices(node_tuples: Sequence[Any], n_nodes: int) -> List[int]:
    out: List[int] = []
    for item in node_tuples:
        try:
            idx = int(item[0] if isinstance(item, (list, tuple)) else item)
        except Exception:
            continue
        if 0 <= idx < n_nodes:
            out.append(idx)
    return out


def _fallback_graph_pool(
    x_after_gat: torch.Tensor,
    enc_dict: Dict[str, Sequence[Any]],
    enc_names: Sequence[str],
) -> np.ndarray:
    arr = x_after_gat.detach().cpu().numpy()
    pooled: List[np.ndarray] = []
    for enc_name in enc_names:
        idxs = _node_indices(enc_dict.get(enc_name, []), arr.shape[0])
        if not idxs:
            pooled.append(np.zeros(arr.shape[1], dtype=np.float32))
        else:
            pooled.append(arr[idxs].mean(axis=0).astype(np.float32))
    return np.asarray(pooled, dtype=np.float32)


def _make_record(pipe, meta, enc_name, node_tuples, pid, setting_tokens):
    if hasattr(pipe, "summarize_encounter_record"):
        rec = pipe.summarize_encounter_record(
            meta, enc_name, node_tuples, pid, setting_tokens
        )
        return {
            "patient_hash": rec.get("patient_hash", stable_hash(pid)),
            "encounter_name": str(rec.get("encounter_name", enc_name)),
            "encounter_type": rec.get("encounter_type"),
            "unique_codes": sorted(
                {str(c) for c in rec.get("unique_codes", rec.get("codes", [])) if _is_real_code(pipe, c)}
            ),
        }

    node_content = meta.get("node_content_list", [])
    codes = []
    for idx in _node_indices(node_tuples, len(node_content)):
        code = node_content[idx]
        if _is_real_code(pipe, code):
            codes.append(str(code))
    encounter_type = None
    for c in codes:
        if c in set(setting_tokens):
            encounter_type = c
            break
    return {
        "patient_hash": stable_hash(pid),
        "encounter_name": str(enc_name),
        "encounter_type": encounter_type,
        "unique_codes": sorted(set(codes)),
    }


def _build_vocabulary(dataset, pipe) -> Tuple[List[str], Dict[str, int]]:
    id_to_label = getattr(dataset, "id_to_labels_map", {}) or {}
    if id_to_label:
        codes = [str(id_to_label[k]) for k in sorted(id_to_label)]
        codes = [c for c in codes if _is_real_code(pipe, c)]
    else:
        codes_set = set()
        for meta in dataset.meta.values():
            for c in meta.get("node_content_list", []):
                if _is_real_code(pipe, c):
                    codes_set.add(str(c))
        codes = sorted(codes_set)
    codes = list(dict.fromkeys(codes))
    return codes, {c: i for i, c in enumerate(codes)}


def _records_to_multihot(
    records: Sequence[Dict[str, Any]], code_to_idx: Dict[str, int]
) -> np.ndarray:
    y = np.zeros((len(records), len(code_to_idx)), dtype=np.uint8)
    for t, rec in enumerate(records):
        for code in rec.get("unique_codes", []):
            idx = code_to_idx.get(str(code))
            if idx is not None:
                y[t, idx] = 1
    return y


def extract_patient_sequences(
    pipe,
    model: nn.Module,
    dataset,
    device: torch.device,
    pipe_cfg: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Tuple[List[PatientSequence], List[str], Dict[str, Any]]:
    banner("STEP 1 · EXTRACTING PAPER TRAJECTORIES AND MATCHED CONTROL INPUTS")
    from torch_geometric.loader import DataLoader

    vocab, code_to_idx = _build_vocabulary(dataset, pipe)
    setting_tokens = pipe_cfg.get(
        "setting_tokens", ["AMB", "IMP", "EMER", "PRENC", "HH", "SS", "VR", "NA"]
    )

    gru_name, gru_module = _find_encoder_gru(model.encoder)
    print(f"  encoder GRU selected:      {gru_name} ({type(gru_module).__name__})")
    print(f"  vocabulary size:           {len(vocab)}")

    sequences: List[PatientSequence] = []
    failures = 0
    hook_success = 0
    fallback_count = 0
    total_seen = 0

    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    model.eval()

    with torch.no_grad():
        for batch_idx, data in enumerate(loader):
            if cfg.get("max_patients") is not None and len(sequences) >= int(cfg["max_patients"]):
                break
            try:
                data = data.to(device)
                meta_idx = int(data.meta_id.item())
                meta = dataset.meta[meta_idx]
                pid = meta.get("id", meta.get("patient_id", meta_idx))
                pid_hash = stable_hash(pid)
                enc_dict = meta.get("encounter_to_nodes_idx", {})
                if not enc_dict:
                    continue

                if not hasattr(pipe, "extract_encoder_input_after_gat"):
                    raise AttributeError(
                        "Pipeline lacks extract_encoder_input_after_gat(); use the "
                        "uploaded reviewer_response_validation_analysis.py"
                    )
                if not hasattr(model.encoder, "extract_encoder_gru_trajectory"):
                    raise AttributeError(
                        "model.encoder lacks extract_encoder_gru_trajectory(); "
                        "cannot recover the paper's history-conditioned states"
                    )

                x_after_gat = pipe.extract_encoder_input_after_gat(model, data)

                captured: List[torch.Tensor] = []

                def _pre_hook(_module, args):
                    if args and torch.is_tensor(args[0]):
                        captured.append(args[0].detach().cpu())

                handle = gru_module.register_forward_pre_hook(_pre_hook)
                try:
                    traj_list, enc_names_list = model.encoder.extract_encoder_gru_trajectory(
                        data.meta_id, x_after_gat, dataset, include_end=False
                    )
                finally:
                    handle.remove()

                if not traj_list:
                    continue
                paper_z = traj_list[0].detach().cpu().numpy().astype(np.float32)
                enc_names = list(enc_names_list[0])
                t_expected = min(len(enc_names), paper_z.shape[0])
                if t_expected < int(cfg["min_encounters"]):
                    continue
                enc_names = enc_names[:t_expected]
                paper_z = paper_z[:t_expected]

                graph_x = _unpack_captured_gru_inputs(captured, gru_module, t_expected)
                source = "exact_gru_input_hook"
                if graph_x is None or graph_x.shape[0] != t_expected:
                    graph_x = _fallback_graph_pool(x_after_gat, enc_dict, enc_names)
                    source = "mean_post_gat_fallback"
                    fallback_count += 1
                else:
                    hook_success += 1

                records = [
                    _make_record(
                        pipe, meta, enc_name, enc_dict.get(enc_name, []), pid, setting_tokens
                    )
                    for enc_name in enc_names
                ]
                bag = _records_to_multihot(records, code_to_idx)

                t = min(
                    paper_z.shape[0], graph_x.shape[0], bag.shape[0], len(records)
                )
                if t < int(cfg["min_encounters"]):
                    continue
                max_t = int(cfg["max_trajectory_length"])
                t = min(t, max_t)

                sequences.append(
                    PatientSequence(
                        patient_hash=pid_hash,
                        graph_x=np.asarray(graph_x[:t], dtype=np.float32),
                        bag_x=np.asarray(bag[:t], dtype=np.uint8),
                        targets=np.asarray(bag[:t], dtype=np.uint8),
                        paper_z=np.asarray(paper_z[:t], dtype=np.float32),
                        records=records[:t],
                        graph_input_source=source,
                    )
                )
                total_seen += 1
                if total_seen <= 2:
                    print(
                        f"  debug patient={pid_hash} T={t} "
                        f"graph={graph_x.shape[1]} bag={bag.shape[1]} "
                        f"paper_z={paper_z.shape[1]} source={source}"
                    )
            except Exception as e:
                failures += 1
                if failures <= 8:
                    print(
                        f"  FAILED batch {batch_idx}: {type(e).__name__}: {e}\n"
                        f"    {traceback.format_exc().splitlines()[-1]}"
                    )

    if not sequences:
        raise RuntimeError("No patient sequences were extracted")

    graph_dims = sorted({s.graph_x.shape[1] for s in sequences})
    bag_dims = sorted({s.bag_x.shape[1] for s in sequences})
    paper_dims = sorted({s.paper_z.shape[1] for s in sequences})
    if len(graph_dims) != 1 or len(bag_dims) != 1 or len(paper_dims) != 1:
        raise RuntimeError(
            f"Inconsistent dimensions: graph={graph_dims}, bag={bag_dims}, paper={paper_dims}"
        )

    info = {
        "n_patients": len(sequences),
        "n_encounters": int(sum(len(s.records) for s in sequences)),
        "graph_input_dim": graph_dims[0],
        "bag_input_dim": bag_dims[0],
        "paper_latent_dim": paper_dims[0],
        "hook_success_patients": hook_success,
        "fallback_patients": fallback_count,
        "failed_patients": failures,
        "gru_module_name": gru_name,
        "gru_module_type": type(gru_module).__name__,
        "vocabulary_size": len(vocab),
    }
    print(f"  patients extracted:       {info['n_patients']}")
    print(f"  encounter states:         {info['n_encounters']}")
    print(f"  exact GRU-input hook:     {hook_success}")
    print(f"  post-GAT mean fallback:   {fallback_count}")
    print(f"  failures:                 {failures}")
    return sequences, vocab, info


def save_feature_cache(path: str, sequences: List[PatientSequence], vocab: List[str], info: Dict[str, Any]) -> None:
    payload = {
        "vocab": vocab,
        "info": info,
        "sequences": [
            {
                "patient_hash": s.patient_hash,
                "graph_x": torch.from_numpy(s.graph_x),
                "bag_x": torch.from_numpy(s.bag_x),
                "targets": torch.from_numpy(s.targets),
                "paper_z": torch.from_numpy(s.paper_z),
                "records": s.records,
                "graph_input_source": s.graph_input_source,
            }
            for s in sequences
        ],
    }
    torch.save(payload, path)


def load_feature_cache(path: str) -> Tuple[List[PatientSequence], List[str], Dict[str, Any]]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    sequences = []
    for item in payload["sequences"]:
        sequences.append(
            PatientSequence(
                patient_hash=item["patient_hash"],
                graph_x=item["graph_x"].numpy().astype(np.float32),
                bag_x=item["bag_x"].numpy().astype(np.uint8),
                targets=item["targets"].numpy().astype(np.uint8),
                paper_z=item["paper_z"].numpy().astype(np.float32),
                records=item["records"],
                graph_input_source=item.get("graph_input_source", "unknown"),
            )
        )
    return sequences, list(payload["vocab"]), dict(payload.get("info", {}))




def _read_id_file(path: str) -> List[str]:
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            for key in ["patient_ids", "heldout", "test_ids", "ids"]:
                if key in obj:
                    obj = obj[key]
                    break
        if not isinstance(obj, list):
            raise ValueError("Held-out JSON must contain a list of IDs")
        return [str(x).strip() for x in obj if str(x).strip()]

    sep = "\t" if ext == ".tsv" else ","
    try:
        df = pd.read_csv(path, sep=sep, header=None)
        vals = [str(x).strip() for x in df.iloc[:, 0].tolist()]
        return [x for x in vals if x and x.lower() not in {"patient_id", "patient_hash"}]
    except Exception:
        with open(path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]


def split_patient_indices(
    sequences: List[PatientSequence], cfg: Dict[str, Any]
) -> Tuple[List[int], List[int], List[int], str]:
    hashes = [s.patient_hash for s in sequences]
    heldout_file = cfg.get("heldout_patient_ids_file")
    if heldout_file:
        supplied = _read_id_file(heldout_file)
        supplied_set = set(supplied) | {stable_hash(x) for x in supplied}
        test = [i for i, h in enumerate(hashes) if h in supplied_set]
        train = [i for i in range(len(hashes)) if i not in set(test)]
        if not test:
            raise ValueError(
                "Held-out ID file matched zero extracted patient hashes. "
                "Provide raw IDs or the hashes in E_split_manifest.csv."
            )
        source = f"heldout file: {os.path.abspath(heldout_file)}"
    else:
        ordered = sorted(range(len(hashes)), key=lambda i: hashes[i])
        n_test = max(1, int(round(len(ordered) * float(cfg["test_fraction_if_no_file"]))))
        test = ordered[-n_test:]
        train = ordered[:-n_test]
        source = "deterministic hash split (fallback; supply original held-out IDs for final paper)"

    if not train or not test:
        raise ValueError(f"Invalid split: n_train_pool={len(train)}, n_test={len(test)}")

    train_ordered = sorted(train, key=lambda i: hashes[i])
    n_val = max(1, int(round(len(train_ordered) * float(cfg["validation_fraction_of_training_pool"]))))
    if n_val >= len(train_ordered):
        n_val = max(1, len(train_ordered) - 1)
    val = train_ordered[-n_val:]
    train_core = train_ordered[:-n_val]
    if not train_core:
        raise ValueError("Too few patients after creating the validation split")
    return train_core, val, test, source




class SequenceReconstructionModel(nn.Module):
    """Same head for all variants; only input source/history mode changes."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        vocab_size: int,
        history_mode: str,
        dropout: float,
    ) -> None:
        super().__init__()
        if history_mode not in {"ordered", "reset"}:
            raise ValueError(history_mode)
        self.history_mode = history_mode
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.vocab_size = int(vocab_size)

        self.input_projection = nn.Sequential(
            nn.Linear(self.input_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=self.latent_dim,
            hidden_size=self.latent_dim,
            num_layers=1,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(self.latent_dim)
        self.decoder = nn.Linear(self.latent_dim, self.vocab_size)

    def forward(
        self, x: torch.Tensor, force_history_mode: Optional[str] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mode = force_history_mode or self.history_mode
        u = self.input_projection(x)
        if mode == "ordered":
            z, _ = self.gru(u)
        elif mode == "reset":
            b, t, h = u.shape
            flat = u.reshape(b * t, 1, h)
            z_flat, _ = self.gru(flat)
            z = z_flat.reshape(b, t, self.latent_dim)
        else:
            raise ValueError(mode)
        z = self.output_norm(z)
        logits = self.decoder(z)
        return logits, z


class SequenceDataset(torch.utils.data.Dataset):
    def __init__(self, sequences: List[PatientSequence], indices: Sequence[int], input_kind: str):
        if input_kind not in {"graph", "bag"}:
            raise ValueError(input_kind)
        self.sequences = sequences
        self.indices = list(indices)
        self.input_kind = input_kind

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        s = self.sequences[self.indices[item]]
        x = s.graph_x if self.input_kind == "graph" else s.bag_x
        return {
            "x": torch.from_numpy(np.asarray(x, dtype=np.float32)),
            "y": torch.from_numpy(np.asarray(s.targets, dtype=np.float32)),
            "patient_hash": s.patient_hash,
            "length": int(len(s.records)),
        }


def collate_sequences(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
    max_t = int(lengths.max().item())
    input_dim = int(batch[0]["x"].shape[1])
    vocab_size = int(batch[0]["y"].shape[1])
    x = torch.zeros(len(batch), max_t, input_dim, dtype=torch.float32)
    y = torch.zeros(len(batch), max_t, vocab_size, dtype=torch.float32)
    mask = torch.zeros(len(batch), max_t, dtype=torch.bool)
    hashes = []
    for i, b in enumerate(batch):
        t = int(b["length"])
        x[i, :t] = b["x"]
        y[i, :t] = b["y"]
        mask[i, :t] = True
        hashes.append(b["patient_hash"])
    return {"x": x, "y": y, "mask": mask, "lengths": lengths, "patient_hashes": hashes}


def compute_pos_weight(
    sequences: List[PatientSequence], train_indices: Sequence[int], cap: float
) -> torch.Tensor:
    pos = None
    total = 0
    for idx in train_indices:
        y = np.asarray(sequences[idx].targets, dtype=np.float64)
        if pos is None:
            pos = y.sum(axis=0)
        else:
            pos += y.sum(axis=0)
        total += y.shape[0]
    assert pos is not None
    neg = total - pos
    weight = neg / np.maximum(pos, 1.0)
    weight = np.clip(weight, 1.0, float(cap))
    return torch.tensor(weight, dtype=torch.float32)


def masked_bce_loss(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, pos_weight: torch.Tensor
) -> torch.Tensor:
    raw = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    ).mean(dim=-1)
    return (raw * mask.float()).sum() / mask.float().sum().clamp_min(1.0)


def _topk_set_jaccard(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> float:
    logits = logits.detach().cpu()
    targets = targets.detach().cpu()
    mask = mask.detach().cpu()
    vals: List[float] = []
    for b in range(logits.shape[0]):
        for t in range(logits.shape[1]):
            if not bool(mask[b, t]):
                continue
            true_idx = torch.where(targets[b, t] > 0.5)[0]
            k = max(1, int(len(true_idx)))
            pred_idx = torch.topk(logits[b, t], k=min(k, logits.shape[-1])).indices
            a = set(int(x) for x in true_idx.tolist())
            p = set(int(x) for x in pred_idx.tolist())
            u = a | p
            vals.append(len(a & p) / len(u) if u else 1.0)
    return float(np.mean(vals)) if vals else float("nan")


def evaluate_reconstruction(
    model: SequenceReconstructionModel,
    loader,
    device: torch.device,
    pos_weight: torch.Tensor,
    force_history_mode: Optional[str] = None,
) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    jaccs: List[float] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["mask"].to(device)
            logits, _ = model(x, force_history_mode=force_history_mode)
            loss = masked_bce_loss(logits, y, mask, pos_weight)
            losses.append(float(loss.item()))
            jaccs.append(_topk_set_jaccard(logits, y, mask))
    return {
        "bce": float(np.mean(losses)) if losses else float("nan"),
        "topk_set_jaccard": float(np.nanmean(jaccs)) if jaccs else float("nan"),
    }


def train_variant(
    variant_name: str,
    sequences: List[PatientSequence],
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    test_indices: Sequence[int],
    input_kind: str,
    history_mode: str,
    cfg: Dict[str, Any],
    device: torch.device,
    checkpoint_dir: str,
) -> Tuple[SequenceReconstructionModel, pd.DataFrame, Dict[str, float]]:
    banner(f"TRAINING VARIANT · {variant_name}")
    set_all_seeds(int(cfg["seed"]) + int(stable_hash(variant_name, 4), 16) % 10000)

    input_dim = (
        sequences[0].graph_x.shape[1] if input_kind == "graph" else sequences[0].bag_x.shape[1]
    )
    vocab_size = sequences[0].targets.shape[1]
    latent_dim = int(cfg["latent_dim"])

    model = SequenceReconstructionModel(
        input_dim=input_dim,
        latent_dim=latent_dim,
        vocab_size=vocab_size,
        history_mode=history_mode,
        dropout=float(cfg["dropout"]),
    ).to(device)

    train_ds = SequenceDataset(sequences, train_indices, input_kind)
    val_ds = SequenceDataset(sequences, val_indices, input_kind)
    test_ds = SequenceDataset(sequences, test_indices, input_kind)
    generator = torch.Generator().manual_seed(int(cfg["seed"]))
    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["num_workers"]),
        collate_fn=collate_sequences,
        generator=generator,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["num_workers"]),
        collate_fn=collate_sequences,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["num_workers"]),
        collate_fn=collate_sequences,
    )

    pos_weight = compute_pos_weight(sequences, train_indices, float(cfg["max_pos_weight"])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    history_rows: List[Dict[str, Any]] = []
    best_loss = float("inf")
    best_state = None
    stale = 0
    started = time.time()

    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = masked_bce_loss(logits, y, mask, pos_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {variant_name}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg["gradient_clip"]))
            optimizer.step()
            train_losses.append(float(loss.item()))

        val = evaluate_reconstruction(model, val_loader, device, pos_weight)
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        history_rows.append(
            {
                "variant": variant_name,
                "epoch": epoch,
                "train_bce": train_loss,
                "validation_bce": val["bce"],
                "validation_topk_set_jaccard": val["topk_set_jaccard"],
            }
        )
        print(
            f"  epoch {epoch:03d}  train={train_loss:.5f}  "
            f"val={val['bce']:.5f}  top-k J={val['topk_set_jaccard']:.4f}"
        )

        if val["bce"] < best_loss - float(cfg["min_delta"]):
            best_loss = val["bce"]
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= int(cfg["patience"]):
            print(f"  early stopping at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError(f"No valid checkpoint produced for {variant_name}")
    model.load_state_dict(best_state)
    model.eval()

    test_metrics = evaluate_reconstruction(model, test_loader, device, pos_weight)
    test_metrics.update(
        {
            "best_validation_bce": best_loss,
            "n_parameters": int(sum(p.numel() for p in model.parameters())),
            "training_seconds": float(time.time() - started),
        }
    )
    ckpt_path = os.path.join(checkpoint_dir, f"{variant_name}.pt")
    torch.save(
        {
            "variant": variant_name,
            "input_kind": input_kind,
            "history_mode": history_mode,
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "latent_dim": latent_dim,
            "vocab_size": vocab_size,
            "config": cfg,
            "test_metrics": test_metrics,
        },
        ckpt_path,
    )
    print(f"  saved checkpoint: {ckpt_path}")
    return model, pd.DataFrame(history_rows), test_metrics


def extract_probe_latents(
    model: SequenceReconstructionModel,
    sequences: List[PatientSequence],
    indices: Sequence[int],
    input_kind: str,
    device: torch.device,
    cfg: Dict[str, Any],
    force_history_mode: Optional[str] = None,
) -> List[np.ndarray]:
    ds = SequenceDataset(sequences, indices, input_kind)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        collate_fn=collate_sequences,
    )
    out: Dict[str, np.ndarray] = {}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            _, z = model(x, force_history_mode=force_history_mode)
            z = z.detach().cpu().numpy()
            for i, (h, length) in enumerate(zip(batch["patient_hashes"], batch["lengths"].tolist())):
                out[h] = np.asarray(z[i, : int(length)], dtype=np.float32)
    return [out[sequences[i].patient_hash] for i in indices]




def _code_set(rec: Dict[str, Any]) -> set:
    return {str(c) for c in rec.get("unique_codes", [])}


def _jaccard_distance(a: set, b: set) -> float:
    u = a | b
    return 0.0 if not u else 1.0 - len(a & b) / len(u)


def fit_latent_standardizer(trajectories: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    x = np.vstack(trajectories).astype(np.float64)
    mean = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return mean.astype(np.float32), sd.astype(np.float32)


def apply_latent_standardizer(
    trajectories: Sequence[np.ndarray], mean: np.ndarray, sd: np.ndarray
) -> List[np.ndarray]:
    return [((np.asarray(z) - mean) / sd).astype(np.float32) for z in trajectories]


def build_transition_dataframe(
    trajectories: Sequence[np.ndarray],
    records_by_patient: Sequence[Sequence[Dict[str, Any]]],
    patient_hashes: Sequence[str],
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    rows = []
    for z, records, patient_hash in zip(trajectories, records_by_patient, patient_hashes):
        t_max = min(len(z), len(records))
        for t in range(t_max - 1):
            a = _code_set(records[t])
            b = _code_set(records[t + 1])
            dz = z[t + 1] - z[t]
            type_a = records[t].get("encounter_type")
            type_b = records[t + 1].get("encounter_type")
            rows.append(
                {
                    "patient_hash": patient_hash,
                    "t": t,
                    "latent_step": float(np.linalg.norm(dz)),
                    "code_jaccard_distance": _jaccard_distance(a, b),
                    "n_new_codes": len(b - a),
                    "n_retained_codes": len(a & b),
                    "n_target_codes": len(b),
                    "class_change": float(
                        type_a is not None and type_b is not None and type_a != type_b
                    ),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        q_large = float(df["latent_step"].quantile(float(cfg["large_jump_quantile"])))
        q_small = float(df["latent_step"].quantile(float(cfg["small_jump_quantile"])))
        df["is_large"] = df["latent_step"] >= q_large
        df["is_small"] = df["latent_step"] <= q_small
    return df


def standardized_jaccard_beta(df: pd.DataFrame) -> float:
    predictors = [
        "code_jaccard_distance",
        "n_new_codes",
        "n_retained_codes",
        "n_target_codes",
        "class_change",
    ]
    work = df[["latent_step"] + predictors].replace([np.inf, -np.inf], np.nan).dropna()
    if len(work) < 30:
        return float("nan")
    x = work[predictors].to_numpy(dtype=float)
    y = work["latent_step"].to_numpy(dtype=float)
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-9)
    y = (y - y.mean()) / (y.std() + 1e-9)
    coef = LinearRegression().fit(x, y).coef_
    return float(coef[0])


def persistence_curve(
    trajectories: Sequence[np.ndarray], cfg: Dict[str, Any]
) -> pd.DataFrame:
    all_steps = np.concatenate(
        [np.linalg.norm(np.diff(z, axis=0), axis=1) for z in trajectories if len(z) >= 2]
    )
    q_large = float(np.quantile(all_steps, float(cfg["large_jump_quantile"])))
    q_small = float(np.quantile(all_steps, float(cfg["small_jump_quantile"])))
    large: Dict[int, List[float]] = defaultdict(list)
    small: Dict[int, List[float]] = defaultdict(list)

    for z in trajectories:
        if len(z) < 2:
            continue
        steps = np.linalg.norm(np.diff(z, axis=0), axis=1)
        for t, step in enumerate(steps):
            group = "large" if step >= q_large else "small" if step <= q_small else None
            if group is None:
                continue
            for lag in range(1, int(cfg["max_lag"]) + 1):
                if t + lag >= len(z):
                    break
                d = float(np.linalg.norm(z[t + lag] - z[t]))
                (large if group == "large" else small)[lag].append(d)

    rows = []
    for lag in range(1, int(cfg["max_lag"]) + 1):
        a = np.asarray(large.get(lag, []), dtype=float)
        b = np.asarray(small.get(lag, []), dtype=float)
        rows.append(
            {
                "lag": lag,
                "large_mean": float(np.mean(a)) if len(a) else float("nan"),
                "small_mean": float(np.mean(b)) if len(b) else float("nan"),
                "gap": float(np.mean(a) - np.mean(b)) if len(a) and len(b) else float("nan"),
                "cohen_d": _cohen_d(a, b),
                "n_large": int(len(a)),
                "n_small": int(len(b)),
            }
        )
    return pd.DataFrame(rows)


def directionality_effect(
    trajectories: Sequence[np.ndarray], cfg: Dict[str, Any]
) -> Dict[str, float]:
    all_steps = np.concatenate(
        [np.linalg.norm(np.diff(z, axis=0), axis=1) for z in trajectories if len(z) >= 2]
    )
    q_large = float(np.quantile(all_steps, float(cfg["large_jump_quantile"])))
    q_small = float(np.quantile(all_steps, float(cfg["small_jump_quantile"])))
    large: List[float] = []
    small: List[float] = []
    for z in trajectories:
        dz = np.diff(z, axis=0)
        if len(dz) < 2:
            continue
        norms = np.linalg.norm(dz, axis=1)
        for t in range(len(dz) - 1):
            den = norms[t] * norms[t + 1]
            if den <= 1e-12:
                continue
            cosine = float(np.dot(dz[t], dz[t + 1]) / den)
            if norms[t] >= q_large:
                large.append(cosine)
            elif norms[t] <= q_small:
                small.append(cosine)
    return {
        "large_mean": float(np.mean(large)) if large else float("nan"),
        "small_mean": float(np.mean(small)) if small else float("nan"),
        "difference": float(np.mean(large) - np.mean(small)) if large and small else float("nan"),
        "n_large": len(large),
        "n_small": len(small),
    }


def _select_primary_lag(curve: pd.DataFrame, requested: int) -> int:
    valid = curve.dropna(subset=["cohen_d"])
    valid = valid[(valid["n_large"] >= 20) & (valid["n_small"] >= 20)]
    if valid.empty:
        return int(curve["lag"].max())
    if requested in set(valid["lag"].astype(int)):
        return int(requested)
    return int(valid["lag"].max())


def persistence_shuffle_null(
    trajectories: Sequence[np.ndarray], cfg: Dict[str, Any], primary_lag: int
) -> Dict[str, Any]:
    rng = np.random.default_rng(int(cfg["seed"]) + 1001)
    vals = []
    for _ in range(int(cfg["n_shuffle"])):
        shuffled = [z[rng.permutation(len(z))] for z in trajectories]
        curve = persistence_curve(shuffled, cfg)
        row = curve[curve["lag"] == primary_lag]
        if len(row) and np.isfinite(row.iloc[0]["cohen_d"]):
            vals.append(float(row.iloc[0]["cohen_d"]))
    arr = np.asarray(vals, dtype=float)
    mean = float(np.mean(arr)) if len(arr) else float("nan")
    sd = float(np.std(arr)) if len(arr) else float("nan")
    lo, hi = _percentile_ci(arr)
    return {"mean": mean, "sd": sd, "ci_lo": lo, "ci_hi": hi, "values": arr}


def metric_bundle(
    trajectories: Sequence[np.ndarray],
    records: Sequence[Sequence[Dict[str, Any]]],
    hashes: Sequence[str],
    cfg: Dict[str, Any],
    primary_lag: Optional[int] = None,
) -> Dict[str, float]:
    df = build_transition_dataframe(trajectories, records, hashes, cfg)
    rho = _safe_spearman(df["latent_step"], df["code_jaccard_distance"])
    beta = standardized_jaccard_beta(df)
    curve = persistence_curve(trajectories, cfg)
    lag = primary_lag or _select_primary_lag(curve, int(cfg["primary_lag"]))
    prow = curve[curve["lag"] == lag].iloc[0]
    direction = directionality_effect(trajectories, cfg)
    return {
        "n_transitions": int(len(df)),
        "rho_jaccard": rho,
        "beta_jaccard": beta,
        "primary_lag": int(lag),
        "persistence_gap": float(prow["gap"]),
        "persistence_d": float(prow["cohen_d"]),
        "direction_large": direction["large_mean"],
        "direction_small": direction["small_mean"],
        "direction_difference": direction["difference"],
    }


def bootstrap_metric_bundle(
    trajectories: Sequence[np.ndarray],
    records: Sequence[Sequence[Dict[str, Any]]],
    hashes: Sequence[str],
    cfg: Dict[str, Any],
    primary_lag: int,
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(int(cfg["seed"]) + 2002)
    keys = ["rho_jaccard", "beta_jaccard", "persistence_d", "direction_difference"]
    vals = {k: [] for k in keys}
    n = len(trajectories)
    for _ in range(int(cfg["n_bootstrap"])):
        idx = rng.integers(0, n, size=n)
        z_b = [trajectories[i] for i in idx]
        r_b = [records[i] for i in idx]
        h_b = [f"{hashes[i]}_{j}" for j, i in enumerate(idx)]
        try:
            m = metric_bundle(z_b, r_b, h_b, cfg, primary_lag=primary_lag)
            for k in keys:
                vals[k].append(m[k])
        except Exception:
            continue
    return {k: _percentile_ci(v) for k, v in vals.items()}


def paired_bootstrap_contrast(
    a_traj: Sequence[np.ndarray],
    b_traj: Sequence[np.ndarray],
    records: Sequence[Sequence[Dict[str, Any]]],
    hashes: Sequence[str],
    cfg: Dict[str, Any],
    primary_lag: int,
) -> Dict[str, Tuple[float, float, float]]:
    rng = np.random.default_rng(int(cfg["seed"]) + 3003)
    keys = ["rho_jaccard", "beta_jaccard", "persistence_d", "direction_difference"]
    observed_a = metric_bundle(a_traj, records, hashes, cfg, primary_lag)
    observed_b = metric_bundle(b_traj, records, hashes, cfg, primary_lag)
    diffs = {k: [] for k in keys}
    n = len(a_traj)
    for _ in range(int(cfg["n_bootstrap"])):
        idx = rng.integers(0, n, size=n)
        r_b = [records[i] for i in idx]
        h_b = [f"{hashes[i]}_{j}" for j, i in enumerate(idx)]
        try:
            ma = metric_bundle([a_traj[i] for i in idx], r_b, h_b, cfg, primary_lag)
            mb = metric_bundle([b_traj[i] for i in idx], r_b, h_b, cfg, primary_lag)
            for k in keys:
                diffs[k].append(ma[k] - mb[k])
        except Exception:
            continue
    out = {}
    for k in keys:
        lo, hi = _percentile_ci(diffs[k])
        out[k] = (float(observed_a[k] - observed_b[k]), lo, hi)
    return out




def make_pdf(
    metrics_df: pd.DataFrame,
    curves_df: pd.DataFrame,
    contrasts_df: pd.DataFrame,
    history_df: pd.DataFrame,
    out_path: str,
) -> None:
    with PdfPages(out_path) as pdf:
        if not history_df.empty:
            fig, ax = plt.subplots(figsize=(8, 4.8))
            for name, g in history_df.groupby("variant"):
                ax.plot(g["epoch"], g["validation_bce"], label=name)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Validation masked BCE")
            ax.set_title("Matched-control training curves")
            ax.legend(fontsize=8)
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        for metric, label in [
            ("rho_jaccard", "Spearman rho(step, code Jaccard)"),
            ("beta_jaccard", "Standardized Jaccard beta"),
            ("persistence_d", "Persistence Cohen's d"),
            ("direction_difference", "Post-update cosine: large - small"),
        ]:
            fig, ax = plt.subplots(figsize=(8, 4.8))
            d = metrics_df.dropna(subset=[metric])
            ax.bar(d["variant"], d[metric])
            ax.axhline(0, linewidth=0.8)
            ax.set_ylabel(label)
            ax.set_title(label + " across controls")
            ax.tick_params(axis="x", rotation=20)
            plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        for name, g in curves_df.groupby("variant"):
            ax.plot(g["lag"], g["cohen_d"], marker="o", label=name)
        ax.axhline(0, linewidth=0.8)
        ax.set_xlabel("Lag after transition")
        ax.set_ylabel("Large-vs-small displacement Cohen's d")
        ax.set_title("Persistence effect across future lags")
        ax.legend(fontsize=8)
        plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

        if not contrasts_df.empty:
            for comparison, g in contrasts_df.groupby("comparison"):
                fig, ax = plt.subplots(figsize=(8, 4.8))
                y = np.arange(len(g))
                vals = g["difference"].to_numpy()
                lo = g["ci_lo"].to_numpy()
                hi = g["ci_hi"].to_numpy()
                ax.errorbar(vals, y, xerr=[vals - lo, hi - vals], fmt="o")
                ax.axvline(0, linewidth=0.8)
                ax.set_yticks(y)
                ax.set_yticklabels(g["metric"])
                ax.set_xlabel("A - B")
                ax.set_title(comparison)
                plt.tight_layout(); pdf.savefig(fig); plt.close(fig)


def write_latex_table(metrics_df: pd.DataFrame, path: str) -> None:
    order = [
        "paper_full",
        "graph_gru",
        "graph_reset",
        "graph_gru_inference_reset",
        "bag_gru",
    ]
    d = metrics_df.set_index("variant").reindex([x for x in order if x in set(metrics_df["variant"])])
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & $\rho_J$ & $\beta_J$ & Persistence $d$ & $\Delta$ cosine \\",
        r"\midrule",
    ]
    labels = {
        "paper_full": "Full GAT--GRU",
        "graph_gru": "Matched graph--GRU",
        "graph_reset": "Graph, reset GRU",
        "graph_gru_inference_reset": "Graph--GRU, reset at test",
        "bag_gru": "Bag-of-codes--GRU",
    }
    for name, row in d.iterrows():
        lines.append(
            f"{labels.get(name, name)} & {row['rho_jaccard']:.3f} & "
            f"{row['beta_jaccard']:.3f} & {row['persistence_d']:.3f} & "
            f"{row['direction_difference']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _contrast_reading(row: pd.Series, positive_means: str, null_means: str) -> str:
    if row["ci_lo"] > 0:
        return positive_means
    if row["ci_hi"] < 0:
        return "opposite direction: " + null_means
    return "no clear difference; " + null_means


def write_summary(
    path: str,
    metrics_df: pd.DataFrame,
    contrasts_df: pd.DataFrame,
    split_source: str,
    extraction_info: Dict[str, Any],
) -> None:
    def metric(variant: str, key: str) -> float:
        row = metrics_df[metrics_df["variant"] == variant]
        return float(row.iloc[0][key]) if len(row) else float("nan")

    with open(path, "w", encoding="utf-8") as f:
        f.write("RECURRENT-HISTORY + NON-GRAPH CONTROLS — SUMMARY\n")
        f.write("=" * 68 + "\n\n")
        f.write(f"Split: {split_source}\n")
        f.write(
            f"Exact pooled GRU inputs recovered for "
            f"{extraction_info.get('hook_success_patients', 0)} patients; "
            f"post-GAT mean fallback for {extraction_info.get('fallback_patients', 0)}.\n\n"
        )

        f.write("PRIMARY VARIANT METRICS\n")
        f.write("-----------------------\n")
        for _, r in metrics_df.iterrows():
            f.write(
                f"{r['variant']:28s} rho_J={r['rho_jaccard']:+.4f}  "
                f"beta_J={r['beta_jaccard']:+.4f}  "
                f"persist_d={r['persistence_d']:+.4f}  "
                f"dir_diff={r['direction_difference']:+.4f}  "
                f"shuffle_z={r['persistence_shuffle_z']:+.2f}\n"
            )

        f.write("\nE1 — RECURRENT HISTORY\n")
        f.write("----------------------\n")
        e1 = contrasts_df[contrasts_df["comparison"] == "E1 graph_gru - graph_reset"]
        for _, r in e1.iterrows():
            f.write(
                f"{r['metric']:24s} diff={r['difference']:+.4f} "
                f"CI=[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}]\n"
            )
        pr = e1[e1["metric"] == "persistence_d"]
        if len(pr) and pr.iloc[0]["ci_lo"] > 0:
            f.write(
                "VERDICT: persistence is stronger with ordered recurrent history. "
                "This attributes the effect to learned recurrent processing rather "
                "than encounter-level graph geometry alone.\n"
            )
        else:
            f.write(
                "VERDICT: persistence does not clearly exceed the matched reset model. "
                "Do not attribute it specifically to recurrent memory.\n"
            )

        f.write("\nE2 — NON-GRAPH BAG-OF-CODES BASELINE\n")
        f.write("------------------------------------\n")
        e2 = contrasts_df[contrasts_df["comparison"] == "E2 graph_gru - bag_gru"]
        for _, r in e2.iterrows():
            f.write(
                f"{r['metric']:24s} diff={r['difference']:+.4f} "
                f"CI=[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}]\n"
            )
        sem = e2[e2["metric"].isin(["rho_jaccard", "beta_jaccard"])]
        if len(sem) and bool((sem["ci_lo"] > 0).all()):
            f.write(
                "VERDICT: the graph-derived encounter representation adds semantic "
                "calibration beyond the simple bag-of-codes recurrent baseline.\n"
            )
        else:
            f.write(
                "VERDICT: the graph model does not clearly outperform the bag-of-codes "
                "baseline on semantic calibration. Frame the effect as code-set/update "
                "calibration, not as graph-specific.\n"
            )

        f.write("\nMETHOD BOUNDARY\n")
        f.write("---------------\n")
        f.write(
            "These are matched frozen-encoder controls. graph_gru and graph_reset "
            "share the same graph inputs and architecture; bag_gru replaces the graph "
            "input with an unordered multi-hot code set. They do not constitute a full "
            "end-to-end retraining of the original VGAE.\n"
        )




def main() -> None:
    set_all_seeds(int(CONFIG["seed"]))
    pipeline_path = _resolve_pipeline(CONFIG)
    pipe = _load_module(pipeline_path, "reviewer_pipeline")

    pipe_cfg = dict(pipe.CONFIG)
    if hasattr(pipe, "apply_active_model_to_config"):
        pipe_cfg = pipe.apply_active_model_to_config(pipe_cfg)
    if CONFIG.get("max_patients") is not None:
        pipe_cfg["max_patients"] = CONFIG["max_patients"]
    pipe_cfg["min_encounters"] = CONFIG["min_encounters"]
    pipe_cfg["max_trajectory_length"] = CONFIG["max_trajectory_length"]

    base_output = pipe_cfg.get("output_dir", "dynamics_analysis_output")
    out_dir = ensure_dir(os.path.join(base_output, CONFIG["output_subdir"]))
    checkpoint_dir = ensure_dir(os.path.join(out_dir, "checkpoints"))
    cache_path = os.path.join(out_dir, "matched_control_feature_cache.pt")

    log_path = os.path.join(out_dir, "run_log.txt")
    original_stdout = sys.stdout
    log_handle = open(log_path, "w", encoding="utf-8")

    class Tee:
        def write(self, s):
            original_stdout.write(s)
            log_handle.write(s)
        def flush(self):
            original_stdout.flush(); log_handle.flush()

    sys.stdout = Tee()

    try:
        banner("RECURRENT-HISTORY AND NON-GRAPH CONTROL EXPERIMENTS")
        print(f"  pipeline:                {pipeline_path}")
        print(f"  output:                  {out_dir}")
        print(f"  seed:                    {CONFIG['seed']}")

        if os.path.isfile(cache_path) and not CONFIG["rebuild_feature_cache"]:
            banner("LOADING FEATURE CACHE")
            sequences, vocab, extraction_info = load_feature_cache(cache_path)
            print(f"  loaded {len(sequences)} patients from {cache_path}")
            model = dataset = original_device = model_cfg = data_path = None
        else:
            model, dataset, original_device, model_cfg, data_path = _pipeline_load_model_and_data(
                pipe, pipe_cfg
            )
            sequences, vocab, extraction_info = extract_patient_sequences(
                pipe, model, dataset, original_device, pipe_cfg, CONFIG
            )
            if CONFIG["save_feature_cache"]:
                save_feature_cache(cache_path, sequences, vocab, extraction_info)
                print(f"  saved feature cache:     {cache_path}")

        train_idx, val_idx, test_idx, split_source = split_patient_indices(sequences, CONFIG)
        banner("STEP 2 · PATIENT-LEVEL SPLIT")
        print(f"  split source:            {split_source}")
        print(f"  train patients:          {len(train_idx)}")
        print(f"  validation patients:     {len(val_idx)}")
        print(f"  held-out patients:       {len(test_idx)}")

        split_rows = []
        train_set = set(train_idx)
        val_set = set(val_idx)
        for i, s in enumerate(sequences):
            split_label = "train" if i in train_set else "validation" if i in val_set else "heldout"
            split_rows.append(
                {
                    "patient_hash": s.patient_hash,
                    "split": split_label,
                    "n_encounters": len(s.records),
                    "graph_input_source": s.graph_input_source,
                }
            )
        split_df = pd.DataFrame(split_rows)
        split_df.to_csv(os.path.join(out_dir, "E_split_manifest.csv"), index=False)

        device = resolve_device(CONFIG["device"])
        print(f"  control-model device:    {device}")

        variants = {
            "graph_gru": {"input_kind": "graph", "history_mode": "ordered"},
            "graph_reset": {"input_kind": "graph", "history_mode": "reset"},
            "bag_gru": {"input_kind": "bag", "history_mode": "ordered"},
        }

        models: Dict[str, SequenceReconstructionModel] = {}
        histories = []
        reconstruction_metrics: Dict[str, Dict[str, float]] = {}
        for name, spec in variants.items():
            m, h, rm = train_variant(
                name,
                sequences,
                train_idx,
                val_idx,
                test_idx,
                spec["input_kind"],
                spec["history_mode"],
                CONFIG,
                device,
                checkpoint_dir,
            )
            models[name] = m
            histories.append(h)
            reconstruction_metrics[name] = rm
        history_df = pd.concat(histories, ignore_index=True)
        history_df.to_csv(os.path.join(out_dir, "D_training_history.csv"), index=False)

        banner("STEP 3 · EXTRACTING HELD-OUT LATENT TRAJECTORIES")
        variant_test: Dict[str, List[np.ndarray]] = {}
        variant_train: Dict[str, List[np.ndarray]] = {}
        for name, spec in variants.items():
            variant_train[name] = extract_probe_latents(
                models[name], sequences, train_idx, spec["input_kind"], device, CONFIG
            )
            variant_test[name] = extract_probe_latents(
                models[name], sequences, test_idx, spec["input_kind"], device, CONFIG
            )
            print(f"  {name:<20} train={len(variant_train[name])} test={len(variant_test[name])}")

        if CONFIG["include_inference_reset_sensitivity"]:
            variant_train["graph_gru_inference_reset"] = extract_probe_latents(
                models["graph_gru"], sequences, train_idx, "graph", device, CONFIG,
                force_history_mode="reset",
            )
            variant_test["graph_gru_inference_reset"] = extract_probe_latents(
                models["graph_gru"], sequences, test_idx, "graph", device, CONFIG,
                force_history_mode="reset",
            )

        variant_train["paper_full"] = [sequences[i].paper_z for i in train_idx]
        variant_test["paper_full"] = [sequences[i].paper_z for i in test_idx]

        if CONFIG["standardize_latents"]:
            for name in list(variant_test):
                mean, sd = fit_latent_standardizer(variant_train[name])
                variant_train[name] = apply_latent_standardizer(variant_train[name], mean, sd)
                variant_test[name] = apply_latent_standardizer(variant_test[name], mean, sd)

        test_records = [sequences[i].records for i in test_idx]
        test_hashes = [sequences[i].patient_hash for i in test_idx]

        banner("STEP 4 · DYNAMICS METRICS AND NULLS")
        metrics_rows = []
        curve_frames = []
        bootstrap_cis: Dict[str, Any] = {}
        for name, trajs in variant_test.items():
            print(f"  evaluating {name} ...", flush=True)
            bundle = metric_bundle(trajs, test_records, test_hashes, CONFIG)
            curve = persistence_curve(trajs, CONFIG)
            primary_lag = int(bundle["primary_lag"])
            null = persistence_shuffle_null(trajs, CONFIG, primary_lag)
            observed_d = float(bundle["persistence_d"])
            shuffle_z = (
                (observed_d - null["mean"]) / (null["sd"] + 1e-9)
                if np.isfinite(null["sd"])
                else float("nan")
            )
            cis = bootstrap_metric_bundle(
                trajs, test_records, test_hashes, CONFIG, primary_lag
            )
            bootstrap_cis[name] = cis
            rm = reconstruction_metrics.get(name, {})
            metrics_rows.append(
                {
                    "variant": name,
                    "n_patients": len(trajs),
                    **bundle,
                    "rho_ci_lo": cis["rho_jaccard"][0],
                    "rho_ci_hi": cis["rho_jaccard"][1],
                    "beta_ci_lo": cis["beta_jaccard"][0],
                    "beta_ci_hi": cis["beta_jaccard"][1],
                    "persistence_d_ci_lo": cis["persistence_d"][0],
                    "persistence_d_ci_hi": cis["persistence_d"][1],
                    "direction_diff_ci_lo": cis["direction_difference"][0],
                    "direction_diff_ci_hi": cis["direction_difference"][1],
                    "persistence_shuffle_mean": null["mean"],
                    "persistence_shuffle_sd": null["sd"],
                    "persistence_shuffle_ci_lo": null["ci_lo"],
                    "persistence_shuffle_ci_hi": null["ci_hi"],
                    "persistence_shuffle_z": shuffle_z,
                    "test_reconstruction_bce": rm.get("bce", np.nan),
                    "test_topk_set_jaccard": rm.get("topk_set_jaccard", np.nan),
                    "n_parameters": rm.get("n_parameters", np.nan),
                }
            )
            curve.insert(0, "variant", name)
            curve_frames.append(curve)

        metrics_df = pd.DataFrame(metrics_rows)
        curves_df = pd.concat(curve_frames, ignore_index=True)
        metrics_df.to_csv(os.path.join(out_dir, "A_variant_metrics.csv"), index=False)
        curves_df.to_csv(os.path.join(out_dir, "B_persistence_curves.csv"), index=False)

        banner("STEP 5 · PAIRED PATIENT-BOOTSTRAP CONTRASTS")
        comparisons = [
            ("E1 graph_gru - graph_reset", "graph_gru", "graph_reset"),
            ("E2 graph_gru - bag_gru", "graph_gru", "bag_gru"),
        ]
        contrast_rows = []
        primary_lag = int(
            metrics_df.loc[metrics_df["variant"] == "graph_gru", "primary_lag"].iloc[0]
        )
        for label, a, b in comparisons:
            print(f"  {label}")
            result = paired_bootstrap_contrast(
                variant_test[a],
                variant_test[b],
                test_records,
                test_hashes,
                CONFIG,
                primary_lag,
            )
            for metric_name, (estimate, lo, hi) in result.items():
                contrast_rows.append(
                    {
                        "comparison": label,
                        "model_a": a,
                        "model_b": b,
                        "metric": metric_name,
                        "difference": estimate,
                        "ci_lo": lo,
                        "ci_hi": hi,
                    }
                )
                print(
                    f"    {metric_name:<24} {estimate:+.4f} "
                    f"CI=[{lo:+.4f},{hi:+.4f}]"
                )
        contrasts_df = pd.DataFrame(contrast_rows)
        contrasts_df.to_csv(os.path.join(out_dir, "C_pairwise_contrasts.csv"), index=False)

        pdf_path = os.path.join(out_dir, "recurrent_nongraph_controls.pdf")
        make_pdf(metrics_df, curves_df, contrasts_df, history_df, pdf_path)

        latex_path = os.path.join(out_dir, "paper_ready_table.tex")
        write_latex_table(metrics_df, latex_path)

        summary_path = os.path.join(out_dir, "recurrent_nongraph_summary.txt")
        write_summary(
            summary_path,
            metrics_df,
            contrasts_df,
            split_source,
            extraction_info,
        )

        result_obj = {
            "config": CONFIG,
            "pipeline_path": pipeline_path,
            "pipeline_config": pipe_cfg,
            "split_source": split_source,
            "extraction_info": extraction_info,
            "variant_metrics": metrics_df.to_dict(orient="records"),
            "pairwise_contrasts": contrasts_df.to_dict(orient="records"),
            "reconstruction_metrics": reconstruction_metrics,
            "files": {
                "metrics_csv": os.path.join(out_dir, "A_variant_metrics.csv"),
                "curves_csv": os.path.join(out_dir, "B_persistence_curves.csv"),
                "contrasts_csv": os.path.join(out_dir, "C_pairwise_contrasts.csv"),
                "training_csv": os.path.join(out_dir, "D_training_history.csv"),
                "split_csv": os.path.join(out_dir, "E_split_manifest.csv"),
                "pdf": pdf_path,
                "summary": summary_path,
                "latex": latex_path,
            },
        }
        json_path = os.path.join(out_dir, "recurrent_nongraph_results.json")
        write_json(json_path, result_obj)

        banner("DONE")
        print(f"  metrics:                 {result_obj['files']['metrics_csv']}")
        print(f"  contrasts:               {result_obj['files']['contrasts_csv']}")
        print(f"  summary:                 {summary_path}")
        print(f"  paper-ready table:       {latex_path}")
        print(f"  PDF:                     {pdf_path}")
        print(f"  full JSON:               {json_path}")

    finally:
        sys.stdout = original_stdout
        log_handle.close()


if __name__ == "__main__":
    main()
