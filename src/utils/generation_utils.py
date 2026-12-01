from grakel.kernels import WeisfeilerLehman
from grakel.kernels import ShortestPath
import networkx as nx
import numpy as np
from collections import defaultdict, deque
import os
import json
from tqdm import tqdm
from collections import Counter
from src.utils.animate_graph_generation import create_generation_animation_for_patient

"""
clean_encounter_nodes.py

Removes nodes with invalid/unrecognised codes from patient JSON graphs.
Rules:
  - A code is INVALID if it matches none of the known systems:
      ICD-10   : starts with a letter followed by digits  (e.g. C43.5, I10, M80.58)
      OPS      : starts with digit-hyphen pattern          (e.g. 5-631, 8-831.0, 1-275)
      SNOMED   : pure digits, length >= 6                  (e.g. 116863004)
  - Codes like "21_050201", "21_01", "010101" do NOT match -> removed
  - If removing a node would leave its encounter EMPTY,
    keep the node (the last code in an encounter is protected).
  - After cleaning, encounters that only connect to other encounters
    are removed (existing logic).
  - Patients with <10 nodes or <2 encounters are dropped entirely.

Usage:
    python clean_encounter_nodes.py \
        --input_folder  ../data/paris/raw \
        --output_folder ../data/paris_clean/raw
"""

import os
import re
import json
import argparse
from tqdm import tqdm
from collections import defaultdict



_INVALID = re.compile(r'^\d+_')


def is_valid_code(code: str) -> bool:
    """Return False only for codes matching the known-bad pattern digit(s)_..."""
    if not code or not isinstance(code, str):
        return False
    return not _INVALID.match(code.strip())



def build_encounter_to_nodes(nodes, edges):
    """
    Returns dict: encounter_key -> set of non-Encounter node keys
    that are directly connected to it.
    """
    enc_keys = {n['key'] for n in nodes if n['key'].startswith('Encounter:')}
    enc_to_nodes = defaultdict(set)

    for edge in edges:
        src, tgt = edge['source'], edge['target']
        if src in enc_keys and not tgt.startswith('Encounter:'):
            enc_to_nodes[src].add(tgt)
        elif tgt in enc_keys and not src.startswith('Encounter:'):
            enc_to_nodes[tgt].add(src)

    return enc_to_nodes



def remove_invalid_nodes(nodes, edges):
    """
    Remove nodes whose code is invalid.
    Protection: if an encounter would become empty, keep its last remaining node.

    Returns cleaned (nodes, edges), and counts of removed / protected nodes.
    """
    node_code = {}
    for node in nodes:
        code = node.get('attributes', {}).get('code', '')
        node_code[node['key']] = code

    invalid_keys = set()
    for node in nodes:
        key = node['key']
        if not key.startswith('Condition:'):
            continue
        code = node_code.get(key, '')
        if not is_valid_code(code):
            invalid_keys.add(key)

    if not invalid_keys:
        return nodes, edges, 0, 0

    enc_to_nodes = build_encounter_to_nodes(nodes, edges)

    protected_keys = set()
    for enc_key, connected in enc_to_nodes.items():
        valid_in_enc = connected - invalid_keys
        if not valid_in_enc and connected:
            keep = sorted(connected)[0]
            protected_keys.add(keep)

    actually_removed = invalid_keys - protected_keys

    cleaned_nodes = [n for n in nodes if n['key'] not in actually_removed]
    cleaned_edges = [e for e in edges
                     if e['source'] not in actually_removed
                     and e['target'] not in actually_removed]

    return cleaned_nodes, cleaned_edges, len(actually_removed), len(protected_keys)



def remove_dangling_encounters(nodes, edges):
    """
    Iteratively remove Encounter nodes whose only neighbours
    are also Encounter nodes (they carry no medical content).
    """
    node_type = {}
    for node in nodes:
        label = node['attributes'].get('label', '')
        node_type[node['key']] = label.split(':')[0]

    while True:
        neighbors = defaultdict(set)
        for edge in edges:
            src, tgt = edge['source'], edge['target']
            neighbors[src].add(tgt)
            neighbors[tgt].add(src)

        to_remove = set()
        for node in nodes:
            key = node['key']
            if node_type.get(key) != 'Encounter':
                continue
            nbrs = neighbors[key]
            if nbrs and all(node_type.get(n, '') == 'Encounter' for n in nbrs):
                to_remove.add(key)

        if not to_remove:
            break

        nodes = [n for n in nodes if n['key'] not in to_remove]
        edges = [e for e in edges
                 if e['source'] not in to_remove
                 and e['target'] not in to_remove]

    return nodes, edges



def clean_encounter_nodes(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    files = [f for f in os.listdir(input_folder) if f.endswith('.json')]

    stats = {
        'total': len(files),
        'saved': 0,
        'dropped_too_small': 0,
        'dropped_too_few_encounters': 0,
        'nodes_removed': 0,
        'nodes_protected': 0,
    }

    for filename in tqdm(files, desc="Cleaning patients"):
        path = os.path.join(input_folder, filename)
        with open(path, 'r') as f:
            data = json.load(f)

        nodes = data.get('nodes', [])
        edges = data.get('edges', [])

        nodes, edges, n_removed, n_protected = remove_invalid_nodes(nodes, edges)
        stats['nodes_removed'] += n_removed
        stats['nodes_protected'] += n_protected

        nodes, edges = remove_dangling_encounters(nodes, edges)

        if len(nodes) < 10:
            stats['dropped_too_small'] += 1
            continue

        enc_count = sum(1 for n in nodes if n['key'].startswith('Encounter:'))
        if enc_count < 2:
            stats['dropped_too_few_encounters'] += 1
            continue

        data['nodes'] = nodes
        data['edges'] = edges

        out_path = os.path.join(output_folder, filename)
        with open(out_path, 'w') as f:
            json.dump(data, f, indent=2)

        stats['saved'] += 1

    print("\n" + "=" * 60)
    print("CLEANING COMPLETE")
    print("=" * 60)
    print(f"  Total patients        : {stats['total']}")
    print(f"  Saved                 : {stats['saved']}")
    print(f"  Dropped (too small)   : {stats['dropped_too_small']}")
    print(f"  Dropped (few encs)    : {stats['dropped_too_few_encounters']}")
    print(f"  Nodes removed         : {stats['nodes_removed']}")
    print(f"  Nodes protected       : {stats['nodes_protected']}  "
          f"(last code in encounter, kept despite invalid code)")
    print("=" * 60)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_folder',  required=True,
                        help='Folder with raw patient JSON files')
    parser.add_argument('--output_folder', required=True,
                        help='Folder to write cleaned JSON files')
    args = parser.parse_args()

    clean_encounter_nodes(args.input_folder, args.output_folder)
def clean_encounter_nodes_depr(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for filename in tqdm(os.listdir(input_folder), desc="Processing JSON files"):
        if not filename.endswith('.json'):
            continue

        file_path = os.path.join(input_folder, filename)
        with open(file_path, 'r') as f:
            data = json.load(f)

        nodes = data.get('nodes', [])
        edges = data.get('edges', [])

        node_type = {}
        for node in nodes:
            label = node['attributes'].get('label', '')
            node_type[node['key']] = label.split(':')[0]

        neighbors = {node['key']: set() for node in nodes}
        for edge in edges:
            src = edge['source']
            tgt = edge['target']
            neighbors[src].add(tgt)
            neighbors[tgt].add(src)

        to_remove_nodes = set()
        for node in nodes:
            key = node['key']
            if node_type[key] != 'Encounter':
                continue
            if all(node_type.get(nbr, '') == 'Encounter' for nbr in neighbors[key]):
                to_remove_nodes.add(key)

        nodes = [n for n in nodes if n['key'] not in to_remove_nodes]
        edges = [e for e in edges if e['source'] not in to_remove_nodes and e['target'] not in to_remove_nodes]

        if len(nodes) < 10:
            continue

        encounter_count = sum(1 for n in nodes if n['key'].startswith('Encounter:'))
        if encounter_count < 2:
            continue

        data['nodes'] = nodes
        data['edges'] = edges

        output_path = os.path.join(output_folder, filename)
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)



def generate_graph_sequence_from_latent(model, data_batch, context, random_sample=False, dataset=None):
    model.eval()
    device = next(model.parameters()).device
    data_batch = data_batch.to(device)

    with torch.no_grad():
        if not random_sample:
            mu_q_pool, logstd_q_pool, mu_q_local, logstd_q_local = model.encoder(
                data_batch.x, data_batch.edge_index, data_batch, data_batch.batch, context, dataset
            )
            z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)
        else:
            latent_dim = model.encoder.latent_dim
            number_of_nodes = data_batch.x.shape[0]
            z_pool = torch.randn(number_of_nodes, latent_dim).to(device)

        generated_sequences_per_data_batch = []

        for graph_counter_id, graph_id in enumerate(data_batch.meta_id):
            data_object_single = data_batch[graph_counter_id]

            label_vector_per_encounter = dataset.meta[graph_id.item()]["y_hat_batch_all_encs"]


            node_type_sequence = []
            edge_sequence = []
            node_offset = 0

            h_prev = model.init_mlp(z_pool[graph_counter_id])
            for encounter_name, encounter_label_vector in label_vector_per_encounter.items():
                z_t = model.z_mlp(h_prev)
                pred_logits = model.label_mlp(h_prev)
                probs = torch.sigmoid(pred_logits).squeeze()

                num_nodes = int(data_object_single.num_nodes)
                topk_vals, topk_idx = probs.topk(num_nodes)
                node_types_per_encounter = torch.zeros_like(probs, dtype=torch.int)
                node_types_per_encounter[topk_idx] = 1
                node_type_sequence.append(node_types_per_encounter.cpu())

                h_t, _ = model.dec_gru(z_t.unsqueeze(0).unsqueeze(0),
                                       h_prev.unsqueeze(0).unsqueeze(0))
                h_prev = h_t.squeeze(0).squeeze(0)

                central_node = node_offset
                for n in range(1, num_nodes):
                    edge_sequence.append(torch.tensor([[central_node, node_offset + n]]))

            all_edges = torch.cat(edge_sequence, dim=1)
            generated_sequences_per_data_batch.append(node_type_sequence)

    return all_edges, generated_sequences_per_data_batch


def generate_graph_sequence_from_latent_new_vibe(model, data_batch, context, random_sample=False, dataset=None,
                                                       max_encounters=50):
    """
    DEBUG VERSION - Shows exactly what happens during generation
    """
    model.eval()
    device = next(model.parameters()).device
    data_batch = data_batch.to(device)

    with torch.no_grad():
        if not random_sample:
            mu_q_pool, logstd_q_pool, mu_q_local, logstd_q_local = model.encoder(
                data_batch.x, data_batch.edge_index, data_batch, data_batch.batch, context, dataset
            )
            z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)
        else:
            latent_dim = model.encoder.latent_dim
            batch_size = data_batch.num_graphs
            z_pool = torch.randn(batch_size, latent_dim).to(device)

        print(f"z_pool shape: {z_pool.shape}")
        print(f"Batch size: {data_batch.num_graphs}")

        graphs_sequence_batch = []

        for graph_counter_id, graph_id in enumerate(data_batch.meta_id):
            print(f"\n{'=' * 60}")
            print(f"Processing Graph {graph_counter_id} (ID: {graph_id.item()})")
            print(f"{'=' * 60}")

            data_object_single = data_batch[graph_counter_id]
            label_vectors_per_encounter = dataset.meta[graph_id.item()]["y_hat_batch_all_encs"]

            print(f"Ground truth encounters: {len(label_vectors_per_encounter)}")

            encounter_graphs = []

            h_prev = model.init_mlp(z_pool[graph_counter_id])
            print(f"h_prev shape after init: {h_prev.shape}")
            print(f"h_prev stats: min={h_prev.min():.4f}, max={h_prev.max():.4f}, mean={h_prev.mean():.4f}")

            encounter_idx = 0
            while encounter_idx < max_encounters:
                print(f"\n--- Encounter {encounter_idx} ---")

                node_type_logits = model.node_type_mlp(h_prev)
                print(f"node_type_logits: {node_type_logits.detach().cpu().numpy()}")

                node_type_probs = torch.softmax(node_type_logits, dim=-1)
                print(f"node_type_probs: {node_type_probs.detach().cpu().numpy()}")

                predicted_type = torch.argmax(node_type_probs)
                print(f"predicted_type: {predicted_type.item()} ({'Encounter' if predicted_type == 0 else 'END'})")




                p_end = model.compute_hazard(h_prev, encounter_idx + 1)
                if torch.rand(1).item() < p_end:
                    break


                x_node = model.decoder_step_token.unsqueeze(0)

                print(f"x_node shape: {x_node.shape}")

                h_t, _ = model.dec_gru(
                    x_node.unsqueeze(0),
                    h_prev.unsqueeze(0).unsqueeze(0)
                )
                print(f"h_t shape after GRU: {h_t.shape}")
                print(f"h_t BEFORE LayerNorm: min={h_t.min():.4f}, max={h_t.max():.4f}")

                h_t = model.dec_gru_norm(h_t)
                print(f"h_t AFTER LayerNorm: min={h_t.min():.4f}, max={h_t.max():.4f}")

                h_t_squeezed = h_t.squeeze(0).squeeze(0)
                print(f"h_t_squeezed shape: {h_t_squeezed.shape}")
                print(f"h_prev (squeezed): min={h_prev.min():.4f}, max={h_prev.max():.4f}")

                pred_logits = model.label_mlp(h_t_squeezed)
                print(f"pred_logits shape: {pred_logits.shape}")
                print(
                    f"pred_logits stats: min={pred_logits.min():.4f}, max={pred_logits.max():.4f}, mean={pred_logits.mean():.4f}")

                probs = torch.sigmoid(pred_logits).squeeze()
                print(f"probs shape: {probs.shape}")
                print(f"probs stats: min={probs.min():.4f}, max={probs.max():.4f}, mean={probs.mean():.4f}")
                print(f"probs > 0.5: {(probs > 0.5).sum().item()} nodes")
                print(f"probs > 0.3: {(probs > 0.3).sum().item()} nodes")
                print(f"probs > 0.1: {(probs > 0.1).sum().item()} nodes")

                if encounter_idx < len(label_vectors_per_encounter):
                    encounter_label_vector = list(label_vectors_per_encounter.values())[encounter_idx]
                    num_nodes_gt = len(torch.nonzero(encounter_label_vector))
                    num_nodes = max(1, num_nodes_gt)
                    print(f"Using ground truth num_nodes: {num_nodes} (from {num_nodes_gt})")
                else:
                    num_nodes_threshold = len(torch.nonzero(probs > 0.5))
                    if num_nodes_threshold == 0:
                        num_nodes = min(5, len(probs))
                        print(f"No nodes above threshold, using fallback: {num_nodes}")
                    else:
                        num_nodes = num_nodes_threshold
                        print(f"Using threshold-based num_nodes: {num_nodes}")

                topk_vals, topk_idx = probs.topk(num_nodes)
                print(f"Top-{num_nodes} values: {topk_vals.detach().cpu().numpy()}")
                print(f"Top-{num_nodes} indices: {topk_idx.detach().cpu().numpy()}")

                node_types = torch.zeros_like(probs, dtype=torch.int)
                node_types[topk_idx] = 1
                print(f"Selected {node_types.sum().item()} nodes")

                edge_list = []
                for n in range(1, num_nodes):
                    edge_list.append(torch.tensor([[0], [n]], dtype=torch.long))

                edges = torch.cat(edge_list, dim=1) if edge_list else torch.empty((2, 0), dtype=torch.long)
                print(f"Created {edges.shape[1]} edges")

                encounter_graphs.append((edges, node_types.cpu()))

                h_prev = h_t.squeeze(0).squeeze(0)
                print(
                    f"h_prev updated, stats: min={h_prev.min():.4f}, max={h_prev.max():.4f}, mean={h_prev.mean():.4f}")

                encounter_idx += 1


            print(f"\n{'=' * 60}")
            print(f"Graph {graph_counter_id} COMPLETE: Generated {len(encounter_graphs)} encounters")
            print(f"{'=' * 60}\n")

            graphs_sequence_batch.append(encounter_graphs)

    return graphs_sequence_batch

def generate_graph_sequence_from_latent_new(model, data_batch, context, random_sample=False, dataset=None):
    """
    Generate per-encounter star graphs for each graph in a batch, keeping zero-based indices
    and returning a sequence of (edge_index, node_types) pairs per encounter.
    """
    model.eval()
    device = next(model.parameters()).device
    data_batch = data_batch.to(device)

    with torch.no_grad():
        if not random_sample:
            mu_q_pool, logstd_q_pool, mu_q_local, logstd_q_local = model.encoder(
                data_batch.x, data_batch.edge_index, data_batch, data_batch.batch, context, dataset
            )
            z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)
        else:
            latent_dim = model.encoder.latent_dim
            number_of_nodes = data_batch.x.shape[0]
            z_pool = torch.randn(number_of_nodes, latent_dim).to(device)

        graphs_sequence_batch = []

        for graph_counter_id, graph_id in enumerate(data_batch.meta_id):
            data_object_single = data_batch[graph_counter_id]
            label_vectors_per_encounter = dataset.meta[graph_id.item()]["y_hat_batch_all_encs"]

            encounter_graphs = []

            h_prev = model.init_mlp(z_pool[graph_counter_id])

            list_nnz = []
            for encounter_name, encounter_label_vector in label_vectors_per_encounter.items():
                z_t = model.z_mlp(h_prev)

                pred_logits = model.label_mlp(h_prev)
                probs = torch.sigmoid(pred_logits).squeeze()

                num_nodes = len(torch.nonzero(encounter_label_vector))

                topk_vals, topk_idx = probs.topk(num_nodes)
                node_types = torch.zeros_like(probs, dtype=torch.int)
                node_types[topk_idx] = 1

                central_node = 0
                edge_list = []
                for n in range(1, num_nodes):
                    edge_list.append(torch.tensor([[central_node], [n]], dtype=torch.long))

                edges = torch.cat(edge_list, dim=1) if edge_list else torch.empty((2, 0), dtype=torch.long)

                encounter_graphs.append((edges, node_types.cpu()))

                h_t, _ = model.dec_gru(z_t.unsqueeze(0).unsqueeze(0),
                                       h_prev.unsqueeze(0).unsqueeze(0))
                h_prev = h_t.squeeze(0).squeeze(0)

            graphs_sequence_batch.append(encounter_graphs)

    return graphs_sequence_batch



def generate_graph_from_latent(model, data, context, node_type_map, target_density_ratio=1.0, random_sample=False, dataset = None):
    model.eval()
    device = next(model.parameters()).device
    data = data.to(device)

    with torch.no_grad():
        if random_sample == False:
            mu_q_pool, logstd_q_pool, mu_q, logstd_q = model.encoder(data.x, data.edge_index, data, data.batch, context)
            z_node = model.reparametrize(mu_q, logstd_q)
            z_global = model.reparametrize(mu_q_pool, logstd_q_pool)
        elif random_sample == True:
            latent_dim = model.encoder.latent_dim
            number_of_nodes = data.x.shape[0]
            z_node = torch.randn(number_of_nodes, latent_dim).to(next(model.parameters()).device)
            z_global = torch.randn(number_of_nodes, latent_dim).to(next(model.parameters()).device)

    num_nodes = int(data.num_nodes)
    pairs = torch.triu_indices(num_nodes, num_nodes, offset=1).to(z_node.device)
    pair_probs, _ = model.decode(z_pool=[], z_local=z_node, pairs=pairs, return_graph_logits=False, sigmoid=True)

    _, pred_logits = model.decode(z_global, [], pairs=None, edge_index=None, return_graph_logits=True, sigmoid=False)


    pos_pairs = set()
    for u, v in data.pos_edge_label_index.t().tolist():
        a, b = (min(u, v), max(u, v))
        pos_pairs.add((a, b))

    num_input_edges_undirected = len(pos_pairs)
    target_edges = max(1, int(num_input_edges_undirected * target_density_ratio))

    top_k = min(target_edges, pair_probs.numel())
    vals, top_idx = pair_probs.topk(top_k)

    sel_pairs = pairs[:, top_idx]
    edge_index = torch.cat([sel_pairs, sel_pairs.flip(0)], dim=1).long()



    num_nodes = int(data.num_nodes)
    probs = torch.sigmoid(pred_logits).squeeze()
    topk_vals, topk_idx = probs.topk(num_nodes)
    node_types = torch.zeros_like(probs, dtype=torch.int)
    node_types[topk_idx] = 1

    return edge_index.cpu(), node_types.cpu()

def find_connected_nodes(G, start_node_id):
    visited = set()
    queue = [start_node_id]

    while queue:
        current_node = queue.pop(0)
        if current_node not in visited:
            visited.add(current_node)
            neighbors = list(G.neighbors(current_node))
            for neighbor in neighbors:
                if neighbor not in visited:
                    queue.append(neighbor)

    return visited


def get_graph_encounter_meta_data(data, dataset):
    if "meta_id" in data:
        graph_idx = data.meta_id
        meta = dataset.meta
        graph_meta_data = meta[int(graph_idx.item())]
        patient_id = graph_meta_data["id"]
        node_type_struct = graph_meta_data["node_type"]
        node_id_struct = graph_meta_data["node_id"]
        encounter_id_dict = graph_meta_data["encounter_id_dict"]
        encounter_time_dict = graph_meta_data["encounter_time_dict"]
        encounter_order = [k for k, v in sorted(encounter_time_dict.items(), key=lambda x: x[1])]
        latest_encounter_id = encounter_order[-1]

        id_to_labels_map = dataset.id_to_labels_map
        id_to_labels_map_with_types = dataset.id_to_labels_map_with_types

        encounter_keys_to_id = {key.split(":")[1]: value for key, value in encounter_id_dict.items()}
        encounter_id_to_keys = {v: k for k, v in encounter_keys_to_id.items()}
        last_encounter_batch_id = encounter_keys_to_id[latest_encounter_id.split(":")[1]]

        node_type_mapping = dataset.node_type_mapping
        id_to_node_type = {v: k for k, v in dataset.node_type_mapping.items()}

        unique_types = list(set(node_type_mapping.keys()))
        cmap = plt.cm.get_cmap("tab20", len(unique_types))
        type_to_color = {t: cmap(i) for i, t in enumerate(unique_types)}

        """
        node_colors = [
            type_to_color.get(node_type_struct.get(n, ""), "black")
            for n in data.edge_index.unique().tolist()
        ]
        # Labels from node_id_struct
        node_labels = {n: node_id_struct.get(n, str(n)) for n in data.edge_index.unique().tolist()}
        """

        return {"last_encounter_batch_id": last_encounter_batch_id,
         "node_type_struct": node_type_struct,
         "type_to_color": type_to_color,
         "node_id_struct": node_id_struct,
         "id_to_labels_map": id_to_labels_map,
         "id_to_labels_map_with_types": id_to_labels_map_with_types}

def plot_patient_encounter_graphs(real_data_list, generated_star_graphs_seq, node_type_map, dataset=None, save_dir="plots_star"):
    num_patients = len(real_data_list)
    os.makedirs(save_dir, exist_ok=True)

    for patient_idx in range(num_patients):
        fig, axs = plt.subplots(1, len(generated_star_graphs_seq[patient_idx]),
                                figsize=(4 * len(generated_star_graphs_seq[patient_idx]), 4))

        if len(generated_star_graphs_seq[patient_idx]) == 1:
            axs = [axs]

        for enc_idx, (edge_index, node_types) in enumerate(generated_star_graphs_seq[patient_idx]):
            ax = axs[enc_idx]
            G = nx.Graph()
            G.add_edges_from(edge_index.t().tolist())

            node_colors = []
            for n in G.nodes():
                if n == 0:
                    node_colors.append("red")
                else:
                    color = node_type_map.get(int(node_types[n % len(node_types)].item()), "gray")
                    node_colors.append(color)

            pos = nx.spring_layout(G, seed=42)
            nx.draw(G, pos, node_color=node_colors, with_labels=True, ax=ax)
            ax.set_title(f"Encounter {enc_idx + 1}")

        plt.tight_layout()
        save_path = os.path.join(save_dir, f"patient_{patient_idx + 1}_encounters.png")
        plt.savefig(save_path, dpi=300)
        print(f"Saved patient {patient_idx + 1} graph sequence to {save_path}")
        plt.close(fig)


def generate_sequence_nx_graph(encounter_graphs, data, dataset):
    encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
    type_to_color = encounter_meta_data_struct["type_to_color"]
    id_to_labels_map = encounter_meta_data_struct["id_to_labels_map"]
    id_to_labels_map_with_types = encounter_meta_data_struct["id_to_labels_map_with_types"]

    G_gen = nx.Graph()
    node_offset = 0
    for edges, node_types in encounter_graphs:
        non_zeroes_indexes = torch.nonzero(node_types)
        num_nodes = len(non_zeroes_indexes)

        G_gen.add_node(node_offset, node_type='Encounter')
        for nnz_cnt, nnz_entry in enumerate(non_zeroes_indexes, start=1):
            present_label_indicator = nnz_entry.item()

            remapped_label = id_to_labels_map[present_label_indicator]
            node_type_label = id_to_labels_map_with_types[remapped_label]
            G_gen.add_node(node_offset + nnz_cnt, node_type=node_type_label)

        if edges.numel() > 0:
            for k in range(edges.shape[1]):
                G_gen.add_edge(node_offset + int(edges[0, k]), node_offset + int(edges[1, k]))

        """
        Encounter 0: 3 Successors → Nodes 0, 1, 2, 3 (4 total)
        num_nodes = 3, also node_offset += 3 → nächster Offset = 3
        Encounter 1: Startet bei Node 3 ← KOLLISION mit Encounter 0!
        """
        node_offset += num_nodes + 1

    gen_colors = [type_to_color.get(G_gen.nodes[n]['node_type'], "black") for n in G_gen.nodes()]
    return G_gen, gen_colors


def plot_graphs_with_labels_sequence(real_data_list, generated_graphs_seq, dataset=None, save_dir="plots",
                                     last_flag=False):
    num_graphs = len(real_data_list)
    fig, axs = plt.subplots(2, num_graphs, figsize=(4 * num_graphs, 8))

    for i in range(num_graphs):
        ax_real = axs[0, i] if num_graphs > 1 else axs[0]
        ax_gen = axs[1, i] if num_graphs > 1 else axs[1]

        data = real_data_list[i]
        encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
        last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
        node_type_struct = encounter_meta_data_struct["node_type_struct"]
        type_to_color = encounter_meta_data_struct["type_to_color"]

        G_real = nx.Graph()
        G_real.add_edges_from(data.edge_index.t().tolist())
        if last_flag:
            last_enc_nodes = find_connected_nodes(G_real, last_encounter_batch_id)
            G_real = G_real.subgraph(last_enc_nodes).copy()

        node_colors = [type_to_color.get(node_type_struct.get(n, ""), "black") for n in G_real.nodes()]
        pos_real = nx.spring_layout(G_real, seed=42)

        nx.draw(G_real, pos_real, node_color=node_colors, with_labels=False, ax=ax_real)
        ax_real.set_title(f"Real Graph {i + 1}")

        add_legend(ax_real, type_to_color)

        encounter_graphs = generated_graphs_seq[i][0]
        G_gen, gen_colors = generate_sequence_nx_graph(encounter_graphs, data, dataset)

        pos_gen = nx.spring_layout(G_gen, seed=42)

        nx.draw(G_gen, pos_gen, node_color=gen_colors, with_labels=False, ax=ax_gen)
        ax_gen.set_title(f"Generated Graph {i + 1} (Merged)")

        add_legend(ax_gen, type_to_color)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_graphs_with_labels.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")
    plt.show(block=True)


def add_legend(ax, type_to_color_map):
    legend_handles = [
        plt.Line2D([0], [0], marker='o', color='w', label=label,
                   markerfacecolor=color, markersize=10)
        for label, color in type_to_color_map.items()
    ]
    ax.legend(handles=legend_handles, loc='best', fontsize='small')



def plot_graphs_with_labels_sequence_depr(real_data_list, generated_graphs_seq, dataset=None, save_dir="plots",
                                     last_flag=False):
    num_graphs = len(real_data_list)
    fig, axs = plt.subplots(2, num_graphs, figsize=(4 * num_graphs, 8))

    for i in range(num_graphs):
        ax_real = axs[0, i] if num_graphs > 1 else axs[0]
        ax_gen = axs[1, i] if num_graphs > 1 else axs[1]

        data = real_data_list[i]
        encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
        last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
        node_type_struct = encounter_meta_data_struct["node_type_struct"]
        type_to_color = encounter_meta_data_struct["type_to_color"]
        node_id_struct = encounter_meta_data_struct["node_id_struct"]

        G_real = nx.Graph()
        G_real.add_edges_from(data.edge_index.t().tolist())
        if last_flag:
            last_enc_nodes = find_connected_nodes(G_real, last_encounter_batch_id)
            G_real = G_real.subgraph(last_enc_nodes).copy()

        node_labels = {n: node_id_struct.get(n, str(n)) for n in G_real.nodes()}
        node_colors = [type_to_color.get(node_type_struct.get(n, ""), "black") for n in G_real.nodes()]
        pos_real = nx.spring_layout(G_real, seed=42)
        nx.draw(G_real, pos_real, node_color=node_colors, with_labels=True, labels=node_labels, ax=ax_real)
        ax_real.set_title(f"Real Graph {i + 1}")

        encounter_graphs = generated_graphs_seq[i][0]
        G_gen, gen_colors = generate_sequence_nx_graph(encounter_graphs, data, dataset)

        pos_gen = nx.spring_layout(G_gen, seed=42)
        nx.draw(G_gen, pos_gen, node_color=gen_colors, with_labels=True, ax=ax_gen)
        ax_gen.set_title(f"Generated Graph {i + 1} (Merged)")

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_graphs_with_labels.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")
    plt.show(block=True)


def plot_graphs_with_labels(real_data_list, generated_graphs, node_type_map, dataset = None, save_dir="plots", last_flag=False):
    num_graphs = len(real_data_list)
    fig, axs = plt.subplots(2, num_graphs, figsize=(4 * num_graphs, 8))

    for i in range(num_graphs):
        ax_real = axs[0, i] if num_graphs > 1 else axs[0]
        ax_gen = axs[1, i] if num_graphs > 1 else axs[1]

        data = real_data_list[i]
        patient_id = None

        encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
        last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
        node_type_struct = encounter_meta_data_struct["node_type_struct"]
        type_to_color = encounter_meta_data_struct["type_to_color"]
        node_id_struct = encounter_meta_data_struct["node_id_struct"]

        G = nx.Graph()
        G.add_edges_from(data.edge_index.t().tolist())

        if last_flag == True:
            last_encounter_nodes = find_connected_nodes(G, last_encounter_batch_id)
            G = G.subgraph(last_encounter_nodes).copy()

        node_labels = {n: node_id_struct.get(n, str(n)) for n in G.nodes()}
        node_colors = [
            type_to_color.get(node_type_struct.get(n, ""), "black")
            for n in G.nodes()
        ]

        pos = nx.spring_layout(G, seed=42)
        if node_colors is None:
            node_colors = [
                node_type_map.get(int(data.y[n].item()), "black")
                for n in G.nodes()
            ]
        if node_labels is None:
            node_labels = {n: str(n) for n in G.nodes()}

        nx.draw(G, pos, node_color=node_colors, with_labels=True, labels=node_labels, ax=ax_real)

        if patient_id is not None:
            ax_real.set_title(f"Real Graph {i + 1}\nPatient ID: {patient_id}")
        else:
            ax_real.set_title(f"Real Graph {i + 1}")

        edge_index, node_types = generated_graphs[i]
        Gg = nx.Graph()
        Gg.add_edges_from(edge_index.t().tolist())
        pos_g = nx.spring_layout(Gg, seed=42)

        gen_colors = [
            type_to_color.get(node_type_struct.get(n, ""), "black")
            for n in Gg.nodes()
        ]

        nx.draw(Gg, pos_g, node_color=gen_colors, with_labels=True, ax=ax_gen)
        ax_gen.set_title(f"Generated Graph {i + 1}")


    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_graphs_with_labels.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")

    plt.show(block=True)

def plot_degree_distributions(real_data_list, generated_graphs, save_dir="plots", dataset=None, last_flag=None, sequence=False):
    """
    Computes for eachset the node degree for each node and puts a histogram of node degrees.
    This should be biased if the comparison is between trajectories and single encounters.
    :param real_data_list:
    :param generated_graphs:
    :param save_dir:
    :return:
    """
    num_graphs = len(real_data_list)
    fig, axs = plt.subplots(2, num_graphs, figsize=(4 * num_graphs, 8))

    for i in range(num_graphs):
        ax_real = axs[0, i] if num_graphs > 1 else axs[0]
        ax_gen = axs[1, i] if num_graphs > 1 else axs[1]

        data = real_data_list[i]
        G = nx.Graph()
        edges = data.edge_index.t().tolist()
        G.add_edges_from(edges)

        if last_flag == True:
            encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
            last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
            last_encounter_nodes = find_connected_nodes(G, last_encounter_batch_id)
            G = G.subgraph(last_encounter_nodes).copy()

        degrees = [deg for _, deg in G.degree()]
        ax_real.hist(degrees, bins=range(min(degrees), max(degrees) + 2), edgecolor='black', align='left')
        ax_real.set_title(f"Real Graph {i + 1} Degree Dist.")
        ax_real.set_xlabel("Degree")
        ax_real.set_ylabel("Frequency")

        if sequence == False:
            edge_index, node_types = generated_graphs[i]
            Gg = nx.Graph()
            edges_g = edge_index.t().tolist()
            Gg.add_edges_from(edges_g)
        else:
            encounter_graphs = generated_graphs[i][0]
            Gg, _ = generate_sequence_nx_graph(encounter_graphs, data, dataset)

        degrees_g = [deg for _, deg in Gg.degree()]
        ax_gen.hist(degrees_g, bins=range(min(degrees_g), max(degrees_g) + 2), edgecolor='black', align='left')
        ax_gen.set_title(f"Generated Graph {i + 1} Degree Dist.")
        ax_gen.set_xlabel("Degree")
        ax_gen.set_ylabel("Frequency")

    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_degree_distributions.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")

    plt.show(block=True)

def plot_degree_distributions_loglog(real_data_list, generated_graphs, save_dir="plots", dataset=None, last_flag=None, sequence=False):
    """
    This should be biased if comparison is between sequences and single encounters
    :param real_data_list:
    :param generated_graphs:
    :param save_dir:
    :param comparison_based_on:
    :return:
    """
    num_graphs = len(real_data_list)
    fig, axs = plt.subplots(2, num_graphs, figsize=(4 * num_graphs, 8))

    for i in range(num_graphs):
        ax_real = axs[0, i] if num_graphs > 1 else axs[0]
        ax_gen = axs[1, i] if num_graphs > 1 else axs[1]

        data = real_data_list[i]
        G = nx.Graph()
        G.add_edges_from(data.edge_index.t().tolist())

        if last_flag == True:
            encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
            last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
            last_encounter_nodes = find_connected_nodes(G, last_encounter_batch_id)
            G = G.subgraph(last_encounter_nodes).copy()

        degrees = [deg for _, deg in G.degree()]
        unique_deg, counts = np.unique(degrees, return_counts=True)
        ax_real.scatter(unique_deg, counts, marker='o')

        mask = (unique_deg > 0) & (counts > 0)
        log_deg = np.log10(unique_deg[mask])
        log_counts = np.log10(counts[mask])

        if len(log_deg) > 1:
            slope, intercept = np.polyfit(log_deg, log_counts, 1)
            fit_x = np.linspace(log_deg.min(), log_deg.max(), 100)
            fit_y = slope * fit_x + intercept
            ax_real.plot(10 ** fit_x, 10 ** fit_y, '--r', label=f"slope={slope:.2f}")
        else:
            ax_real.text(0.5, 0.5, "Graph too simple for fit", transform=ax_real.transAxes,
                         ha='center', va='center')

        ax_real.set_xscale('log')
        ax_real.set_yscale('log')
        ax_real.set_title(f"Real Graph {i+1} Degree Dist (log-log)")
        ax_real.set_xlabel("Degree (log)")
        ax_real.set_ylabel("Count (log)")
        ax_real.legend()

        if sequence == False:
            edge_index, node_types = generated_graphs[i]
            Gg = nx.Graph()
            Gg.add_edges_from(edge_index.t().tolist())
        else:
            encounter_graphs = generated_graphs[i][0]
            Gg, _ = generate_sequence_nx_graph(encounter_graphs, data, dataset)

        degrees_g = [deg for _, deg in Gg.degree()]
        unique_deg_g, counts_g = np.unique(degrees_g, return_counts=True)
        ax_gen.scatter(unique_deg_g, counts_g, marker='o')

        mask_g = (unique_deg_g > 0) & (counts_g > 0)
        log_deg_g = np.log10(unique_deg_g[mask_g])
        log_counts_g = np.log10(counts_g[mask_g])

        if len(log_deg_g) > 1:
            slope_g, intercept_g = np.polyfit(log_deg_g, log_counts_g, 1)
            fit_x_g = np.linspace(log_deg_g.min(), log_deg_g.max(), 100)
            fit_y_g = slope_g * fit_x_g + intercept_g
            ax_gen.plot(10 ** fit_x_g, 10 ** fit_y_g, '--r', label=f"slope={slope_g:.2f}")
        else:
            ax_gen.text(0.5, 0.5, "Graph too simple for fit", transform=ax_gen.transAxes,
                        ha='center', va='center')

        ax_gen.set_xscale('log')
        ax_gen.set_yscale('log')
        ax_gen.set_title(f"Generated Graph {i+1} Degree Dist (log-log)")
        ax_gen.set_xlabel("Degree (log)")
        ax_gen.set_ylabel("Count (log)")
        ax_gen.legend()

    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_degree_distributions_loglog.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")

    plt.show(block=True)

def plot_node_degree_loglog(real_data_list, generated_graphs, save_dir="plots", dataset=None, last_flag=None, sequence=False):
    """
    Plots degree per node in log-log space (one dot per node, not aggregated counts).
    Top row = real graphs, bottom row = generated graphs.
    Should be biased if comparison is not between same type of graphs, sequences vs single graphs.
    """
    num_graphs = len(real_data_list)
    fig, axs = plt.subplots(2, num_graphs, figsize=(4 * num_graphs, 8))

    for i in range(num_graphs):
        ax_real = axs[0, i] if num_graphs > 1 else axs[0]
        ax_gen = axs[1, i] if num_graphs > 1 else axs[1]

        data = real_data_list[i]
        G = nx.Graph()
        G.add_edges_from(data.edge_index.t().tolist())

        if last_flag == True:
            encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
            last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
            last_encounter_nodes = find_connected_nodes(G, last_encounter_batch_id)
            G = G.subgraph(last_encounter_nodes).copy()

        degrees = np.array([deg for _, deg in G.degree()])
        sorted_deg = np.sort(degrees)[::-1]
        ax_real.scatter(np.arange(1, len(sorted_deg)+1), sorted_deg, marker='o')
        ax_real.set_xscale('log')
        ax_real.set_yscale('log')
        ax_real.set_title(f"Real Graph {i+1} Node Degrees (log-log)")
        ax_real.set_xlabel("Node Rank (log)")
        ax_real.set_ylabel("Degree (log)")

        if sequence == False:
            edge_index, node_types = generated_graphs[i]
            Gg = nx.Graph()
            Gg.add_edges_from(edge_index.t().tolist())
        else:
            encounter_graphs = generated_graphs[i][0]
            Gg, _ = generate_sequence_nx_graph(encounter_graphs, data, dataset)

        degrees_g = np.array([deg for _, deg in Gg.degree()])
        sorted_deg_g = np.sort(degrees_g)[::-1]
        ax_gen.scatter(np.arange(1, len(sorted_deg_g)+1), sorted_deg_g, marker='o')
        ax_gen.set_xscale('log')
        ax_gen.set_yscale('log')
        ax_gen.set_title(f"Generated Graph {i+1} Node Degrees (log-log)")
        ax_gen.set_xlabel("Node Rank (log)")
        ax_gen.set_ylabel("Degree (log)")

    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_node_degree_loglog.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")

    plt.show(block=True)

def plot_wl_kernel_similarities(real_data_list, generated_graphs, bin_width=0.1, n_iter=7):
    g_list = []
    for real_data, (edge_index, node_types) in zip(real_data_list, generated_graphs):
        G_real = nx.Graph()
        G_real.add_edges_from(real_data.edge_index.t().tolist())
        nx.set_node_attributes(
            G_real, {i: int(real_data.y[i].item()) for i in range(real_data.num_nodes)}, "label"
        )
        g_list.append(nx_to_grakel(G_real))

        G_gen = nx.Graph()
        G_gen.add_edges_from(edge_index.t().tolist())
        nx.set_node_attributes(
            G_gen, {i: int(node_types[i].item()) for i in range(len(node_types))}, "label"
        )
        g_list.append(nx_to_grakel(G_gen))

    wl_kernel = WeisfeilerLehman(n_iter=n_iter, normalize=True)

    K = wl_kernel.fit_transform(g_list)

    similarities = [K[i, i + 1] for i in range(0, len(g_list), 2)]

    bins = np.arange(0, 1 + bin_width, bin_width)
    plt.figure(figsize=(6, 4))
    plt.hist(similarities, bins=bins, edgecolor="black", alpha=0.7)
    plt.xlabel("WL Kernel Similarity")
    plt.ylabel("Frequency")
    plt.title("WL Kernel Similarities between Real and Generated Graphs")
    plt.tight_layout()
    plt.show(block=True)

def plot_wl_kernel_similarities(real_data_list, generated_graphs, bin_width=0.1, n_iter=7):
    g_list = []
    for real_data, (edge_index, node_types) in zip(real_data_list, generated_graphs):
        G_real = nx.Graph()
        G_real.add_edges_from(real_data.edge_index.t().tolist())
        nx.set_node_attributes(
            G_real, {i: int(real_data.y[i].item()) for i in range(real_data.num_nodes)}, "label"
        )
        g_list.append(nx_to_grakel(G_real))

        G_gen = nx.Graph()
        G_gen.add_edges_from(edge_index.t().tolist())
        nx.set_node_attributes(
            G_gen, {i: int(node_types[i].item()) for i in range(len(node_types))}, "label"
        )
        g_list.append(nx_to_grakel(G_gen))

    wl_kernel = WeisfeilerLehman(n_iter=n_iter, normalize=True)

    K = wl_kernel.fit_transform(g_list)

    similarities = [K[i, i + 1] for i in range(0, len(g_list), 2)]

    bins = np.arange(0, 1 + bin_width, bin_width)
    plt.figure(figsize=(6, 4))
    plt.hist(similarities, bins=bins, edgecolor="black", alpha=0.7)
    plt.xlabel("WL Kernel Similarity")
    plt.ylabel("Frequency")
    plt.title("WL Kernel Similarities between Real and Generated Graphs")
    plt.tight_layout()
    plt.show(block=True)

def nx_to_grakel(g):
    edges = list(g.edges())
    labels = {i: 0 for i in g.nodes()}
    return (edges, labels)

def plot_sp_kernel_similarities(real_data_list, generated_graphs, bin_width=0.1):
    g_list = []
    for real_data, (edge_index, node_types) in zip(real_data_list, generated_graphs):
        G_real = nx.Graph()
        G_real.add_edges_from(real_data.edge_index.t().tolist())
        nx.set_node_attributes(
            G_real, {i: int(real_data.y[i].item()) for i in range(real_data.num_nodes)}, "label"
        )
        g_list.append(nx_to_grakel(G_real))

        G_gen = nx.Graph()
        G_gen.add_edges_from(edge_index.t().tolist())
        nx.set_node_attributes(
            G_gen, {i: int(node_types[i].item()) for i in range(len(node_types))}, "label"
        )
        g_list.append(nx_to_grakel(G_gen))

    sp_kernel = ShortestPath(normalize=True)

    K = sp_kernel.fit_transform(g_list)

    similarities = [K[i, i + 1] for i in range(0, len(g_list), 2)]

    bins = np.arange(0, 1 + bin_width, bin_width)
    plt.figure(figsize=(6, 4))
    plt.hist(similarities, bins=bins, edgecolor="black", alpha=0.7)
    plt.xlabel("SP Kernel Similarity")
    plt.ylabel("Frequency")
    plt.title("SP Kernel Similarities between Real and Generated Graphs")
    plt.tight_layout()
    plt.show(block=True)

def plot_wl_kernel_structures_only(real_data_list, generated_graphs, bin_width=0.1, n_iter=7, save_dir="plots", dataset=None, last_flag=False, sequence=False):
    """
    Compute and plot Weisfeiler-Lehman kernel similarities between real and generated graphs,
    considering only structure (all nodes have the same initial label).
    """
    g_list = []
    for i in range(len(real_data_list)):
        data = real_data_list[i]

        G_real = nx.Graph()
        G_real.add_edges_from(data.edge_index.t().tolist())

        if last_flag:
            encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
            last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
            last_encounter_nodes = find_connected_nodes(G_real, last_encounter_batch_id)
            G_real = G_real.subgraph(last_encounter_nodes).copy()

        g_list.append(nx_to_grakel(G_real))

        generated_data = generated_graphs[i]
        if sequence:
            encounter_graphs = generated_data[0]
            G_gen, gen_colors = generate_sequence_nx_graph(encounter_graphs, data, dataset)
        else:
            edge_index, node_types = generated_data
            G_gen = nx.Graph()
            G_gen.add_edges_from(edge_index.t().tolist())

        g_list.append(nx_to_grakel(G_gen))

    wl_kernel = WeisfeilerLehman(n_iter=n_iter, normalize=True)

    K = wl_kernel.fit_transform(g_list)

    similarities = [K[i, i + 1] for i in range(0, len(g_list), 2)]

    bins = np.arange(0, 1 + bin_width, bin_width)
    plt.figure(figsize=(6, 4))
    plt.hist(similarities, bins=bins, edgecolor="black", alpha=0.7)
    plt.xlabel("WL Kernel Structural Similarity")
    plt.ylabel("Frequency")
    plt.title("WL Kernel Similarities (Structure Only) between Real and Generated Graphs")
    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_wl_kernel_structures_only.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")

    plt.show(block=True)

def plot_sp_kernel_structures_only(real_data_list, generated_graphs, bin_width=0.1, save_dir="plots", dataset=None, last_flag=False, sequence=False):
    """
    Compute and plot Shortest-Path kernel similarities between real and generated graphs,
    considering only structure (all nodes have the same initial label).
    """

    g_list = []
    for i in range(len(real_data_list)):
        data = real_data_list[i]

        G_real = nx.Graph()
        G_real.add_edges_from(data.edge_index.t().tolist())

        if last_flag:
            encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
            last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
            last_encounter_nodes = find_connected_nodes(G_real, last_encounter_batch_id)
            G_real = G_real.subgraph(last_encounter_nodes).copy()

        g_list.append(nx_to_grakel(G_real))

        generated_data = generated_graphs[i]
        if sequence:
            encounter_graphs = generated_data[0]
            G_gen, gen_colors = generate_sequence_nx_graph(encounter_graphs, data, dataset)
        else:
            edge_index, node_types = generated_data
            G_gen = nx.Graph()
            G_gen.add_edges_from(edge_index.t().tolist())

        g_list.append(nx_to_grakel(G_gen))

    sp_kernel = ShortestPath(normalize=True)

    K = sp_kernel.fit_transform(g_list)

    similarities = [K[i, i + 1] for i in range(0, len(g_list), 2)]

    bins = np.arange(0, 1 + bin_width, bin_width)
    plt.figure(figsize=(6, 4))
    plt.hist(similarities, bins=bins, edgecolor="black", alpha=0.7)
    plt.xlabel("SP Kernel Structural Similarity")
    plt.ylabel("Frequency")
    plt.title("SP Kernel Similarities (Structure Only) between Real and Generated Graphs")
    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_sp_kernel_structures_only.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")

    plt.show(block=True)

def compute_wl_mmd_with_checks(real_data_list,
                               generated_graphs,
                               n_iter=10,
                               filter_sim_threshold=None,
                               verbose=True):
    """
    Compute squared WL-MMD between real and generated graphs, with debugging info.

    Args:
        real_data_list: list of torch_geometric.data.Data (real graphs)
        generated_graphs: list of tuples (edge_index, node_types) (generated graphs)
        n_iter: WL iterations
        filter_sim_threshold: if not None, remove pair i where sim(real_i, gen_i) > threshold
        verbose: print diagnostics

    Returns:
        mmd2 (float), pair_sims (list of float)
    """

    real_gk = []
    gen_gk = []
    for real_data, (edge_index, node_types) in zip(real_data_list, generated_graphs):
        G_real = nx.Graph()
        G_real.add_edges_from(real_data.edge_index.t().tolist())
        nx.set_node_attributes(G_real,
                               {i: int(real_data.y[i].item()) for i in range(real_data.num_nodes)},
                               "label")
        real_gk.append(nx_to_grakel(G_real))

        G_gen = nx.Graph()
        G_gen.add_edges_from(edge_index.t().tolist())
        nx.set_node_attributes(G_gen,
                               {i: int(node_types[i].item()) for i in range(len(node_types))},
                               "label")
        gen_gk.append(nx_to_grakel(G_gen))

    n = len(real_gk)
    m = len(gen_gk)
    if n == 0 or m == 0:
        raise ValueError("Empty real or generated list.")

    all_graphs = real_gk + gen_gk
    wl = WeisfeilerLehman(n_iter=n_iter, normalize=True)
    K = wl.fit_transform(all_graphs)

    diag = np.diag(K)
    if verbose:
        print("Kernel diagonal stats: min={:.4f}, mean={:.4f}, max={:.4f}".format(diag.min(), diag.mean(), diag.max()))
        print("Overall K matrix: min={:.4f}, max={:.4f}".format(K.min(), K.max()))

    pair_sims = [float(K[i, n + i]) for i in range(min(n, m))]
    if verbose:
        print("Example pair similarities (first 10):", pair_sims[:10])

    if filter_sim_threshold is not None:
        keep_idx = [i for i,s in enumerate(pair_sims) if s <= filter_sim_threshold]
        if verbose:
            print(f"Filtering pairs with sim > {filter_sim_threshold}: kept {len(keep_idx)} / {len(pair_sims)} pairs")
        if len(keep_idx) < 2:
            raise ValueError("Too few pairs left after filtering to compute unbiased MMD.")
        real_idx = keep_idx
        gen_idx = [n + i for i in keep_idx]
        K_xx = K[np.ix_(real_idx, real_idx)]
        K_yy = K[np.ix_(gen_idx, gen_idx)]
        K_xy = K[np.ix_(real_idx, gen_idx)]
    else:
        K_xx = K[:n, :n]
        K_yy = K[n:n+m, n:n+m]
        K_xy = K[:n, n:n+m]

    def off_diag_mean(mat):
        sz = mat.shape[0]
        if sz <= 1:
            return float(mat
.mean())
        return (mat.sum() - np.trace(mat)) / (sz * (sz - 1))

    mean_xx = off_diag_mean(K_xx)
    mean_yy = off_diag_mean(K_yy)
    mean_xy = K_xy.mean()

    mmd2 = mean_xx + mean_yy - 2.0 * mean_xy

    if verbose:
        print("mean_xx (off-diag): {:.6f}".format(mean_xx))
        print("mean_yy (off-diag): {:.6f}".format(mean_yy))
        print("mean_xy (cross):    {:.6f}".format(mean_xy))
        print("MMD^2:               {:.6f}".format(mmd2))
        if diag.max() > 1.001:
            print("WARNING: kernel diagonal > 1 (max {:.3f}). Check whether kernel normalization behaved as expected.".format(diag.max()))
        print("Note: for normalized WL kernel, MMD^2 range is [0, 2].")

    return float(mmd2), pair_sims


def plot_wl_kernel_distribution_comparison(real_data_list, generated_graphs, bin_width=0.1, n_iter=7, save_dir="plots",
                                           dataset=None, last_flag=False, sequence=False):
    """
    Compare WL kernel similarity distributions:
    - Real-Real similarities
    - Generated-Generated similarities
    - Real-Generated similarities (cross-distribution)
    """
    real_graphs = []
    for data in real_data_list:
        G_real = nx.Graph()
        G_real.add_edges_from(data.edge_index.t().tolist())

        if last_flag == True:
            encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
            last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
            last_encounter_nodes = find_connected_nodes(G_real, last_encounter_batch_id)
            G_real = G_real.subgraph(last_encounter_nodes).copy()

        real_graphs.append(nx_to_grakel(G_real))

    gen_graphs = []
    if sequence == False:
        for edge_index, node_types in generated_graphs:
            G_gen = nx.Graph()
            G_gen.add_edges_from(edge_index.t().tolist())
            gen_graphs.append(nx_to_grakel(G_gen))
    elif sequence == True:
        for graph_counter, graphs in enumerate(generated_graphs):
            encounter_graphs = generated_graphs[graph_counter][0]
            G_gen, gen_colors = generate_sequence_nx_graph(encounter_graphs, data, dataset)
            gen_graphs.append(nx_to_grakel(G_gen))

    all_graphs = real_graphs + gen_graphs
    wl_kernel = WeisfeilerLehman(n_iter=n_iter, normalize=True)
    K = wl_kernel.fit_transform(all_graphs)

    n_real = len(real_graphs)
    n_gen = len(gen_graphs)

    real_real_sims = []
    for i in range(n_real):
        for j in range(i + 1, n_real):
            real_real_sims.append(K[i, j])

    gen_gen_sims = []
    for i in range(n_real, n_real + n_gen):
        for j in range(i + 1, n_real + n_gen):
            gen_gen_sims.append(K[i, j])

    real_gen_sims = []
    for i in range(n_real):
        for j in range(n_real, n_real + n_gen):
            real_gen_sims.append(K[i, j])

    bins = np.arange(0, 1 + bin_width, bin_width)
    plt.figure(figsize=(8, 5))


    data_list = [real_real_sims, gen_gen_sims, real_gen_sims]
    labels = ['Real-Real', 'Gen-Gen', 'Real-Gen']
    colors = ['blue', 'orange', 'green']
    num_datasets = len(data_list)

    bin_width_adjusted = bin_width / num_datasets

    for idx, data in enumerate(data_list):
        bins_shifted = bins + idx * bin_width_adjusted - bin_width_adjusted

        plt.hist(data, bins=bins_shifted, alpha=0.7, label=labels[idx],
                 color=colors[idx], edgecolor='black', rwidth=0.8, align='left')

    plt.xticks(bins)

    plt.xlabel("WL Kernel Similarity")
    plt.ylabel("Frequency")
    plt.title("WL Kernel Similarity Distributions (Structure Only)")
    plt.legend()
    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_wl_kernel_distribution_comparison.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")

    print(f"\nReal-Real: mean={np.mean(real_real_sims):.3f}, std={np.std(real_real_sims):.3f}")
    print(f"Gen-Gen:   mean={np.mean(gen_gen_sims):.3f}, std={np.std(gen_gen_sims):.3f}")
    print(f"Real-Gen:  mean={np.mean(real_gen_sims):.3f}, std={np.std(real_gen_sims):.3f}")

    plt.show(block=True)

    return real_real_sims, gen_gen_sims, real_gen_sims

def plot_wl_kernel_distribution_comparison_overlap(real_data_list, generated_graphs, bin_width=0.1, n_iter=7, save_dir="plots", dataset=None, last_flag=False, sequence=False):
    """
    Compare WL kernel similarity distributions:
    - Real-Real similarities
    - Generated-Generated similarities
    - Real-Generated similarities (cross-distribution)
    """
    real_graphs = []
    for data in real_data_list:
        G_real = nx.Graph()
        G_real.add_edges_from(data.edge_index.t().tolist())

        if last_flag == True:
            encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
            last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
            last_encounter_nodes = find_connected_nodes(G_real, last_encounter_batch_id)
            G_real = G_real.subgraph(last_encounter_nodes).copy()

        real_graphs.append(nx_to_grakel(G_real))

    gen_graphs = []
    if sequence == False:
        for edge_index, node_types in generated_graphs:
            G_gen = nx.Graph()
            G_gen.add_edges_from(edge_index.t().tolist())
            gen_graphs.append(nx_to_grakel(G_gen))
    elif sequence == True:
        for graph_counter, graphs in enumerate(generated_graphs):
            encounter_graphs = generated_graphs[graph_counter][0]
            G_gen, gen_colors = generate_sequence_nx_graph(encounter_graphs, data, dataset)
            gen_graphs.append(nx_to_grakel(G_gen))

    all_graphs = real_graphs + gen_graphs
    wl_kernel = WeisfeilerLehman(n_iter=n_iter, normalize=True)
    K = wl_kernel.fit_transform(all_graphs)

    n_real = len(real_graphs)
    n_gen = len(gen_graphs)

    real_real_sims = []
    for i in range(n_real):
        for j in range(i + 1, n_real):
            real_real_sims.append(K[i, j])

    gen_gen_sims = []
    for i in range(n_real, n_real + n_gen):
        for j in range(i + 1, n_real + n_gen):
            gen_gen_sims.append(K[i, j])

    real_gen_sims = []
    for i in range(n_real):
        for j in range(n_real, n_real + n_gen):
            real_gen_sims.append(K[i, j])

    bins = np.arange(0, 1 + bin_width, bin_width)
    plt.figure(figsize=(8, 5))

    plt.hist(real_real_sims, bins=bins, alpha=0.5, label='Real-Real', edgecolor='black')
    plt.hist(gen_gen_sims, bins=bins, alpha=0.5, label='Gen-Gen', edgecolor='black')
    plt.hist(real_gen_sims, bins=bins, alpha=0.5, label='Real-Gen', edgecolor='black')

    plt.xlabel("WL Kernel Similarity")
    plt.ylabel("Frequency")
    plt.title("WL Kernel Similarity Distributions (Structure Only)")
    plt.legend()
    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_wl_kernel_distribution_comparison.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")

    print(f"\nReal-Real: mean={np.mean(real_real_sims):.3f}, std={np.std(real_real_sims):.3f}")
    print(f"Gen-Gen:   mean={np.mean(gen_gen_sims):.3f}, std={np.std(gen_gen_sims):.3f}")
    print(f"Real-Gen:  mean={np.mean(real_gen_sims):.3f}, std={np.std(real_gen_sims):.3f}")

    plt.show(block=True)

    return real_real_sims, gen_gen_sims, real_gen_sims

def plot_wl_kernel_distribution_comparison_sequences(real_data_list, generated_graphs, bin_width=0.1, n_iter=7, save_dir="plots", dataset=None, last_flag=False):
    """
    Compare WL kernel similarity distributions:
    - Real-Real similarities
    - Generated-Generated similarities
    - Real-Generated similarities (cross-distribution)
    """
    real_graphs = []
    for data in real_data_list:
        G_real = nx.Graph()
        G_real.add_edges_from(data.edge_index.t().tolist())

        if last_flag == True:
            encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
            last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
            last_encounter_nodes = find_connected_nodes(G_real, last_encounter_batch_id)
            G_real = G_real.subgraph(last_encounter_nodes).copy()

        real_graphs.append(nx_to_grakel(G_real))

    gen_graphs = []
    for edge_index, node_types in generated_graphs:
        G_gen = nx.Graph()
        G_gen.add_edges_from(edge_index.t().tolist())
        gen_graphs.append(nx_to_grakel(G_gen))


    all_graphs = real_graphs + gen_graphs
    wl_kernel = WeisfeilerLehman(n_iter=n_iter, normalize=True)
    K = wl_kernel.fit_transform(all_graphs)

    n_real = len(real_graphs)
    n_gen = len(gen_graphs)

    real_real_sims = []
    for i in range(n_real):
        for j in range(i + 1, n_real):
            real_real_sims.append(K[i, j])

    gen_gen_sims = []
    for i in range(n_real, n_real + n_gen):
        for j in range(i + 1, n_real + n_gen):
            gen_gen_sims.append(K[i, j])

    real_gen_sims = []
    for i in range(n_real):
        for j in range(n_real, n_real + n_gen):
            real_gen_sims.append(K[i, j])

    bins = np.arange(0, 1 + bin_width, bin_width)
    plt.figure(figsize=(8, 5))

    plt.hist(real_real_sims, bins=bins, alpha=0.5, label='Real-Real', edgecolor='black')
    plt.hist(gen_gen_sims, bins=bins, alpha=0.5, label='Gen-Gen', edgecolor='black')
    plt.hist(real_gen_sims, bins=bins, alpha=0.5, label='Real-Gen', edgecolor='black')

    plt.xlabel("WL Kernel Similarity")
    plt.ylabel("Frequency")
    plt.title("WL Kernel Similarity Distributions (Structure Only)")
    plt.legend()
    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_wl_kernel_distribution_comparison.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")

    print(f"\nReal-Real: mean={np.mean(real_real_sims):.3f}, std={np.std(real_real_sims):.3f}")
    print(f"Gen-Gen:   mean={np.mean(gen_gen_sims):.3f}, std={np.std(gen_gen_sims):.3f}")
    print(f"Real-Gen:  mean={np.mean(real_gen_sims):.3f}, std={np.std(real_gen_sims):.3f}")

    plt.show(block=True)

    return real_real_sims, gen_gen_sims, real_gen_sims


def plot_wl_kernel_structures_only_optimized(real_data_list, generated_graphs, bin_width=0.1, n_iter=7, save_dir="plots", dataset=None, last_flag=False, sequence=False):
    """
    Compute and plot Weisfeiler-Lehman kernel similarities between real and reconstructed graphs.
    """
    g_list = []
    for i in range(len(real_data_list)):
        data = real_data_list[i]

        G_real = nx.Graph()
        G_real.add_edges_from(data.edge_index.t().tolist())

        if last_flag:
            encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
            last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
            last_encounter_nodes = find_connected_nodes(G_real, last_encounter_batch_id)
            G_real = G_real.subgraph(last_encounter_nodes).copy()

        g_list.append(nx_to_grakel(G_real))

        generated_data = generated_graphs[i]
        if sequence:
            encounter_graphs = generated_data[0]
            G_gen, gen_colors = generate_sequence_nx_graph(encounter_graphs, data, dataset)
        else:
            edge_index, node_types = generated_data
            G_gen = nx.Graph()
            G_gen.add_edges_from(edge_index.t().tolist())

        g_list.append(nx_to_grakel(G_gen))

    wl_kernel = WeisfeilerLehman(n_iter=n_iter, normalize=True)
    K = wl_kernel.fit_transform(g_list)

    similarities = [K[i, i + 1] for i in range(0, len(g_list), 2)]

    bins = np.arange(0, 1 + bin_width, bin_width)
    plt.figure(figsize=(7, 4))
    plt.hist(similarities, bins=bins, edgecolor="black", alpha=0.7, label='Reconstruction')

    plt.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='Perfect (similarity=1.0)')

    plt.xlabel("WL Kernel Structural Similarity")
    plt.ylabel("Frequency")
    plt.title(f"Reconstruction Quality (WL Kernel, {n_iter} iterations)")
    plt.legend()

    mean_sim = np.mean(similarities)
    std_sim = np.std(similarities)
    plt.text(0.05, 0.95, f'Mean: {mean_sim:.3f}\nStd: {std_sim:.3f}',
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_wl_kernel_reconstruction.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved reconstruction quality plot to {save_path}")
    print(f"Reconstruction similarity: {mean_sim:.3f} ± {std_sim:.3f}")

    plt.show(block=True)

    return similarities

def plot_degree_distributions_loglog_sequence(real_data_list, generated_graphs, dataset=None, last_flag=None, save_dir="plots"):
    """
    This should be biased if comparison is between sequences and single encounters
    :param real_data_list:
    :param generated_graphs:
    :param save_dir:
    :param comparison_based_on:
    :return:
    """
    num_graphs = len(real_data_list)
    fig, axs = plt.subplots(2, num_graphs, figsize=(4 * num_graphs, 8))

    for i in range(num_graphs):
        ax_real = axs[0, i] if num_graphs > 1 else axs[0]
        ax_gen = axs[1, i] if num_graphs > 1 else axs[1]

        data = real_data_list[i]
        G = nx.Graph()
        G.add_edges_from(data.edge_index.t().tolist())

        if last_flag == True:
            encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
            last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
            last_encounter_nodes = find_connected_nodes(G, last_encounter_batch_id)
            G = G.subgraph(last_encounter_nodes).copy()

        degrees = [deg for _, deg in G.degree()]
        unique_deg, counts = np.unique(degrees, return_counts=True)
        ax_real.scatter(unique_deg, counts, marker='o')

        mask = (unique_deg > 0) & (counts > 0)
        log_deg = np.log10(unique_deg[mask])
        log_counts = np.log10(counts[mask])

        if len(log_deg) > 1:
            slope, intercept = np.polyfit(log_deg, log_counts, 1)
            fit_x = np.linspace(log_deg.min(), log_deg.max(), 100)
            fit_y = slope * fit_x + intercept
            ax_real.plot(10 ** fit_x, 10 ** fit_y, '--r', label=f"slope={slope:.2f}")
        else:
            ax_real.text(0.5, 0.5, "Graph too simple for fit", transform=ax_real.transAxes,
                         ha='center', va='center')

        ax_real.set_xscale('log')
        ax_real.set_yscale('log')
        ax_real.set_title(f"Real Graph {i+1} Degree Dist (log-log)")
        ax_real.set_xlabel("Degree (log)")
        ax_real.set_ylabel("Count (log)")
        ax_real.legend()

        encounter_graphs = generated_graphs[i][0]
        G_gen, gen_colors = generate_sequence_nx_graph(encounter_graphs, data, dataset)

        degrees_g = [deg for _, deg in G_gen.degree()]
        unique_deg_g, counts_g = np.unique(degrees_g, return_counts=True)
        ax_gen.scatter(unique_deg_g, counts_g, marker='o')

        mask_g = (unique_deg_g > 0) & (counts_g > 0)
        log_deg_g = np.log10(unique_deg_g[mask_g])
        log_counts_g = np.log10(counts_g[mask_g])

        if len(log_deg_g) > 1:
            slope_g, intercept_g = np.polyfit(log_deg_g, log_counts_g, 1)
            fit_x_g = np.linspace(log_deg_g.min(), log_deg_g.max(), 100)
            fit_y_g = slope_g * fit_x_g + intercept_g
            ax_gen.plot(10 ** fit_x_g, 10 ** fit_y_g, '--r', label=f"slope={slope_g:.2f}")
        else:
            ax_gen.text(0.5, 0.5, "Graph too simple for fit", transform=ax_gen.transAxes,
                        ha='center', va='center')

        ax_gen.set_xscale('log')
        ax_gen.set_yscale('log')
        ax_gen.set_title(f"Generated Graph {i+1} Degree Dist (log-log)")
        ax_gen.set_xlabel("Degree (log)")
        ax_gen.set_ylabel("Count (log)")
        ax_gen.legend()

    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_degree_distributions_loglog.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")

    plt.show(block=True)



def plot_node_degree_loglog_sequence(real_data_list, generated_graphs, dataset, last_flag, save_dir="plots"):
    """
    Plots degree per node in log-log space (one dot per node, not aggregated counts).
    Top row = real graphs, bottom row = generated graphs.
    Should be biased if comparison is not between same type of graphs, sequences vs single graphs.
    """
    num_graphs = len(real_data_list)
    fig, axs = plt.subplots(2, num_graphs, figsize=(4 * num_graphs, 8))

    for i in range(num_graphs):
        ax_real = axs[0, i] if num_graphs > 1 else axs[0]
        ax_gen = axs[1, i] if num_graphs > 1 else axs[1]

        data = real_data_list[i]
        G = nx.Graph()
        G.add_edges_from(data.edge_index.t().tolist())

        if last_flag == True:
            encounter_meta_data_struct = get_graph_encounter_meta_data(data, dataset)
            last_encounter_batch_id = encounter_meta_data_struct["last_encounter_batch_id"]
            last_encounter_nodes = find_connected_nodes(G, last_encounter_batch_id)
            G = G.subgraph(last_encounter_nodes).copy()

        degrees = np.array([deg for _, deg in G.degree()])
        sorted_deg = np.sort(degrees)[::-1]
        ax_real.scatter(np.arange(1, len(sorted_deg)+1), sorted_deg, marker='o')
        ax_real.set_xscale('log')
        ax_real.set_yscale('log')
        ax_real.set_title(f"Real Graph {i+1} Node Degrees (log-log)")
        ax_real.set_xlabel("Node Rank (log)")
        ax_real.set_ylabel("Degree (log)")

        encounter_graphs = generated_graphs[i][0]
        G_gen, gen_colors = generate_sequence_nx_graph(encounter_graphs, data, dataset)
        degrees_g = np.array([deg for _, deg in G_gen.degree()])
        sorted_deg_g = np.sort(degrees_g)[::-1]
        ax_gen.scatter(np.arange(1, len(sorted_deg_g)+1), sorted_deg_g, marker='o')
        ax_gen.set_xscale('log')
        ax_gen.set_yscale('log')
        ax_gen.set_title(f"Generated Graph {i+1} Node Degrees (log-log)")
        ax_gen.set_xlabel("Node Rank (log)")
        ax_gen.set_ylabel("Degree (log)")

    plt.tight_layout()

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "plot_node_degree_loglog.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved graph figure to {save_path}")

    plt.show(block=True)

def plot_visit_length_distribution(real_data_list, generated_graphs_seq,
                                   dataset=None, max_visits=50,
                                   save_path=None, show_plot=True):
    """
    Plot visit length distribution for real vs. synthetic patient data as line plot.
    """

    def count_encounters_generated(gen_seq):
        if gen_seq is None or len(gen_seq) == 0:
            return 0
        if isinstance(gen_seq[0], list):
            patient_sequence = gen_seq[0]
        else:
            patient_sequence = gen_seq
        return len(patient_sequence)

    print("Counting real data visit lengths...")
    real_visit_lengths = []
    for data in real_data_list:
        meta_id = data.meta_id.item()
        encounter_time_dict = dataset.meta[meta_id]["encounter_time_dict"]
        visit_count = len(encounter_time_dict)

        if visit_count > 0 and visit_count <= max_visits:
            real_visit_lengths.append(visit_count)

    print(f"Real data: {len(real_visit_lengths)} patients")
    print(
        f"Real data range: {min(real_visit_lengths) if real_visit_lengths else 0} to {max(real_visit_lengths) if real_visit_lengths else 0}")

    print("Counting generated data visit lengths...")
    generated_visit_lengths = []
    for gen_seq in generated_graphs_seq:
        visit_count = count_encounters_generated(gen_seq)
        if visit_count > 0 and visit_count <= max_visits:
            generated_visit_lengths.append(visit_count)

    print(f"Generated data: {len(generated_visit_lengths)} patients")
    print(
        f"Generated data range: {min(generated_visit_lengths) if generated_visit_lengths else 0} to {max(generated_visit_lengths) if generated_visit_lengths else 0}")

    real_counter = Counter(real_visit_lengths)
    gen_counter = Counter(generated_visit_lengths)

    visit_lengths = range(1, max_visits + 1)
    real_counts = [real_counter.get(v, 0) for v in visit_lengths]
    gen_counts = [gen_counter.get(v, 0) for v in visit_lengths]

    print(f"\nReal counts (first 20): {real_counts[:20]}")
    print(f"Generated counts (first 20): {gen_counts[:20]}")

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(visit_lengths, real_counts,
            label='Real Data', linewidth=2, marker='o', markersize=4,
            alpha=0.8, color='#667eea')
    ax.plot(visit_lengths, gen_counts,
            label='Synthetic Data', linewidth=2, marker='s', markersize=4,
            alpha=0.8, color='#f093fb')

    ax.set_xlabel('Visit Length (Number of Encounters)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Patient Trajectory Lengths: Real vs. Synthetic Data',
                 fontsize=14, fontweight='bold', pad=20)

    ax.set_xlim(0, max_visits + 1)
    tick_positions = list(range(0, max_visits + 1, 5))
    ax.set_xticks(tick_positions)

    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3, linestyle='--')

    real_mean = np.mean(real_visit_lengths) if real_visit_lengths else 0
    real_median = np.median(real_visit_lengths) if real_visit_lengths else 0
    gen_mean = np.mean(generated_visit_lengths) if generated_visit_lengths else 0
    gen_median = np.median(generated_visit_lengths) if generated_visit_lengths else 0

    stats_text = (
        f'Real Data:\n'
        f'  N = {len(real_visit_lengths)}\n'
        f'  Mean = {real_mean:.2f}\n'
        f'  Median = {real_median:.1f}\n\n'
        f'Synthetic Data:\n'
        f'  N = {len(generated_visit_lengths)}\n'
        f'  Mean = {gen_mean:.2f}\n'
        f'  Median = {gen_median:.1f}'
    )

    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nFigure saved to: {save_path}")

    if show_plot:
        plt.show()

    return fig, ax

def plot_comorbidity_comparison(real_data_list, generated_graphs_seq, dataset,
                                save_dir="plots", top_n=10):
    """
    Compare frequency of top-N comorbidities (Condition codes) between real and generated data.

    Args:
        real_data_list: List of real patient graphs
        generated_graphs_seq: List of generated graph sequences
        dataset: Dataset object with label mappings
        save_dir: Directory to save plot
        top_n: Number of top comorbidities to plot
    """
    from collections import Counter
    import matplotlib.pyplot as plt
    import os

    id_to_labels_map = dataset.id_to_labels_map
    id_to_labels_map_with_types = dataset.id_to_labels_map_with_types

    real_condition_counts = Counter()

    for data in real_data_list:
        meta_id = data.meta_id.item()
        encounters = dataset.meta[meta_id]["y_hat_batch_all_encs"]

        for enc_name, label_vector in encounters.items():
            code_indices = torch.nonzero(label_vector).squeeze(-1).tolist()
            if isinstance(code_indices, int):
                code_indices = [code_indices]

            for code_idx in code_indices:
                if code_idx in dataset.id_to_labels_map:
                    label = dataset.id_to_labels_map[code_idx]
                    if label in dataset.id_to_labels_map_with_types:
                        if dataset.id_to_labels_map_with_types[label] == "Condition":
                            real_condition_counts[label] += 1

    gen_condition_counts = Counter()

    for i, generated_seq in enumerate(generated_graphs_seq):
        encounter_graphs = generated_seq[0]
        data = real_data_list[i]

        if i == 0:
            print(f"\n🔍 COMORBIDITY DEBUG:")
            print(f"  generated_seq type: {type(generated_seq)}")
            print(f"  generated_seq length: {len(generated_seq)}")
            print(f"  encounter_graphs type: {type(encounter_graphs)}")
            print(f"  encounter_graphs length: {len(encounter_graphs)}")
            print(f"  First encounter type: {type(encounter_graphs[0])}")

        for edges, node_types in encounter_graphs:
            active_indices = torch.nonzero(node_types).squeeze()
            if active_indices.numel() == 0:
                continue

            if active_indices.dim() == 0:
                active_indices = active_indices.unsqueeze(0)

            for idx in active_indices:
                label_idx = idx.item()
                if label_idx in id_to_labels_map:
                    label = id_to_labels_map[label_idx]
                    if label in id_to_labels_map_with_types:
                        node_type = id_to_labels_map_with_types[label]
                        if node_type == "Condition":
                            gen_condition_counts[label] += 1

    top_real_conditions = real_condition_counts.most_common(top_n)
    top_labels = [label for label, count in top_real_conditions]

    print("\n" + "=" * 70)
    print("DEBUG COMORBIDITY - TOP 10:")
    print("=" * 70)
    print("\nREAL DATA:")
    for i, (label, count) in enumerate(real_condition_counts.most_common(10)):
        print(f"  {i + 1:2d}. {label:20s} → {count:6d}")

    print("\nGENERATED DATA:")
    for i, (label, count) in enumerate(gen_condition_counts.most_common(10)):
        print(f"  {i + 1:2d}. {label:20s} → {count:6d}")
    print("=" * 70 + "\n")

    real_counts = [real_condition_counts[label] for label in top_labels]
    gen_counts = [gen_condition_counts[label] for label in top_labels]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = range(len(top_labels))
    width = 0.35

    ax.bar([i - width / 2 for i in x], real_counts, width, label='Real Data',
           color='#667eea', alpha=0.8, edgecolor='black')
    ax.bar([i + width / 2 for i in x], gen_counts, width, label='Synthetic Data',
           color='#f093fb', alpha=0.8, edgecolor='black')

    ax.set_xlabel('Condition Code', fontsize=12, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} Comorbidities: Real vs. Synthetic Data',
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(top_labels, rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    total_real = sum(real_counts)
    total_gen = sum(gen_counts)
    stats_text = (
        f'Real Data:\n'
        f'  Total occurrences: {total_real}\n'
        f'  Unique conditions: {len(real_condition_counts)}\n\n'
        f'Synthetic Data:\n'
        f'  Total occurrences: {total_gen}\n'
        f'  Unique conditions: {len(gen_condition_counts)}'
    )

    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "comorbidity_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved comorbidity comparison to: {save_path}")

    print(f"\n{'=' * 60}")
    print(f"TOP {top_n} COMORBIDITIES COMPARISON")
    print(f"{'=' * 60}")
    print(f"{'Condition':<15} {'Real':>10} {'Synthetic':>10} {'Difference':>12}")
    print(f"{'-' * 60}")
    for label, real_count, gen_count in zip(top_labels, real_counts, gen_counts):
        diff = gen_count - real_count
        diff_str = f"{diff:+d}" if diff != 0 else "0"
        print(f"{label:<15} {real_count:>10} {gen_count:>10} {diff_str:>12}")
    print(f"{'=' * 60}")
    print(f"{'TOTAL':<15} {total_real:>10} {total_gen:>10}")
    print(f"{'=' * 60}\n")

    plt.show(block=True)

    return top_labels, real_counts, gen_counts


def plot_comorbidity_comparison_d(real_data_list, generated_graphs_seq, dataset,
                                save_dir="plots", top_n=10):
    """
    Compare frequency of top-N comorbidities (Condition codes) between real and generated data.

    Args:
        real_data_list: List of real patient graphs
        generated_graphs_seq: List of generated graph sequences
        dataset: Dataset object with label mappings
        save_dir: Directory to save plot
        top_n: Number of top comorbidities to plot
    """
    from collections import Counter
    import matplotlib.pyplot as plt
    import os

    id_to_labels_map = dataset.id_to_labels_map
    id_to_labels_map_with_types = dataset.id_to_labels_map_with_types

    real_condition_counts = Counter()

    for data in real_data_list:
        meta_id = data.meta_id.item()
        node_content_list = dataset.meta[meta_id]["node_content_list"]

        for label in node_content_list:
            if label in id_to_labels_map_with_types:
                node_type = id_to_labels_map_with_types[label]
                if node_type == "Condition":
                    real_condition_counts[label] += 1

    gen_condition_counts = Counter()

    for i, generated_seq in enumerate(generated_graphs_seq):
        encounter_graphs = generated_seq[0]
        data = real_data_list[i]

        if i == 0:
            print(f"\n🔍 COMORBIDITY DEBUG:")
            print(f"  generated_seq type: {type(generated_seq)}")
            print(f"  generated_seq length: {len(generated_seq)}")
            print(f"  encounter_graphs type: {type(encounter_graphs)}")
            print(f"  encounter_graphs length: {len(encounter_graphs)}")
            print(f"  First encounter type: {type(encounter_graphs[0])}")

        for edges, node_types in encounter_graphs:
            active_indices = torch.nonzero(node_types).squeeze()
            if active_indices.numel() == 0:
                continue

            if active_indices.dim() == 0:
                active_indices = active_indices.unsqueeze(0)

            for idx in active_indices:
                label_idx = idx.item()
                if label_idx in id_to_labels_map:
                    label = id_to_labels_map[label_idx]
                    if label in id_to_labels_map_with_types:
                        node_type = id_to_labels_map_with_types[label]
                        if node_type == "Condition":
                            gen_condition_counts[label] += 1

    top_real_conditions = real_condition_counts.most_common(top_n)
    top_labels = [label for label, count in top_real_conditions]

    print("\n" + "=" * 70)
    print("DEBUG COMORBIDITY - TOP 10:")
    print("=" * 70)
    print("\nREAL DATA:")
    for i, (label, count) in enumerate(real_condition_counts.most_common(10)):
        print(f"  {i + 1:2d}. {label:20s} → {count:6d}")

    print("\nGENERATED DATA:")
    for i, (label, count) in enumerate(gen_condition_counts.most_common(10)):
        print(f"  {i + 1:2d}. {label:20s} → {count:6d}")
    print("=" * 70 + "\n")

    real_counts = [real_condition_counts[label] for label in top_labels]
    gen_counts = [gen_condition_counts[label] for label in top_labels]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = range(len(top_labels))
    width = 0.35

    ax.bar([i - width / 2 for i in x], real_counts, width, label='Real Data',
           color='#667eea', alpha=0.8, edgecolor='black')
    ax.bar([i + width / 2 for i in x], gen_counts, width, label='Synthetic Data',
           color='#f093fb', alpha=0.8, edgecolor='black')

    ax.set_xlabel('Condition Code', fontsize=12, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} Comorbidities: Real vs. Synthetic Data',
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(top_labels, rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    total_real = sum(real_counts)
    total_gen = sum(gen_counts)
    stats_text = (
        f'Real Data:\n'
        f'  Total occurrences: {total_real}\n'
        f'  Unique conditions: {len(real_condition_counts)}\n\n'
        f'Synthetic Data:\n'
        f'  Total occurrences: {total_gen}\n'
        f'  Unique conditions: {len(gen_condition_counts)}'
    )

    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "comorbidity_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved comorbidity comparison to: {save_path}")

    print(f"\n{'=' * 60}")
    print(f"TOP {top_n} COMORBIDITIES COMPARISON")
    print(f"{'=' * 60}")
    print(f"{'Condition':<15} {'Real':>10} {'Synthetic':>10} {'Difference':>12}")
    print(f"{'-' * 60}")
    for label, real_count, gen_count in zip(top_labels, real_counts, gen_counts):
        diff = gen_count - real_count
        diff_str = f"{diff:+d}" if diff != 0 else "0"
        print(f"{label:<15} {real_count:>10} {gen_count:>10} {diff_str:>12}")
    print(f"{'=' * 60}")
    print(f"{'TOTAL':<15} {total_real:>10} {total_gen:>10}")
    print(f"{'=' * 60}\n")

    plt.show(block=True)

    return top_labels, real_counts, gen_counts

def evaluate_successor_successor_edges(model, data_list, dataset, context, device=None):
    """
    Evaluates edge prediction accuracy separately for:
    1. Star edges (Encounter → Successor)
    2. Successor-Successor edges
    """
    import torch
    from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score

    if device is None:
        device = next(model.parameters()).device

    model.eval()

    star_preds = []
    star_labels = []
    succ_preds = []
    succ_labels = []

    with torch.no_grad():
        for data in data_list:
            data = data.to(device)

            batch_tensor = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

            mu_q_pool, logstd_q_pool, mu_q_local, logstd_q_local = model.encoder(
                data.x,
                data.edge_index,
                data,
                batch_tensor,
                context,
                dataset
            )

            z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)

            h_hazard = model.init_hazard_mlp(z_pool[0])
            h_struct = model.init_structure_mlp(z_pool[0])

            meta = dataset.meta[data.meta_id.item()]
            encounter_names = list(meta['encounter_id_dict'].keys())

            for enc_idx, encounter_name in enumerate(encounter_names):
                if enc_idx > 0:
                    x_node = model.decoder_step_token.unsqueeze(0)

                    h_hazard_new, _ = model.hazard_gru(
                        x_node.unsqueeze(0),
                        h_hazard.unsqueeze(0).unsqueeze(0)
                    )
                    h_hazard_new = model.hazard_gru_norm(h_hazard_new)
                    h_hazard = h_hazard_new.squeeze(0).squeeze(0)

                    h_struct_new, _ = model.structure_gru(
                        x_node.unsqueeze(0),
                        h_struct.unsqueeze(0).unsqueeze(0)
                    )
                    h_struct_new = model.structure_gru_norm(h_struct_new)
                    h_struct = h_struct_new.squeeze(0).squeeze(0)

                pos_edges, neg_edges, num_nodes = model.get_true_adjacency_for_encounter(
                    data, encounter_name, dataset
                )

                if num_nodes <= 1 or pos_edges.shape[1] == 0:
                    continue

                z_encounter = model.z_mlp(h_struct)
                z_encounter = z_encounter.view(-1)

                node_types_gt = model.get_node_types_for_encounter(
                    data,
                    encounter_name,
                    dataset
                )

                z_nodes = []
                type_emb_dim = model.successor_type_embedding.embedding_dim

                padding = torch.zeros(type_emb_dim, device=z_encounter.device)
                z_nodes.append(torch.cat([z_encounter, padding], dim=-1))

                for node_idx in range(1, num_nodes):
                    node_base = model.node_embedding_generator(h_struct).view(-1)
                    type_idx = node_types_gt[node_idx]

                    if 0 <= type_idx < model.successor_type_embedding.num_embeddings:
                        type_emb = model.successor_type_embedding(type_idx)
                        node_emb = torch.cat([node_base, type_emb], dim=-1)
                    else:
                        node_emb = torch.cat(
                            [node_base, torch.zeros(type_emb_dim, device=node_base.device)],
                            dim=-1
                        )

                    z_nodes.append(node_emb)

                z_nodes = torch.stack(z_nodes)

                all_edges = torch.cat([pos_edges, neg_edges], dim=1) if neg_edges.shape[1] > 0 else pos_edges
                all_labels = torch.cat([
                    torch.ones(pos_edges.shape[1]),
                    torch.zeros(neg_edges.shape[1])
                ]) if neg_edges.shape[1] > 0 else torch.ones(pos_edges.shape[1])

                edge_scores = model.edge_scorer(z_encounter, z_nodes, all_edges, sigmoid=True)
                edge_scores = edge_scores.cpu()

                for edge_idx in range(all_edges.shape[1]):
                    i, j = all_edges[0, edge_idx].item(), all_edges[1, edge_idx].item()
                    pred = edge_scores[edge_idx].item()
                    label = all_labels[edge_idx].item()

                    if i == 0 or j == 0:
                        star_preds.append(pred)
                        star_labels.append(label)
                    else:
                        succ_preds.append(pred)
                        succ_labels.append(label)

    results = {}

    if len(star_preds) > 0:
        star_preds = torch.tensor(star_preds)
        star_labels = torch.tensor(star_labels)

        results['star'] = {
            'count': len(star_preds),
            'auc': roc_auc_score(star_labels, star_preds) if len(torch.unique(star_labels)) > 1 else None,
            'ap': average_precision_score(star_labels, star_preds) if len(torch.unique(star_labels)) > 1 else None,
            'accuracy': accuracy_score(star_labels, (star_preds > 0.5).long()),
            'avg_loss': torch.nn.functional.binary_cross_entropy(star_preds, star_labels).item()
        }

    if len(succ_preds) > 0:
        succ_preds = torch.tensor(succ_preds)
        succ_labels = torch.tensor(succ_labels)

        results['successor_successor'] = {
            'count': len(succ_preds),
            'auc': roc_auc_score(succ_labels, succ_preds) if len(torch.unique(succ_labels)) > 1 else None,
            'ap': average_precision_score(succ_labels, succ_preds) if len(torch.unique(succ_labels)) > 1 else None,
            'accuracy': accuracy_score(succ_labels, (succ_preds > 0.5).long()),
            'avg_loss': torch.nn.functional.binary_cross_entropy(succ_preds, succ_labels).item()
        }

    return results

def collect_all_degrees(real_data_list, generated_graphs, dataset=None, sequence=False):
    real_degrees = []
    gen_degrees = []

    for i, data in enumerate(real_data_list):
        G = nx.Graph()
        G.add_edges_from(data.edge_index.t().tolist())
        real_degrees.extend([deg for _, deg in G.degree()])

        if not sequence:
            edge_index, _ = generated_graphs[i]
            Gg = nx.Graph()
            Gg.add_edges_from(edge_index.t().tolist())
        else:
            encounter_graphs = generated_graphs[i][0]
            Gg, _ = generate_sequence_nx_graph(encounter_graphs, data, dataset)

        gen_degrees.extend([deg for _, deg in Gg.degree()])

    return real_degrees, gen_degrees

def plot_global_degree_distribution_alternative_appearance(real_degrees, gen_degrees, save_dir="plots"):
    plt.figure(figsize=(6, 5))

    max_deg = max(max(real_degrees), max(gen_degrees))
    bins = np.arange(1, max_deg + 2)

    real_hist, _ = np.histogram(real_degrees, bins=bins, density=True)
    gen_hist, _ = np.histogram(gen_degrees, bins=bins, density=True)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    plt.plot(bin_centers, real_hist, 'o-', label="Real", color='black', markersize=4, linewidth=1)
    plt.plot(bin_centers, gen_hist, 's-', label="Generated", color='red', markersize=4, linewidth=1)

    plt.xscale("log")
    plt.yscale("log")

    plt.xlabel("Node degree", fontsize=12)
    plt.ylabel("Probability", fontsize=12)
    plt.title("Global Node Degree Distribution", fontsize=14)
    plt.legend()
    plt.grid(True, which="both", ls="--", lw=0.5)

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "global_degree_distribution.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.show(block=True)

    print(f"Saved to {path}")

def plot_global_degree_distribution(real_degrees, gen_degrees, save_dir="plots"):
    plt.figure(figsize=(6, 5))

    max_deg = max(max(real_degrees), max(gen_degrees))
    bins = range(0, max_deg + 2)

    plt.hist(
        real_degrees,
        bins=bins,
        density=True,
        alpha=0.6,
        label="Real",
        edgecolor="black"
    )

    plt.hist(
        gen_degrees,
        bins=bins,
        density=True,
        alpha=0.6,
        label="Generated",
        edgecolor="black"
    )

    plt.xscale("log")
    plt.yscale("log")

    plt.xlabel("Node degree")
    plt.ylabel("Probability")
    plt.title("Global Node Degree Distribution")
    plt.legend()
    plt.grid(True)

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "global_degree_distribution.png")
    plt.savefig(path, dpi=300)
    plt.show(block=True)

    print(f"Saved to {path}")


def visualize_generated_vs_real(model, data_list, context, dataset, num_graphs=4, random_sample=False, last_flag = False):

    is_paris_model = not hasattr(model, 'init_hazard_mlp')

    node_type_map = {
        0: 'red', 1: 'blue', 2: 'green', 3: 'orange',
        4: 'purple', 5: 'cyan', 6: 'magenta', 7: 'yellow'
    }

    real_data_list = data_list[:num_graphs]

    device = next(model.parameters()).device


    if not is_paris_model and not hasattr(model, 'no_edge'):
        all_records = [
            extract_temporal_dynamics(model, data, dataset, device)
            for data in data_list
        ]


    if hasattr(model, "experts") == True:
        from src.analysis.moe_analysis import MoE_Analyzer
        analyzer = MoE_Analyzer(model, dataset, device)
        gate_matrix, _ = analyzer.collect_gate_activations(data_list)

        analyzer.plot_gate_distribution(gate_matrix, save_path="plots/gates.png")

        cohorts, info = analyzer.discover_cohorts(data_list)
        analyzer.plot_cohort_visualization(data_list, cohorts, info,
                                           save_path="plots/cohorts.png")

        expert_stats = analyzer.analyze_expert_specialization(data_list)
        analyzer.print_analysis_summary(gate_matrix, info, expert_stats)

    if not is_paris_model and not hasattr(model, 'no_edge'):
        mean_hazard = analyze_mean_hazard(all_records)
        slopes = analyze_hazard_slopes(all_records)
        jumps = analyze_hazard_jumps(all_records)
        complexity_corr = analyze_complexity_hazard_correlation(all_records)

        print("Mean hazard:", mean_hazard)
        print("Hazard slope stats:", slopes.mean(), slopes.std())
        print("Complexity ↔ hazard:", complexity_corr)

        plot_mean_hazard(mean_hazard)
        plot_hazard_slope_distribution(slopes)
        print("\n" + "=" * 80)
        print("STRUCTURAL CHECKPOINT ANALYSIS")
        print("=" * 80)
        plot_complexity_vs_hazard(all_records, bins=10)
        plot_hazard_jumps(jumps, top_k=50)

        print("\n" + "=" * 80)
        print("HAZARD ANALYSIS")
        print("=" * 80)

        time_weights, history_weights = analyze_hazard_weights(model)

        print("\nCollecting hazard predictions across all patients...")
        hazard_by_time, trajectory_lengths = collect_model_hazard_predictions(
            model, data_list, dataset, context, device=device
        )

        empirical_h, model_h_mean, model_h_std = plot_model_vs_empirical_hazard(
            hazard_by_time, trajectory_lengths, max_t=30, save_dir="plots"
        )

        records, correlations = analyze_time_effect(
            model, data_list, dataset, context, device=device, save_dir="plots"
        )

        print("\n" + "=" * 80)
        print("END HAZARD ANALYSIS")
        print("=" * 80)


        print("\n" + "=" * 80)
        print("CRITICAL JUNCTURE INVESTIGATION")
        print("=" * 80)

        codes_critical, codes_other = analyze_critical_juncture(data_list, dataset, critical_t=[3, 4, 5])
        early_enders, long_survivors = analyze_trajectory_divergence(data_list, dataset, split_t=5)


    if not is_paris_model and not hasattr(model, 'no_edge'):
        generated_graphs_seq = [
            generate_graph_sequence_with_adjacency(
                model, data, context, random_sample=random_sample, dataset=dataset
            ) for data in real_data_list
        ]

        generated_graphs_seq_all = [
            generate_graph_sequence_with_adjacency(
                model, data, context, random_sample=random_sample, dataset=dataset
            ) for data in data_list
        ]
    else:
        generated_graphs_seq = [
            model.generate_sequence(
                data, context, random_sample=random_sample, dataset=dataset
            ) for data in real_data_list
        ]

        generated_graphs_seq_all = [
            model.generate_sequence(
                data, context, random_sample=random_sample, dataset=dataset
            ) for data in data_list
        ]

    from src.utils.export_synthetic_patients import save_generated_batch_as_jsons
    save_generated_batch_as_jsons(
        generated_objects=generated_graphs_seq_all,
        dataset=dataset,
        output_dir="data"
    )


    from src.utils.pattern_reproduction_analysis import compare_real_vs_generated
    compare_real_vs_generated(
        real_data=data_list,
        generated_graphs=generated_graphs_seq_all,
        dataset=dataset,
        output_dir="pattern_reproduction_results"
    )

    from src.utils.pattern_medical_examples import analyze_recurring_patterns

    print("\n" + "🔬" * 40)
    print("MEDICAL PATTERN EXAMPLES")
    print("🔬" * 40 + "\n")

    analyze_recurring_patterns(
        real_data=data_list,
        generated_graphs=generated_graphs_seq_all,
        dataset=dataset,
        output_dir="pattern_examples"
    )


    if not is_paris_model and not hasattr(model, 'no_edge'):
        print("\n" + "=" * 80)
        print("EDGE TYPE EVALUATION (Star vs Successor-Successor)")
        print("=" * 80)

        edge_eval = evaluate_successor_successor_edges(model, data_list, dataset, context)

        if 'star' in edge_eval:
            print(f"\n✅ STAR EDGES (Encounter → Successor):")
            print(f"   Count:     {edge_eval['star']['count']}")
            print(f"   AUC:       {edge_eval['star']['auc']:.4f}" if edge_eval['star']['auc'] else "   AUC:       N/A")
            print(f"   AP:        {edge_eval['star']['ap']:.4f}" if edge_eval['star']['ap'] else "   AP:        N/A")
            print(f"   Accuracy:  {edge_eval['star']['accuracy']:.4f}")
            print(f"   Avg Loss:  {edge_eval['star']['avg_loss']:.4f}")

        if 'successor_successor' in edge_eval:
            print(f"\n❌ SUCCESSOR-SUCCESSOR EDGES:")
            print(f"   Count:     {edge_eval['successor_successor']['count']}")
            print(f"   AUC:       {edge_eval['successor_successor']['auc']:.4f}" if edge_eval['successor_successor'][
                'auc'] else "   AUC:       N/A")
            print(f"   AP:        {edge_eval['successor_successor']['ap']:.4f}" if edge_eval['successor_successor'][
                'ap'] else "   AP:        N/A")
            print(f"   Accuracy:  {edge_eval['successor_successor']['accuracy']:.4f}")
            print(f"   Avg Loss:  {edge_eval['successor_successor']['avg_loss']:.4f}")

        print("\n" + "=" * 80)

        print("\n" + "=" * 80)
        print("CREATING ANIMATED GRAPH GENERATION VISUALIZATION")
        print("=" * 80)


    from src.utils.collect_model_stats import collect_and_save_model_stats
    collect_and_save_model_stats(
        model_name="plain temporal ft",
        data_list=data_list,
        generated_graphs_seq_all=generated_graphs_seq_all,
        dataset=dataset,
        output_dir="eval_results",
        max_visits=50,
        top_n=20,
    )

    plot_visit_length_distribution(
        data_list,
        generated_graphs_seq_all,
        dataset=dataset,
        max_visits=50,
        save_path='visit_length_distribution.png',
        show_plot=True
    )

    plot_comorbidity_comparison(
        data_list,
        generated_graphs_seq_all,
        dataset,
        save_dir="plots",
        top_n=10
    )

    plot_procedure_comparison(
        data_list,
        generated_graphs_seq_all,
        dataset,
        save_dir="plots",
        top_n=10
    )

    plot_graphs_with_labels_sequence(real_data_list, generated_graphs_seq, dataset=dataset)
    plot_degree_distributions(real_data_list, generated_graphs_seq, dataset=dataset, last_flag=last_flag, sequence=True)

    print("\n" + "=" * 80)
    print("GLOBAL DEGREE DISTRIBUTION (ALL GRAPHS)")
    print("=" * 80)

    real_degrees, gen_degrees = collect_all_degrees(
        real_data_list=data_list,
        generated_graphs=generated_graphs_seq_all,
        dataset=dataset,
        sequence=True
    )

    plot_global_degree_distribution(
        real_degrees,
        gen_degrees,
        save_dir="plots"
    )

    plot_degree_distributions_loglog(real_data_list, generated_graphs_seq, dataset=dataset, last_flag=last_flag, sequence=True)
    plot_node_degree_loglog(real_data_list, generated_graphs_seq, dataset=dataset, last_flag=last_flag, sequence=True)

    all_generated_graphs = [
        generate_graph_sequence_with_adjacency(
            model, data, context, random_sample=random_sample, dataset=dataset
        ) for data in data_list
    ]

    plot_wl_kernel_distribution_comparison(data_list, all_generated_graphs, bin_width=0.1, n_iter=7, dataset=dataset, last_flag=last_flag, sequence=True)
    plot_wl_kernel_structures_only(data_list, all_generated_graphs, bin_width=0.1, n_iter=7, dataset=dataset, last_flag=last_flag, sequence=True)
    plot_wl_kernel_structures_only_optimized(data_list, all_generated_graphs, bin_width=0.1, n_iter=7, dataset=dataset, last_flag=last_flag, sequence=True)
    plot_sp_kernel_structures_only(data_list, all_generated_graphs, bin_width=0.1, dataset=dataset, last_flag=last_flag, sequence=True)




    all_real_data = data_list[:]
    all_generated_graphs = [
        generate_graph_from_latent(model, data, context, node_type_map)
        for data in all_real_data
    ]


    mmd2, pair_sims = compute_wl_mmd_with_checks(all_real_data, all_generated_graphs, n_iter=10, verbose=True)


def evaluate_multi_label_graph_predictions(model, data_list, context, label_map, threshold=0.5):
    """
    Compute per-graph multi-label statistics: match rate (Jaccard), precision, recall, F1.
    Display histograms and summary statistics.
    """
    match_rates = []
    precisions = []
    recalls = []
    f1s = []

    model.eval()
    for data in tqdm(data_list, desc="Evaluating graphs"):
        batch_tensor = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)
        mu_q_pool, logstd_q_pool, _, _ = model.encoder(data.x, data.edge_index, data, batch_tensor, context)
        z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)

        logits = model.feature_decoder(z_pool)
        pred_labels = (torch.sigmoid(logits).squeeze(0) > threshold).nonzero(as_tuple=True)[0]

        true_labels = data.y_hat

        true_vector = torch.zeros(len(label_map), dtype=torch.float)
        for idx in true_labels:
            if idx >= 0:
                true_vector[idx] = 1.0

        pred_vector = torch.zeros(len(label_map), dtype=torch.float)
        for idx in pred_labels:
            if idx >= 0:
                pred_vector[idx] = 1.0

        intersection = (true_vector * pred_vector).sum().item()
        union = (true_vector + pred_vector).clamp(0, 1).sum().item()
        match_rate = intersection / union if union > 0 else 0

        TP = intersection
        FP = ((pred_vector == 1) & (true_vector == 0)).sum().item()
        FN = ((true_vector == 1) & (pred_vector == 0)).sum().item()

        precision = TP / (TP + FP + 1e-8)
        recall = TP / (TP + FN + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        match_rates.append(match_rate)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    def print_stats(name, values):
        values = np.array(values)
        print(
            f"{name}: mean={values.mean():.3f}, median={np.median(values):.3f}, min={values.min():.3f}, max={values.max():.3f}")

    print_stats("Match rate (Jaccard)", match_rates)
    print_stats("Precision", precisions)
    print_stats("Recall", recalls)
    print_stats("F1 score", f1s)

    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.hist(match_rates, bins=20, color='skyblue')
    plt.title("Match Rate (Jaccard) per Graph")
    plt.subplot(2, 2, 2)
    plt.hist(precisions, bins=20, color='lightgreen')
    plt.title("Precision per Graph")
    plt.subplot(2, 2, 3)
    plt.hist(recalls, bins=20, color='salmon')
    plt.title("Recall per Graph")
    plt.subplot(2, 2, 4)
    plt.hist(f1s, bins=20, color='violet')
    plt.title("F1 Score per Graph")
    plt.tight_layout()
    plt.show()


import torch
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score


def summarize_graph_predictions(model, data_list, context, label_map, threshold=0.5, dataset=None):
    """
    Compute summary statistics and plots for overall quality over a list of graphs.
    """
    model.eval()

    all_true_labels = []
    all_pred_labels = []

    index_to_label = {v: k for k, v in label_map.items()}

    for data in data_list:
        batch_tensor = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)
        mu_q_pool, logstd_q_pool, _, _ = model.encoder(data.x, data.edge_index, data, batch_tensor, context)
        z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)

        logits = model.feature_decoder(z_pool)
        pred_vector = (torch.sigmoid(logits).squeeze(0) > threshold).cpu()
        pred_indices = torch.nonzero(pred_vector, as_tuple=True)[0].tolist()
        pred_labels = [index_to_label[i] for i in pred_indices]

        meta_id_val = data.meta_id.item()
        node_content_list = dataset.meta[meta_id_val]["node_content_list"]

        all_true_labels.extend(node_content_list)
        all_pred_labels.extend(pred_labels)

    true_set = set(all_true_labels)
    pred_set = set(all_pred_labels)
    correct = true_set & pred_set
    missed = true_set - pred_set
    wrong = pred_set - true_set

    print("Overall Correct predictions:", correct)
    print("Overall Missed (false negatives):", missed)
    print("Overall Wrong (false positives):", wrong)
    print("Num correct:", len(correct))
    print("Num missed:", len(missed))
    print("Num wrong:", len(wrong))

    counts = [len(correct), len(missed), len(wrong)]
    labels = ["Correct", "Missed", "Wrong"]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, counts, color=['green', 'orange', 'red'])
    plt.title("Overall Prediction Summary")
    plt.ylabel("Number of labels")
    plt.show()

    all_labels_union = list(true_set | pred_set)
    y_true_binary = [[1 if label in node_content_list else 0 for label in all_labels_union] for node_content_list in
                     [all_true_labels]]
    y_pred_binary = [[1 if label in pred_labels else 0 for label in all_labels_union] for pred_labels in
                     [all_pred_labels]]

    precision = precision_score(y_true_binary[0], y_pred_binary[0], zero_division=0)
    recall = recall_score(y_true_binary[0], y_pred_binary[0], zero_division=0)
    f1 = f1_score(y_true_binary[0], y_pred_binary[0], zero_division=0)

    print(f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1-score: {f1:.3f}")



def show_graph_labels(model, data, context, label_map, threshold=0.5, dataset=None):
    """
    Print all true labels per node and predicted labels for a single graph.
    """
    model.eval()
    batch_tensor = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)
    mu_q_pool, logstd_q_pool, _, _ = model.encoder(data.x, data.edge_index, data, batch_tensor, context)
    z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)

    logits = model.feature_decoder(z_pool)
    pred_vector = (torch.sigmoid(logits).squeeze(0) > threshold).cpu()

    meta_id_val = data.meta_id.item()
    node_content_list = dataset.meta[meta_id_val]["node_content_list"]

    for i, idx in enumerate(data.y_hat):
        if idx >= 0:
            label_name = [k for k, v in label_map.items() if v == int(idx)]

    pred_indices = torch.nonzero(pred_vector, as_tuple=True)[0].tolist()
    index_to_label = {v: k for k, v in label_map.items()}
    pred_labels = [index_to_label[i] for i in pred_indices]
    print("\nPredicted labels for the graph:")
    print(pred_labels)

    true_set = set(node_content_list)
    pred_set = set(pred_labels)

    correct = true_set & pred_set
    missed = true_set - pred_set
    wrong = pred_set - true_set

    print("Correct predictions:", correct)
    print("Missed (false negatives):", missed)
    print("Wrong (false positives):", wrong)

    print("Num correct:", len(correct))
    print("Num missed:", len(missed))
    print("Num wrong:", len(wrong))

def extract_encounter_dict(graph_data):
    """
    Given one graph JSON (already loaded as dict), return a dict:
    { encounter_key: [all_node_keys_belonging_to_that_encounter] }
    """
    edges = graph_data.get("edges", [])
    encounter_dict = defaultdict(set)

    adjacency = defaultdict(list)
    for edge in edges:
        src, tgt = edge["source"], edge["target"]
        adjacency[src].append(tgt)
        adjacency[tgt].append(src)

    encounter_nodes = [n["key"] for n in graph_data.get("nodes", []) if n["key"].startswith("Encounter:")]

    for enc in encounter_nodes:
        visited = set()
        q = deque([enc])
        while q:
            node = q.popleft()
            if node not in visited:
                visited.add(node)
                for neigh in adjacency[node]:
                    q.append(neigh)
        encounter_dict[enc] = visited

    return {k: list(v) for k, v in encounter_dict.items()}


def analyze_dataset(json_folder):
    """
    Over all JSONs in a folder, compute:
    - largest encounter size (#nodes)
    - largest trajectory length (#encounters per patient)
    - plots:
        * distribution of encounter sizes
        * distribution of trajectory lengths per patient
    """
    largest_encounter_size = 0
    largest_trajectory_length = 0

    encounter_sizes = []
    trajectory_lengths = []

    patient_encounters = defaultdict(set)
    patient_encounters_dict = defaultdict(dict)

    for file in os.listdir(json_folder):
        if not file.endswith(".json"):
            continue
        path = os.path.join(json_folder, file)
        try:
            with open(path, "r") as f:
                graph_data = json.load(f)
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(
                f"{e.msg} in file {path} (size={os.path.getsize(path)} bytes)",
                e.doc,
                e.pos,
            ) from e

        encounter_dict = extract_encounter_dict(graph_data)
        for enc, nodes in encounter_dict.items():
            encounter_sizes.append(len(nodes))
            if len(nodes) > largest_encounter_size:
                largest_encounter_size = len(nodes)

        patient_ref = graph_data.get("attributes", {}).get("patient_reference")
        if patient_ref:
            patient_encounters[patient_ref].update(encounter_dict.keys())
            patient_encounters_dict[patient_ref] = encounter_dict

    for patient, encs in patient_encounters.items():
        trajectory_lengths.append(len(encs))
        if len(encs) > largest_trajectory_length:
            largest_trajectory_length = len(encs)


    return {
        "largest_encounter_size": largest_encounter_size,
        "largest_trajectory_length": largest_trajectory_length,
        "patient_encounter_dict": patient_encounters_dict
    }


def generate_graph_sequence_with_adjacency(model, data_batch, context, random_sample=False,
                                           dataset=None, max_encounters=50):
    """
    Generate encounter sequences with SPARSE edge scoring

    COMPATIBLE WITH:
    - GVAE_paris_experi_loss_skip (2-level GRU encoder)
    - GVAE_paris_experi_attention (Transformer encoder)

    The decoder is identical in both models, so generation works the same way.
    Only the encoder (used for initial z_pool computation) differs.

    Key: Uses autoregressive labels + GRU update BEFORE predictions (corrected order)
    """
    import torch

    model.eval()
    device = next(model.parameters()).device
    data_batch = data_batch.to(device)

    encoder_type = "Unknown"
    if hasattr(model.encoder, 'transformer_pool'):
        encoder_type = "Transformer (attention model)"
    elif hasattr(model.encoder, 'encounter_gru_encoder'):
        encoder_type = "2-level GRU (loss_skip model)"

    print(f"\n{'=' * 70}")
    print(f"GENERATION WITH: {encoder_type}")
    print(f"{'=' * 70}")

    with torch.no_grad():
        if not random_sample:
            mu_q_pool, logstd_q_pool, _, _ = model.encoder(
                data_batch.x, data_batch.edge_index, data_batch,
                data_batch.batch, context, dataset
            )
            z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)
        else:
            latent_dim = model.encoder.latent_dim
            batch_size = data_batch.num_graphs
            z_pool = torch.randn(batch_size, latent_dim).to(device)

        print(f"z_pool shape: {z_pool.shape}")
        print(f"Batch size: {data_batch.num_graphs}")

        graphs_sequence_batch = []

        for graph_counter_id, graph_id in enumerate(data_batch.meta_id):
            print(f"\n{'=' * 60}")
            print(f"Processing Graph {graph_counter_id} (ID: {graph_id.item()})")
            print(f"{'=' * 60}")

            data_object_single = data_batch[graph_counter_id]
            label_vectors_per_encounter = dataset.meta[graph_id.item()]["y_hat_batch_all_encs"]

            print(f"Ground truth encounters: {len(label_vectors_per_encounter)}")

            encounter_graphs = []

            h_hazard = model.init_hazard_mlp(z_pool[graph_counter_id])
            h_struct = model.init_structure_mlp(z_pool[graph_counter_id])

            print(f"h_hazard shape after init: {h_hazard.shape}")
            print(f"h_struct shape after init: {h_struct.shape}")
            print(f"h_hazard stats: min={h_hazard.min():.4f}, max={h_hazard.max():.4f}, mean={h_hazard.mean():.4f}")
            print(f"h_struct stats: min={h_struct.min():.4f}, max={h_struct.max():.4f}, mean={h_struct.mean():.4f}")

            encounter_idx = 0
            while encounter_idx < max_encounters:
                print(f"\n--- Encounter {encounter_idx} ---")

                p_end = model.compute_hazard(h_hazard, encounter_idx + 1)

                if torch.rand(1).item() < p_end:
                    print(f"END sampled (p_end={p_end.item():.3f}), stopping generation")
                    break


                if encounter_idx == 0:
                    label_emb = torch.zeros(model.encoder.latent_dim, device=h_struct.device)
                else:
                    prev_edges, prev_node_types = encounter_graphs[-1]
                    prev_label_vector = prev_node_types.float().to(device)
                    label_emb = model.label_embedding(prev_label_vector)

                z_patient = z_pool[graph_counter_id].squeeze()
                x_node = model.decoder_step_token + label_emb + z_patient

                print(f"x_node shape: {x_node.shape}")
                print(f"label_emb norm: {label_emb.norm().item():.4f}")

                h_hazard_new, _ = model.hazard_gru(
                    x_node.unsqueeze(0).unsqueeze(0),
                    h_hazard.unsqueeze(0).unsqueeze(0)
                )
                h_hazard_new = model.hazard_gru_norm(h_hazard_new)
                h_hazard = h_hazard_new.squeeze(0).squeeze(0)

                h_struct_new, _ = model.structure_gru(
                    x_node.unsqueeze(0).unsqueeze(0),
                    h_struct.unsqueeze(0).unsqueeze(0)
                )
                h_struct_new = model.structure_gru_norm(h_struct_new)
                h_struct = h_struct_new.squeeze(0).squeeze(0)

                if hasattr(model, 'skip_connections') and model.skip_connections:
                    if encounter_idx % model.skip_interval == 0 and encounter_idx > 0:
                        h_struct = h_struct + model.skip_weight * z_patient
                        print(f"[SKIP] Encounter {encounter_idx}: z re-injected")

                print(f"h_hazard after GRU: min={h_hazard.min():.4f}, max={h_hazard.max():.4f}")
                print(f"h_struct after GRU: min={h_struct.min():.4f}, max={h_struct.max():.4f}")

                if hasattr(model, 'query_generator'):
                    first_layer = model.query_generator.mlp[0]
                    expected_input_dim = first_layer.in_features
                    h_struct_dim = h_struct.shape[-1]

                    if expected_input_dim == h_struct_dim:
                        query_input = h_struct
                    else:
                        query_input = torch.cat([h_struct, z_patient], dim=-1)

                    query = model.query_generator(query_input)
                    code_embeddings = model.code_memory()
                    similarities = (query @ code_embeddings.t()).squeeze()

                    k = 15
                    topk_scores, topk_indices = similarities.topk(k)

                    probs = torch.zeros_like(similarities)
                    probs[topk_indices] = torch.sigmoid(topk_scores)


                    if encounter_idx == 0 and graph_counter_id == 0:
                        print(f"[RETRIEVAL MODE - Top-K]")
                        print(f"  K={k}")
                        print(f"  Top-5 similarities: {similarities.topk(5)[0].detach().cpu().numpy()}")
                        print(f"  Codes above threshold: {(probs > 0.5).sum().item()}")

                elif hasattr(model, 'moe_predictor'):
                    pred_logits, _ = model.moe_predictor(h_struct, z_pool[graph_counter_id])
                elif hasattr(model, 'z_augmented') and model.z_augmented:
                    combined = torch.cat([h_struct, z_patient], dim=-1)
                    pred_logits = model.label_mlp(combined)
                elif hasattr(model, 'skip_connections'):
                    combined = torch.cat([h_struct, z_patient], dim=-1)
                    pred_logits = model.label_mlp(combined)
                else:
                    pred_logits = model.label_mlp(h_struct)

                if not hasattr(model, 'query_generator'):
                    print(f"pred_logits shape: {pred_logits.shape}")
                    print(
                        f"pred_logits stats: min={pred_logits.min():.4f}, max={pred_logits.max():.4f}, mean={pred_logits.mean():.4f}")


                    probs = torch.sigmoid(pred_logits).squeeze()
                    print(f"probs shape: {probs.shape}")
                    print(f"probs stats: min={probs.min():.4f}, max={probs.max():.4f}, mean={probs.mean():.4f}")
                    print(f"probs > 0.5: {(probs > 0.5).sum().item()} nodes")
                    print(f"probs > 0.3: {(probs > 0.3).sum().item()} nodes")
                    print(f"probs > 0.1: {(probs > 0.1).sum().item()} nodes")

                if encounter_idx < len(label_vectors_per_encounter):
                    encounter_label_vector = list(label_vectors_per_encounter.values())[encounter_idx]
                    num_nodes = len(torch.nonzero(encounter_label_vector))
                    print(f"Using ground truth num_nodes: {num_nodes}")
                else:
                    num_nodes = len(torch.nonzero(probs > 0.5))
                    if num_nodes == 0:
                        num_nodes = min(5, len(probs))
                        print(f"No nodes above threshold, using fallback: {num_nodes}")
                    else:
                        print(f"Using threshold-based num_nodes: {num_nodes}")

                topk_vals, topk_idx = probs.topk(num_nodes)
                print(f"Top-{num_nodes} values: {topk_vals.detach().cpu().numpy()}")
                print(f"Top-{num_nodes} indices: {topk_idx.detach().cpu().numpy()}")

                node_types = torch.zeros_like(probs, dtype=torch.int)
                node_types[topk_idx] = 1
                print(f"Selected {node_types.sum().item()} nodes")

                z_encounter = model.z_mlp(h_struct)

                if hasattr(model, 'successor_type_embedding') and model.successor_type_embedding is not None:
                    type_emb_dim = model.successor_type_embedding.embedding_dim
                else:
                    type_emb_dim = 0

                z_nodes = []
                for node_idx in range(num_nodes):
                    if node_idx == 0:
                        node_base = z_encounter
                        if type_emb_dim > 0:
                            padding = torch.zeros(type_emb_dim, device=node_base.device)
                            node_emb = torch.cat([node_base, padding], dim=-1)
                        else:
                            node_emb = node_base
                        z_nodes.append(node_emb)
                    else:
                        node_base = model.node_embedding_generator(h_struct)

                        predicted_type_idx = topk_idx[node_idx - 1] if node_idx - 1 < len(topk_idx) else topk_idx[0]

                        if type_emb_dim > 0 and predicted_type_idx >= 0 and predicted_type_idx < model.successor_type_embedding.num_embeddings:
                            type_emb = model.successor_type_embedding(predicted_type_idx)
                            node_emb = torch.cat([node_base, type_emb], dim=-1)
                        else:
                            if type_emb_dim > 0:
                                padding = torch.zeros(type_emb_dim, device=node_base.device)
                                node_emb = torch.cat([node_base, padding], dim=-1)
                            else:
                                node_emb = node_base

                        z_nodes.append(node_emb)

                z_nodes = torch.stack(z_nodes)

                edges_list = []

                if num_nodes > 1:
                    star_candidates = torch.stack([
                        torch.zeros(num_nodes - 1, dtype=torch.long, device=device),
                        torch.arange(1, num_nodes, dtype=torch.long, device=device)
                    ])

                    star_scores = model.edge_scorer(z_encounter, z_nodes, star_candidates, sigmoid=True)

                    star_mask = star_scores > 0.5
                    star_edges = star_candidates[:, star_mask]

                    if star_edges.shape[1] > 0:
                        edges_list.append(star_edges)
                        edges_list.append(star_edges.flip(0))

                if num_nodes > 2:
                    num_samples = min(20, (num_nodes - 1) * (num_nodes - 2) // 2)

                    candidates_list = []
                    for _ in range(num_samples):
                        i = torch.randint(1, num_nodes, (1,), device=device).item()
                        j = torch.randint(1, num_nodes, (1,), device=device).item()
                        if i != j:
                            candidates_list.append([min(i, j), max(i, j)])

                    if candidates_list:
                        succ_candidates = torch.tensor(
                            candidates_list,
                            dtype=torch.long,
                            device=device
                        ).t()

                        succ_scores = model.edge_scorer(z_encounter, z_nodes, succ_candidates, sigmoid=True)

                        succ_mask = succ_scores > 0.7
                        succ_edges = succ_candidates[:, succ_mask]

                        if succ_edges.shape[1] > 0:
                            edges_list.append(succ_edges)
                            edges_list.append(succ_edges.flip(0))

                if edges_list:
                    edges = torch.cat(edges_list, dim=1).cpu()
                else:
                    edges = torch.empty((2, 0), dtype=torch.long)

                print(f"Created {edges.shape[1]} edges")

                encounter_graphs.append((edges, node_types.cpu()))

                encounter_idx += 1

            print(f"\n{'=' * 60}")
            print(f"Graph {graph_counter_id} COMPLETE: Generated {len(encounter_graphs)} encounters")
            print(f"{'=' * 60}\n")

            graphs_sequence_batch.append(encounter_graphs)

    return graphs_sequence_batch

def generate_graph_sequence_with_adjacency_wo_trafo(model, data_batch, context, random_sample=False,
                                           dataset=None, max_encounters=50):
    """
    Generate encounter sequences with SPARSE edge scoring (not adjacency matrix)
    CORRECTED VERSION: GRU update happens BEFORE successor/edge predictions
    WITH DEBUG PRINTS for node type prediction
    """
    import torch

    model.eval()
    device = next(model.parameters()).device
    data_batch = data_batch.to(device)

    with torch.no_grad():
        if not random_sample:
            mu_q_pool, logstd_q_pool, _, _ = model.encoder(
                data_batch.x, data_batch.edge_index, data_batch,
                data_batch.batch, context, dataset
            )
            z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)
        else:
            latent_dim = model.encoder.latent_dim
            batch_size = data_batch.num_graphs
            z_pool = torch.randn(batch_size, latent_dim).to(device)

        print(f"z_pool shape: {z_pool.shape}")
        print(f"Batch size: {data_batch.num_graphs}")

        graphs_sequence_batch = []

        for graph_counter_id, graph_id in enumerate(data_batch.meta_id):
            print(f"\n{'=' * 60}")
            print(f"Processing Graph {graph_counter_id} (ID: {graph_id.item()})")
            print(f"{'=' * 60}")

            data_object_single = data_batch[graph_counter_id]
            label_vectors_per_encounter = dataset.meta[graph_id.item()]["y_hat_batch_all_encs"]

            print(f"Ground truth encounters: {len(label_vectors_per_encounter)}")

            encounter_graphs = []
            h_hazard = model.init_hazard_mlp(z_pool[graph_counter_id])
            h_struct = model.init_structure_mlp(z_pool[graph_counter_id])

            print(f"h_hazard shape after init: {h_hazard.shape}")
            print(f"h_struct shape after init: {h_struct.shape}")
            print(f"h_hazard stats: min={h_hazard.min():.4f}, max={h_hazard.max():.4f}, mean={h_hazard.mean():.4f}")
            print(f"h_struct stats: min={h_struct.min():.4f}, max={h_struct.max():.4f}, mean={h_struct.mean():.4f}")

            encounter_idx = 0
            while encounter_idx < max_encounters:
                print(f"\n--- Encounter {encounter_idx} ---")

                p_end = model.compute_hazard(h_hazard, encounter_idx + 1)

                if torch.rand(1).item() < p_end:
                    print(f"END sampled (p_end={p_end.item():.3f}), stopping generation")
                    break


                if encounter_idx == 0:
                    label_emb = torch.zeros(model.encoder.latent_dim, device=h_struct.device)
                else:
                    prev_edges, prev_node_types = encounter_graphs[-1]

                    prev_label_vector = prev_node_types.float().to(device)

                    label_emb = model.label_embedding(prev_label_vector)

                z_patient = z_pool[graph_counter_id].squeeze()
                x_node = model.decoder_step_token + label_emb + z_patient

                print(f"x_node shape: {x_node.shape}")
                print(f"label_emb norm: {label_emb.norm().item():.4f}")

                h_hazard_new, _ = model.hazard_gru(
                    x_node.unsqueeze(0).unsqueeze(0),
                    h_hazard.unsqueeze(0).unsqueeze(0)
                )
                h_hazard_new = model.hazard_gru_norm(h_hazard_new)
                h_hazard = h_hazard_new.squeeze(0).squeeze(0)

                h_struct_new, _ = model.structure_gru(
                    x_node.unsqueeze(0).unsqueeze(0),
                    h_struct.unsqueeze(0).unsqueeze(0)
                )
                h_struct_new = model.structure_gru_norm(h_struct_new)
                h_struct = h_struct_new.squeeze(0).squeeze(0)

                if hasattr(model, 'skip_connections') and model.skip_connections:
                    if encounter_idx % model.skip_interval == 0 and encounter_idx > 0:
                        h_struct = h_struct + model.skip_weight * z_patient
                        print(f"[SKIP] Encounter {encounter_idx}: z re-injected")

                print(f"h_hazard after GRU: min={h_hazard.min():.4f}, max={h_hazard.max():.4f}")
                print(f"h_struct after GRU: min={h_struct.min():.4f}, max={h_struct.max():.4f}")

                if hasattr(model, 'moe_predictor'):
                    pred_logits, _ = model.moe_predictor(h_struct, z_pool[graph_counter_id])
                elif hasattr(model, 'z_augmented'):
                    z_patient = z_pool[graph_counter_id]
                    combined = torch.cat([h_struct, z_patient], dim=-1)
                    pred_logits = model.label_mlp(combined)
                elif hasattr(model, 'skip_connections'):
                    z_patient = z_pool[graph_counter_id]
                    combined = torch.cat([h_struct, z_patient], dim=-1)
                    pred_logits = model.label_mlp(combined)
                else:
                    pred_logits = model.label_mlp(h_struct)

                print(f"pred_logits shape: {pred_logits.shape}")
                print(f"pred_logits stats: min={pred_logits.min():.4f}, max={pred_logits.max():.4f}, mean={pred_logits.mean():.4f}")

                probs = torch.sigmoid(pred_logits).squeeze()
                print(f"probs shape: {probs.shape}")
                print(f"probs stats: min={probs.min():.4f}, max={probs.max():.4f}, mean={probs.mean():.4f}")
                print(f"probs > 0.5: {(probs > 0.5).sum().item()} nodes")
                print(f"probs > 0.3: {(probs > 0.3).sum().item()} nodes")
                print(f"probs > 0.1: {(probs > 0.1).sum().item()} nodes")

                if encounter_idx < len(label_vectors_per_encounter):
                    encounter_label_vector = list(label_vectors_per_encounter.values())[encounter_idx]
                    num_nodes = len(torch.nonzero(encounter_label_vector))
                    print(f"Using ground truth num_nodes: {num_nodes}")
                else:
                    num_nodes = len(torch.nonzero(probs > 0.5))
                    if num_nodes == 0:
                        num_nodes = min(5, len(probs))
                        print(f"No nodes above threshold, using fallback: {num_nodes}")
                    else:
                        print(f"Using threshold-based num_nodes: {num_nodes}")

                topk_vals, topk_idx = probs.topk(num_nodes)
                print(f"Top-{num_nodes} values: {topk_vals.detach().cpu().numpy()}")
                print(f"Top-{num_nodes} indices: {topk_idx.detach().cpu().numpy()}")

                node_types = torch.zeros_like(probs, dtype=torch.int)
                node_types[topk_idx] = 1
                print(f"Selected {node_types.sum().item()} nodes")

                z_encounter = model.z_mlp(h_struct)

                type_emb_dim = model.successor_type_embedding.embedding_dim

                z_nodes = []
                for node_idx in range(num_nodes):
                    if node_idx == 0:
                        node_base = z_encounter
                        padding = torch.zeros(type_emb_dim, device=node_base.device)
                        node_emb = torch.cat([node_base, padding], dim=-1)
                        z_nodes.append(node_emb)
                    else:
                        node_base = model.node_embedding_generator(h_struct)

                        predicted_type_idx = topk_idx[node_idx - 1] if node_idx - 1 < len(topk_idx) else topk_idx[0]

                        if predicted_type_idx >= 0 and predicted_type_idx < model.successor_type_embedding.num_embeddings:
                            type_emb = model.successor_type_embedding(predicted_type_idx)
                            node_emb = torch.cat([node_base, type_emb], dim=-1)
                        else:
                            padding = torch.zeros(type_emb_dim, device=node_base.device)
                            node_emb = torch.cat([node_base, padding], dim=-1)

                        z_nodes.append(node_emb)

                z_nodes = torch.stack(z_nodes)

                edges_list = []

                if num_nodes > 1:
                    star_candidates = torch.stack([
                        torch.zeros(num_nodes - 1, dtype=torch.long, device=device),
                        torch.arange(1, num_nodes, dtype=torch.long, device=device)
                    ])

                    star_scores = model.edge_scorer(z_encounter, z_nodes, star_candidates, sigmoid=True)

                    star_mask = star_scores > 0.5
                    star_edges = star_candidates[:, star_mask]

                    if star_edges.shape[1] > 0:
                        edges_list.append(star_edges)
                        edges_list.append(star_edges.flip(0))

                    if num_nodes > 2:
                        num_samples = min(20, (num_nodes - 1) * (num_nodes - 2) // 2)

                        candidates_list = []
                        for _ in range(num_samples):
                            i = torch.randint(1, num_nodes, (1,), device=device).item()
                            j = torch.randint(1, num_nodes, (1,), device=device).item()
                            if i != j:
                                candidates_list.append([min(i, j), max(i, j)])

                        if candidates_list:
                            succ_candidates = torch.tensor(
                                candidates_list,
                                dtype=torch.long,
                                device=device
                            ).t()

                            succ_scores = model.edge_scorer(z_encounter, z_nodes, succ_candidates, sigmoid=True)

                            succ_mask = succ_scores > 0.7
                            succ_edges = succ_candidates[:, succ_mask]

                            if succ_edges.shape[1] > 0:
                                edges_list.append(succ_edges)
                                edges_list.append(succ_edges.flip(0))

                if edges_list:
                    edges = torch.cat(edges_list, dim=1).cpu()
                else:
                    edges = torch.empty((2, 0), dtype=torch.long)

                print(f"Created {edges.shape[1]} edges")

                encounter_graphs.append((edges, node_types.cpu()))

                encounter_idx += 1

            print(f"\n{'=' * 60}")
            print(f"Graph {graph_counter_id} COMPLETE: Generated {len(encounter_graphs)} encounters")
            print(f"{'=' * 60}\n")

            graphs_sequence_batch.append(encounter_graphs)

    return graphs_sequence_batch

def analyze_hazard_weights(model):
    """Extract and interpret hazard head weights"""
    import numpy as np

    W1 = model.hazard_head[0].weight.detach().cpu().numpy()
    b1 = model.hazard_head[0].bias.detach().cpu().numpy()

    time_weights = W1[:, -1]
    history_weights = W1[:, :-1]

    print("\n" + "=" * 60)
    print("HAZARD HEAD WEIGHT ANALYSIS")
    print("=" * 60)

    print(f"\nTime weights (t_norm coefficient):")
    print(f"  Mean:   {time_weights.mean():.4f}")
    print(f"  Std:    {time_weights.std():.4f}")
    print(f"  Min:    {time_weights.min():.4f}")
    print(f"  Max:    {time_weights.max():.4f}")
    print(f"  L2 norm: {np.linalg.norm(time_weights):.4f}")

    print(f"\nHistory weights (h_hazard coefficients):")
    print(f"  Mean:   {history_weights.mean():.4f}")
    print(f"  Std:    {history_weights.std():.4f}")
    print(f"  L2 norm: {np.linalg.norm(history_weights):.4f}")

    time_importance = np.linalg.norm(time_weights)
    history_importance = np.linalg.norm(history_weights)
    total = time_importance + history_importance

    print(f"\nRelative importance:")
    print(f"  Time:    {100 * time_importance / total:.1f}%")
    print(f"  History: {100 * history_importance / total:.1f}%")

    return time_weights, history_weights


def collect_model_hazard_predictions(model, data_list, dataset, context, device='cpu'):
    """
    Collect predicted P(END|t) for each patient at each encounter.
    Returns dict: {t: [list of p_end predictions at time t]}
    """
    import torch
    from collections import defaultdict

    model.eval()

    hazard_by_time = defaultdict(list)
    trajectory_lengths = []

    with torch.no_grad():
        for data in data_list:
            data = data.to(device)
            batch_tensor = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

            mu_q_pool, logstd_q_pool, _, _ = model.encoder(
                data.x, data.edge_index, data, batch_tensor, context, dataset
            )
            z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)

            h_hazard = model.init_hazard_mlp(z_pool[0])

            meta = dataset.meta[data.meta_id.item()]
            num_encounters = len(meta["encounter_time_dict"])
            trajectory_lengths.append(num_encounters)

            for t in range(1, num_encounters + 2):
                p_end = model.compute_hazard(h_hazard, t)
                hazard_by_time[t].append(p_end.item())

                if t <= num_encounters:
                    x_node = model.decoder_step_token.unsqueeze(0)
                    h_hazard_new, _ = model.hazard_gru(
                        x_node.unsqueeze(0),
                        h_hazard.unsqueeze(0).unsqueeze(0)
                    )
                    h_hazard_new = model.hazard_gru_norm(h_hazard_new)
                    h_hazard = h_hazard_new.squeeze(0).squeeze(0)

    return hazard_by_time, trajectory_lengths


def plot_model_vs_empirical_hazard(hazard_by_time, trajectory_lengths, max_t=30, save_dir="plots"):
    """
    Compare model's predicted hazard with empirical hazard from data.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import os

    trajectory_lengths = np.array(trajectory_lengths)

    empirical_hazard = []
    model_hazard_mean = []
    model_hazard_std = []
    n_alive_list = []

    for t in range(1, max_t + 1):
        ended_at_t = np.sum(trajectory_lengths == t)
        alive_at_t = np.sum(trajectory_lengths >= t)

        if alive_at_t == 0:
            break

        h_emp = ended_at_t / alive_at_t
        empirical_hazard.append(h_emp)
        n_alive_list.append(alive_at_t)

        if t in hazard_by_time and len(hazard_by_time[t]) > 0:
            preds = np.array(hazard_by_time[t])
            model_hazard_mean.append(preds.mean())
            model_hazard_std.append(preds.std())
        else:
            model_hazard_mean.append(np.nan)
            model_hazard_std.append(np.nan)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    t_range = range(1, len(empirical_hazard) + 1)

    ax1 = axes[0]
    ax1.plot(t_range, empirical_hazard, 'o-', label='Empirical', color='blue', linewidth=2)
    ax1.errorbar(t_range, model_hazard_mean[:len(t_range)],
                 yerr=model_hazard_std[:len(t_range)],
                 fmt='s-', label='Model (mean±std)', color='red', linewidth=2, alpha=0.7)
    ax1.set_xlabel('Encounter t')
    ax1.set_ylabel('Hazard P(END|t)')
    ax1.set_title('Hazard: Model vs Empirical')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    surv_empirical = np.cumprod(1 - np.array(empirical_hazard))
    surv_model = np.cumprod(1 - np.array(model_hazard_mean[:len(t_range)]))

    ax2.plot(t_range, surv_empirical, 'o-', label='Empirical', color='blue', linewidth=2)
    ax2.plot(t_range, surv_model, 's-', label='Model', color='red', linewidth=2)
    ax2.set_xlabel('Encounter t')
    ax2.set_ylabel('Survival P(T > t)')
    ax2.set_title('Survival Curves')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    ax3 = axes[2]
    residuals = np.array(model_hazard_mean[:len(t_range)]) - np.array(empirical_hazard)
    ax3.bar(t_range, residuals, color=['green' if r < 0 else 'red' for r in residuals], alpha=0.7)
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax3.set_xlabel('Encounter t')
    ax3.set_ylabel('Model - Empirical')
    ax3.set_title('Hazard Residuals')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "hazard_analysis.png")
    plt.savefig(save_path, dpi=300)
    print(f"\nSaved hazard analysis to: {save_path}")

    plt.show(block=True)

    print("\n" + "=" * 60)
    print("HAZARD ANALYSIS SUMMARY")
    print("=" * 60)
    print(f"{'t':>3} {'Empirical':>10} {'Model':>10} {'Diff':>10} {'N_alive':>10}")
    print("-" * 60)
    for t in range(1, min(20, len(empirical_hazard) + 1)):
        diff = model_hazard_mean[t - 1] - empirical_hazard[t - 1]
        print(
            f"{t:>3} {empirical_hazard[t - 1]:>10.4f} {model_hazard_mean[t - 1]:>10.4f} {diff:>+10.4f} {n_alive_list[t - 1]:>10}")

    return empirical_hazard, model_hazard_mean, model_hazard_std


def analyze_time_effect(model, data_list, dataset, context, device='cpu', save_dir="plots"):
    """
    Analyze how the effect of history on hazard changes over time.
    Similar to testing proportional hazards assumption.
    """
    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    import os

    model.eval()

    records = []

    with torch.no_grad():
        for data in data_list:
            data = data.to(device)
            batch_tensor = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

            mu_q_pool, logstd_q_pool, _, _ = model.encoder(
                data.x, data.edge_index, data, batch_tensor, context, dataset
            )
            z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)
            h_hazard = model.init_hazard_mlp(z_pool[0])

            meta = dataset.meta[data.meta_id.item()]
            num_encounters = len(meta["encounter_time_dict"])

            for t in range(1, num_encounters + 1):
                p_end = model.compute_hazard(h_hazard, t)

                records.append({
                    't': t,
                    'h_hazard_norm': h_hazard.norm().item(),
                    'h_hazard_mean': h_hazard.mean().item(),
                    'p_end': p_end.item(),
                    'patient_id': data.meta_id.item()
                })

                x_node = model.decoder_step_token.unsqueeze(0)
                h_hazard_new, _ = model.hazard_gru(
                    x_node.unsqueeze(0),
                    h_hazard.unsqueeze(0).unsqueeze(0)
                )
                h_hazard_new = model.hazard_gru_norm(h_hazard_new)
                h_hazard = h_hazard_new.squeeze(0).squeeze(0)

    t_values = np.array([r['t'] for r in records])
    h_norm_values = np.array([r['h_hazard_norm'] for r in records])
    h_mean_values = np.array([r['h_hazard_mean'] for r in records])
    p_end_values = np.array([r['p_end'] for r in records])

    print("\n" + "=" * 60)
    print("TIME-VARYING EFFECT ANALYSIS")
    print("=" * 60)

    print(f"\n{'t':>3} {'p_end_mean':>10} {'p_end_std':>10} {'h_norm_mean':>12} {'count':>8}")
    print("-" * 60)

    correlations = []
    for t in range(1, min(21, t_values.max() + 1)):
        mask = t_values == t
        if mask.sum() > 10:
            p_mean = p_end_values[mask].mean()
            p_std = p_end_values[mask].std()
            h_mean = h_norm_values[mask].mean()
            count = mask.sum()

            corr = np.corrcoef(h_norm_values[mask], p_end_values[mask])[0, 1]
            correlations.append((t, corr, count))

            print(f"{t:>3} {p_mean:>10.4f} {p_std:>10.4f} {h_mean:>12.4f} {count:>8}")

    print("\n" + "-" * 60)
    print("Correlation(h_hazard_norm, p_end) by time:")
    print("-" * 60)
    for t, corr, count in correlations:
        print(f"  t={t:2d}: r={corr:+.4f} (n={count})")

    if correlations:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        t_corr = [c[0] for c in correlations]
        r_corr = [c[1] for c in correlations]

        ax1 = axes[0]
        ax1.plot(t_corr, r_corr, 'o-', color='purple', linewidth=2, markersize=8)
        ax1.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax1.set_xlabel('Encounter t')
        ax1.set_ylabel('Correlation(h_hazard, p_end)')
        ax1.set_title('Time-Varying Effect of History on Hazard')
        ax1.grid(True, alpha=0.3)

        ax2 = axes[1]
        boxplot_data = []
        boxplot_labels = []
        for t in range(1, min(16, t_values.max() + 1)):
            mask = t_values == t
            if mask.sum() > 5:
                boxplot_data.append(p_end_values[mask])
                boxplot_labels.append(str(t))

        ax2.boxplot(boxplot_data, labels=boxplot_labels)
        ax2.set_xlabel('Encounter t')
        ax2.set_ylabel('P(END|t)')
        ax2.set_title('Distribution of Hazard Predictions by Time')
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "time_varying_effect.png")
        plt.savefig(save_path, dpi=300)
        print(f"\nSaved time-varying effect analysis to: {save_path}")

        plt.show(block=True)

    return records, correlations

def identify_critical_juncture(correlations):
    """Find where correlation flips sign"""
    critical_points = []
    for i in range(1, len(correlations)):
        t_prev, r_prev, _ = correlations[i-1]
        t_curr, r_curr, _ = correlations[i]
        if r_prev * r_curr < 0:
            critical_points.append((t_prev, t_curr))
    return critical_points


def analyze_critical_juncture(data_list, dataset, critical_t=[3, 4, 5]):
    """
    Analyze what types of nodes/codes appear at the critical juncture
    vs. other time points.
    """
    from collections import Counter

    codes_at_critical = Counter()
    codes_at_other = Counter()

    for data in data_list:
        meta = dataset.meta[data.meta_id.item()]
        encounter_time_dict = meta["encounter_time_dict"]
        encounter_order = [k for k, v in sorted(encounter_time_dict.items(), key=lambda x: x[1])]

        y_hat_all_encs = meta["y_hat_batch_all_encs"]

        for enc_idx, enc_name in enumerate(encounter_order):
            t = enc_idx + 1

            if enc_name in y_hat_all_encs:
                label_vector = y_hat_all_encs[enc_name]
                active_indices = torch.nonzero(label_vector).squeeze(-1)

                for idx in active_indices:
                    label = dataset.id_to_labels_map.get(idx.item(), "Unknown")

                    if t in critical_t:
                        codes_at_critical[label] += 1
                    else:
                        codes_at_other[label] += 1

    print("\n" + "=" * 60)
    print("CRITICAL JUNCTURE ANALYSIS (t=3,4,5)")
    print("=" * 60)

    print("\nTop 20 codes at CRITICAL juncture (t=3-5):")
    for code, count in codes_at_critical.most_common(20):
        other_count = codes_at_other.get(code, 0)
        ratio = count / (other_count + 1)
        print(f"  {code:<20} {count:>5}  (ratio vs other: {ratio:.2f})")

    print("\nTop 20 codes at OTHER time points:")
    for code, count in codes_at_other.most_common(20):
        critical_count = codes_at_critical.get(code, 0)
        ratio = critical_count / (count + 1)
        print(f"  {code:<20} {count:>5}  (ratio at critical: {ratio:.2f})")

    return codes_at_critical, codes_at_other


def analyze_trajectory_divergence(data_list, dataset, split_t=5):
    """
    Compare patients who end before/at split_t vs. those who continue.
    """
    early_enders = []
    long_survivors = []

    for data in data_list:
        meta = dataset.meta[data.meta_id.item()]
        num_encounters = len(meta["encounter_time_dict"])

        if num_encounters <= split_t:
            early_enders.append(data.meta_id.item())
        else:
            long_survivors.append(data.meta_id.item())

    print("\n" + "=" * 60)
    print(f"TRAJECTORY DIVERGENCE ANALYSIS (split at t={split_t})")
    print("=" * 60)
    print(
        f"Early enders (t≤{split_t}):  {len(early_enders)} patients ({100 * len(early_enders) / len(data_list):.1f}%)")
    print(
        f"Long survivors (t>{split_t}): {len(long_survivors)} patients ({100 * len(long_survivors) / len(data_list):.1f}%)")

    def get_first_encounter_codes(patient_ids):
        codes = Counter()
        for pid in patient_ids:
            meta = dataset.meta[pid]
            y_hat_all_encs = meta["y_hat_batch_all_encs"]
            first_enc = list(y_hat_all_encs.keys())[0]
            label_vector = y_hat_all_encs[first_enc]
            active_indices = torch.nonzero(label_vector).squeeze(-1)
            for idx in active_indices:
                label = dataset.id_to_labels_map.get(idx.item(), "Unknown")
                codes[label] += 1
        return codes

    early_codes = get_first_encounter_codes(early_enders)
    long_codes = get_first_encounter_codes(long_survivors)

    print(f"\nTop 10 codes in FIRST encounter for EARLY enders:")
    for code, count in early_codes.most_common(10):
        pct = 100 * count / len(early_enders)
        print(f"  {code:<20} {count:>4} ({pct:.1f}%)")

    print(f"\nTop 10 codes in FIRST encounter for LONG survivors:")
    for code, count in long_codes.most_common(10):
        pct = 100 * count / len(long_survivors)
        print(f"  {code:<20} {count:>4} ({pct:.1f}%)")

    return early_enders, long_survivors


def analyze_complexity_hazard_correlation(all_records):
    import numpy as np
    from scipy.stats import spearmanr

    complexities = []
    hazards = []

    for patient in all_records:
        for r in patient:
            complexities.append(r["num_edges"])
            hazards.append(r["hazard"])

    rho, p = spearmanr(complexities, hazards)

    return {
        "spearman_rho": rho,
        "p_value": p,
        "n": len(hazards)
    }


def analyze_hazard_jumps(all_records):
    jumps = []

    for patient in all_records:
        for i in range(1, len(patient)):
            jumps.append({
                "t": patient[i]["t"],
                "delta_hazard": patient[i]["hazard"] - patient[i-1]["hazard"],
                "num_nodes": patient[i]["num_nodes"],
                "num_edges": patient[i]["num_edges"]
            })

    return jumps

def analyze_hazard_slopes(all_records):
    import numpy as np
    from scipy.special import logit

    slopes = []

    for patient in all_records:
        if len(patient) < 3:
            continue

        t = np.array([r["t"] for r in patient])
        h = np.clip([r["hazard"] for r in patient], 1e-4, 1-1e-4)

        coef = np.polyfit(t, logit(h), deg=1)[0]
        slopes.append(coef)

    return np.array(slopes)


def analyze_mean_hazard(all_records):
    """
    all_records: list of per-patient record lists
    """

    from collections import defaultdict
    import numpy as np

    by_t = defaultdict(list)

    for patient in all_records:
        for r in patient:
            by_t[r["t"]].append(r["hazard"])

    mean_hazard = {
        t: (np.mean(v), np.std(v))
        for t, v in sorted(by_t.items())
    }

    return mean_hazard


@torch.no_grad()
def extract_temporal_dynamics(
    model,
    data,
    dataset,
    device="cpu"
):
    """
    Extracts per-step hazard, hidden states, and encounter complexity
    for a single patient graph.
    """

    model.eval()
    data = data.to(device)

    mu_q_pool, logstd_q_pool, _, _ = model.encoder(
        data.x,
        data.edge_index,
        data,
        data.batch,
        context=None,
        dataset=dataset
    )

    z_pool = mu_q_pool[0]
    h_hazard = model.init_hazard_mlp(z_pool)
    h_struct = model.init_structure_mlp(z_pool)

    meta = dataset.meta[data.meta_id.item()]
    encounter_items = list(meta["y_hat_batch_all_encs"].items())

    records = []

    for step_idx, (enc_name, _) in enumerate(encounter_items, start=1):

        p_end = model.compute_hazard(h_hazard, step_idx).item()

        pos_edges, _, num_nodes = model.get_true_adjacency_for_encounter(
            data, enc_name, dataset
        )
        num_edges = pos_edges.shape[1] if pos_edges is not None else 0

        complexity = {
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "density": num_edges / max(num_nodes * (num_nodes - 1), 1)
        }

        records.append({
            "t": step_idx,
            "hazard": p_end,
            "h_hazard_norm": h_hazard.norm().item(),
            "h_struct_norm": h_struct.norm().item(),
            **complexity
        })

        x_node = model.decoder_step_token.unsqueeze(0)

        h_hazard, _ = model.hazard_gru(
            x_node.unsqueeze(0),
            h_hazard.unsqueeze(0).unsqueeze(0)
        )
        h_hazard = model.hazard_gru_norm(h_hazard).squeeze()

        h_struct, _ = model.structure_gru(
            x_node.unsqueeze(0),
            h_struct.unsqueeze(0).unsqueeze(0)
        )
        h_struct = model.structure_gru_norm(h_struct).squeeze()

    return records


def plot_mean_hazard(mean_hazard):
    import numpy as np
    import matplotlib.pyplot as plt

    t = np.array(list(mean_hazard.keys()))
    mean = np.array([mean_hazard[k][0] for k in t])
    std = np.array([mean_hazard[k][1] for k in t])

    plt.figure(figsize=(7,4))
    plt.plot(t, mean, marker="o", label="Mean hazard")
    plt.fill_between(t, mean - std, mean + std, alpha=0.25, label="±1 SD")

    plt.xlabel("Encounter index t")
    plt.ylabel("P(END | alive at t)")
    plt.title("Learned Discrete-Time Hazard Function")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_hazard_slope_distribution(slopes):
    import matplotlib.pyplot as plt
    import numpy as np

    plt.figure(figsize=(6,4))
    plt.hist(slopes, bins=30, density=True, alpha=0.7)
    plt.axvline(0, color="red", linestyle="--", label="No time effect")

    plt.xlabel("Per-patient log-hazard slope")
    plt.ylabel("Density")
    plt.title("Heterogeneity of Time Effects")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_complexity_vs_hazard(all_records, bins=10):
    import numpy as np
    import matplotlib.pyplot as plt

    edges = []
    hazards = []

    for patient in all_records:
        for r in patient:
            edges.append(r["num_edges"])
            hazards.append(r["hazard"])

    edges = np.array(edges)
    hazards = np.array(hazards)

    quantiles = np.quantile(edges, np.linspace(0, 1, bins+1))

    bin_centers = []
    bin_hazard = []

    for i in range(bins):
        mask = (edges >= quantiles[i]) & (edges < quantiles[i+1])
        if mask.sum() > 0:
            bin_centers.append(edges[mask].mean())
            bin_hazard.append(hazards[mask].mean())

    plt.figure(figsize=(6,4))
    plt.plot(bin_centers, bin_hazard, marker="o")

    plt.xlabel("Encounter complexity (edges)")
    plt.ylabel("Mean hazard")
    plt.title("Structural Complexity vs Termination Risk")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_hazard_jumps(jumps, top_k=50):
    import numpy as np
    import matplotlib.pyplot as plt

    jumps_sorted = sorted(jumps, key=lambda x: abs(x["delta_hazard"]), reverse=True)[:top_k]

    delta = [j["delta_hazard"] for j in jumps_sorted]
    nodes = [j["num_nodes"] for j in jumps_sorted]

    plt.figure(figsize=(6,4))
    plt.scatter(nodes, delta, alpha=0.7)
    plt.axhline(0, color="black", linestyle="--")

    plt.xlabel("Encounter size (#nodes)")
    plt.ylabel("Δ Hazard")
    plt.title("Critical Encounters (Largest Hazard Shifts)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_procedure_comparison(real_data_list, generated_graphs_seq, dataset,
                              save_dir="plots", top_n=10):
    """
    Compare frequency of top-N procedures (Procedure codes) between real and generated data.

    Args:
        real_data_list: List of real patient graphs
        generated_graphs_seq: List of generated graph sequences
        dataset: Dataset object with label mappings
        save_dir: Directory to save plot
        top_n: Number of top procedures to plot
    """
    from collections import Counter
    import matplotlib.pyplot as plt
    import os
    import torch

    id_to_labels_map = dataset.id_to_labels_map
    id_to_labels_map_with_types = dataset.id_to_labels_map_with_types

    real_procedure_counts = Counter()

    for data in real_data_list:
        meta_id = data.meta_id.item()
        encounters = dataset.meta[meta_id]["y_hat_batch_all_encs"]

        for enc_name, label_vector in encounters.items():
            code_indices = torch.nonzero(label_vector).squeeze(-1).tolist()
            if isinstance(code_indices, int):
                code_indices = [code_indices]

            for code_idx in code_indices:
                if code_idx in dataset.id_to_labels_map:
                    label = dataset.id_to_labels_map[code_idx]
                    if label in dataset.id_to_labels_map_with_types:
                        if dataset.id_to_labels_map_with_types[label] == "Procedure":
                            real_procedure_counts[label] += 1

    gen_procedure_counts = Counter()

    for i, generated_seq in enumerate(generated_graphs_seq):
        encounter_graphs = generated_seq[0]
        data = real_data_list[i]

        for edges, node_types in encounter_graphs:
            active_indices = torch.nonzero(node_types).squeeze()
            if active_indices.numel() == 0:
                continue

            if active_indices.dim() == 0:
                active_indices = active_indices.unsqueeze(0)

            for idx in active_indices:
                label_idx = idx.item()
                if label_idx in id_to_labels_map:
                    label = id_to_labels_map[label_idx]
                    if label in id_to_labels_map_with_types:
                        node_type = id_to_labels_map_with_types[label]
                        if node_type == "Procedure":
                            gen_procedure_counts[label] += 1

    top_real_procedures = real_procedure_counts.most_common(top_n)
    top_labels = [label for label, count in top_real_procedures]

    print("\n" + "=" * 70)
    print("DEBUG PROCEDURE - TOP 10:")
    print("=" * 70)
    print("\nREAL DATA:")
    for i, (label, count) in enumerate(real_procedure_counts.most_common(10)):
        print(f"  {i + 1:2d}. {label:20s} → {count:6d}")

    print("\nGENERATED DATA:")
    for i, (label, count) in enumerate(gen_procedure_counts.most_common(10)):
        print(f"  {i + 1:2d}. {label:20s} → {count:6d}")
    print("=" * 70 + "\n")

    real_counts = [real_procedure_counts[label] for label in top_labels]
    gen_counts = [gen_procedure_counts[label] for label in top_labels]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = range(len(top_labels))
    width = 0.35

    ax.bar([i - width / 2 for i in x], real_counts, width, label='Real Data',
           color='#48bb78', alpha=0.8, edgecolor='black')
    ax.bar([i + width / 2 for i in x], gen_counts, width, label='Synthetic Data',
           color='#ed8936', alpha=0.8, edgecolor='black')

    ax.set_xlabel('Procedure Code', fontsize=12, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} Procedures: Real vs. Synthetic Data',
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(top_labels, rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    total_real = sum(real_counts)
    total_gen = sum(gen_counts)
    stats_text = (
        f'Real Data:\n'
        f'  Total occurrences: {total_real}\n'
        f'  Unique procedures: {len(real_procedure_counts)}\n\n'
        f'Synthetic Data:\n'
        f'  Total occurrences: {total_gen}\n'
        f'  Unique procedures: {len(gen_procedure_counts)}'
    )

    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "procedure_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved procedure comparison to: {save_path}")

    print(f"\n{'=' * 60}")
    print(f"TOP {top_n} PROCEDURES COMPARISON")
    print(f"{'=' * 60}")
    print(f"{'Procedure':<15} {'Real':>10} {'Synthetic':>10} {'Difference':>12}")
    print(f"{'-' * 60}")
    for label, real_count, gen_count in zip(top_labels, real_counts, gen_counts):
        diff = gen_count - real_count
        diff_str = f"{diff:+d}" if diff != 0 else "0"
        print(f"{label:<15} {real_count:>10} {gen_count:>10} {diff_str:>12}")
    print(f"{'=' * 60}")
    print(f"{'TOTAL':<15} {total_real:>10} {total_gen:>10}")
    print(f"{'=' * 60}\n")

    plt.show(block=True)

    return top_labels, real_counts, gen_counts

def plot_procedure_comparison_d(real_data_list, generated_graphs_seq, dataset,
                              save_dir="plots", top_n=10):
    """
    Compare frequency of top-N procedures (Procedure codes) between real and generated data.

    Args:
        real_data_list: List of real patient graphs
        generated_graphs_seq: List of generated graph sequences
        dataset: Dataset object with label mappings
        save_dir: Directory to save plot
        top_n: Number of top procedures to plot
    """
    from collections import Counter
    import matplotlib.pyplot as plt
    import os
    import torch

    id_to_labels_map = dataset.id_to_labels_map
    id_to_labels_map_with_types = dataset.id_to_labels_map_with_types

    real_procedure_counts = Counter()

    for data in real_data_list:
        meta_id = data.meta_id.item()
        node_content_list = dataset.meta[meta_id]["node_content_list"]

        for label in node_content_list:
            if label in id_to_labels_map_with_types:
                node_type = id_to_labels_map_with_types[label]
                if node_type == "Procedure":
                    real_procedure_counts[label] += 1

    gen_procedure_counts = Counter()

    for i, generated_seq in enumerate(generated_graphs_seq):
        encounter_graphs = generated_seq[0]
        data = real_data_list[i]

        for edges, node_types in encounter_graphs:
            active_indices = torch.nonzero(node_types).squeeze()
            if active_indices.numel() == 0:
                continue

            if active_indices.dim() == 0:
                active_indices = active_indices.unsqueeze(0)

            for idx in active_indices:
                label_idx = idx.item()
                if label_idx in id_to_labels_map:
                    label = id_to_labels_map[label_idx]
                    if label in id_to_labels_map_with_types:
                        node_type = id_to_labels_map_with_types[label]
                        if node_type == "Procedure":
                            gen_procedure_counts[label] += 1

    top_real_procedures = real_procedure_counts.most_common(top_n)
    top_labels = [label for label, count in top_real_procedures]

    print("\n" + "=" * 70)
    print("DEBUG PROCEDURE - TOP 10:")
    print("=" * 70)
    print("\nREAL DATA:")
    for i, (label, count) in enumerate(real_procedure_counts.most_common(10)):
        print(f"  {i + 1:2d}. {label:20s} → {count:6d}")

    print("\nGENERATED DATA:")
    for i, (label, count) in enumerate(gen_procedure_counts.most_common(10)):
        print(f"  {i + 1:2d}. {label:20s} → {count:6d}")
    print("=" * 70 + "\n")

    real_counts = [real_procedure_counts[label] for label in top_labels]
    gen_counts = [gen_procedure_counts[label] for label in top_labels]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = range(len(top_labels))
    width = 0.35

    ax.bar([i - width / 2 for i in x], real_counts, width, label='Real Data',
           color='#48bb78', alpha=0.8, edgecolor='black')
    ax.bar([i + width / 2 for i in x], gen_counts, width, label='Synthetic Data',
           color='#ed8936', alpha=0.8, edgecolor='black')

    ax.set_xlabel('Procedure Code', fontsize=12, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} Procedures: Real vs. Synthetic Data',
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(top_labels, rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    total_real = sum(real_counts)
    total_gen = sum(gen_counts)
    stats_text = (
        f'Real Data:\n'
        f'  Total occurrences: {total_real}\n'
        f'  Unique procedures: {len(real_procedure_counts)}\n\n'
        f'Synthetic Data:\n'
        f'  Total occurrences: {total_gen}\n'
        f'  Unique procedures: {len(gen_procedure_counts)}'
    )

    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "procedure_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved procedure comparison to: {save_path}")

    print(f"\n{'=' * 60}")
    print(f"TOP {top_n} PROCEDURES COMPARISON")
    print(f"{'=' * 60}")
    print(f"{'Procedure':<15} {'Real':>10} {'Synthetic':>10} {'Difference':>12}")
    print(f"{'-' * 60}")
    for label, real_count, gen_count in zip(top_labels, real_counts, gen_counts):
        diff = gen_count - real_count
        diff_str = f"{diff:+d}" if diff != 0 else "0"
        print(f"{label:<15} {real_count:>10} {gen_count:>10} {diff_str:>12}")
    print(f"{'=' * 60}")
    print(f"{'TOTAL':<15} {total_real:>10} {total_gen:>10}")
    print(f"{'=' * 60}\n")

    plt.show(block=True)

    return top_labels, real_counts, gen_counts