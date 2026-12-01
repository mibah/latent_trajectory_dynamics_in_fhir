import os
import json
import torch
from torch_geometric.data import InMemoryDataset, Data
import pandas as pd
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
import torch.serialization
from src.utils.data_loader import data_loader
import random
from tqdm import tqdm
import torch.nn as nn

class HeteroJSONDataset(InMemoryDataset):
    def __init__(self, root: str, label_codes: list,
                 transform=None, pre_transform=None, pre_filter=None,
                 context_drop=None, super_node=False, embedding_type="xavier", encounter_dicts=None, use_svd_embeddings: bool = False, init_feature_dim = 50,
                 embedding_mode: str = None,
                 gnn_embedding_path: str = None,
                 fixed_vocab_path: str = None,
                 save_vocab_path: str = None,
                 ):
        self.fixed_vocab_path = fixed_vocab_path
        self.save_vocab_path = save_vocab_path
        self.label_codes = label_codes
        self.context_drop = context_drop
        self.super_node = super_node
        self.embedding_type = embedding_type
        self.node_type_mapping = {
            "Encounter": 0,
            "End": 1,
        }
        self.node_type_counter = 2
        self.graph_to_patient = {}
        self.all_labels_per_type = {}
        self.total_labels = 0
        self.id_to_labels_map = None
        self.id_to_labels_map_with_types = None
        self.meta = {}
        self.patient_encounter_dict = encounter_dicts
        self.use_svd_embeddings = use_svd_embeddings
        self.init_feature_dim = init_feature_dim

        if embedding_mode is not None:
            self.embedding_mode = embedding_mode
        elif use_svd_embeddings:
            self.embedding_mode = "svd"
        else:
            self.embedding_mode = "type"

        self.use_svd_embeddings = (self.embedding_mode == "svd")

        self._svd_embedding = None
        self._svd_code_to_idx = {}
        self._code_embedding = None
        self._code_to_idx = {}

        raw_dir = os.path.join(root, "raw")

        if self.embedding_mode == "svd":
            from src.utils.svd_code_embeddings import build_svd_code_embeddings
            self._svd_embedding, self._svd_code_to_idx = build_svd_code_embeddings(
                raw_dir=raw_dir,
                num_features=init_feature_dim,
                use_svd=True,
            )
            print(f"[SVD] Embedding geladen: {self._svd_embedding.weight.shape}")

        elif self.embedding_mode == "gnn":
            if gnn_embedding_path is None:
                project_root = os.path.join(os.path.dirname(__file__), "..", "..")
                gnn_embedding_path = os.path.normpath(
                    os.path.join(project_root, "embeddings", "code_embeddings_gnn.pt")
                )
            state = torch.load(gnn_embedding_path, weights_only=True)
            self._code_embedding = nn.Embedding.from_pretrained(
                state["weight"], freeze=True
            )
            self._code_to_idx = state["code_to_idx"]
            print(f"[GNN] Embedding geladen: {self._code_embedding.weight.shape}")

        else:
            print(f"[Embedding] Modus 'type': Verwende Typ-Embeddings")

        super().__init__(root, transform, pre_transform, pre_filter)

        with torch.serialization.safe_globals([DataEdgeAttr, DataTensorAttr]):
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

        meta_path = os.path.join(self.processed_dir, "meta.pt")
        if os.path.exists(meta_path):
            self.my_meta = torch.load(meta_path)


    @property
    def raw_file_names(self):
        return sorted([f for f in os.listdir(self.raw_dir) if f.endswith('.json')])

    @property
    def processed_file_names(self):
        return ['data.pt']

    def download(self):
        pass

    def pad_context_features(self, d, dim=-1):
        if d.context_features is None:
            d.context_features = torch.zeros((1, 1, dim), dtype=torch.float)
        elif d.context_features.size(2) < dim:
            pad_size = dim - d.context_features.size(2)
            padding = torch.zeros((d.context_features.size(0), d.context_features.size(1), pad_size),
                                  dtype=torch.float)
            d.context_features = torch.cat([d.context_features, padding], dim=2)
        return d

    def get_graph_labels(self, data, graph_label_key, label_mapping, graph_labels):

        if graph_label_key in data["attributes"]:
            graph_label = data["attributes"][graph_label_key]

            if graph_label_key == "prufgrund":
                graph_label = "Yes"

            graph_label_encoded = label_mapping[graph_label]
        else:
            graph_label = "No"
            graph_label_encoded = label_mapping[graph_label]

        graph_labels = torch.cat((graph_labels, torch.tensor([graph_label_encoded])))
        return graph_labels, graph_label_encoded

    def process_encounter_membership(self, patient_id, node_ids_per_node):
        if self.patient_encounter_dict != None:
            graph_encounter_dict = self.patient_encounter_dict.get(patient_id, {})
            encounter_key_to_idx = {k: i for i, k in enumerate(graph_encounter_dict.keys())}
            encounter_id_tensor = torch.zeros(len(node_ids_per_node), dtype=torch.long)
            encounter_to_nodes_idx = {enc_key: [] for enc_key in graph_encounter_dict.keys()}

            db_id_to_adj_idx = {n_id: adj_idx for adj_idx, n_id in node_ids_per_node.items()}

            for enc_key, node_list in graph_encounter_dict.items():
                enc_idx = encounter_key_to_idx[enc_key]
                for node_id in node_list:
                    node_type, node_db_id = node_id.split(":")
                    node_adj_idx = db_id_to_adj_idx.get(node_db_id)
                    if node_adj_idx is not None:
                        encounter_id_tensor[node_adj_idx] = enc_idx
                        encounter_to_nodes_idx[enc_key].append(
                            (node_adj_idx, enc_idx))

            return encounter_id_tensor, encounter_to_nodes_idx

    def process_edges(self, data, node_global_mapping, src_indices, dst_indices, edge_type_mapping, edge_type_counter,
                      edge_types, neg_edge_label_index):
        for edge in data.get('edges', []):
            source_type, source_id = edge['source'].split(":")
            target_type, target_id = edge['target'].split(":")
            edge_label = edge['attributes'].get('label', '')

            src_idx = node_global_mapping[source_id]
            dst_idx = node_global_mapping[target_id]

            src_indices.append(src_idx)
            dst_indices.append(dst_idx)

            if edge_label not in edge_type_mapping:
                edge_type_mapping[edge_label] = edge_type_counter
                edge_type_counter += 1

            edge_types.append(edge_type_mapping[edge_label])

        edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
        edge_type = torch.tensor(edge_types, dtype=torch.long)

        adjancency_node_ids = edge_index.unique().tolist()
        edge_set = set((u.item(), v.item()) for u, v in edge_index.t())
        while len(neg_edge_label_index) < edge_index.size(1):
            i = random.choice(adjancency_node_ids)
            j = random.choice(adjancency_node_ids)
            if i != j and (i, j) not in edge_set and (j, i) not in edge_set:
                neg_edge_label_index.append([i, j])

        neg_edge_label_index_tensor = torch.tensor(neg_edge_label_index).t().contiguous()
        return edge_index, edge_type, neg_edge_label_index_tensor

    def process_node_attributes_code(self, node, node_type, node_content_per_node, node_code_list, node_content_list):
        if "code" in node["attributes"]:
            if node_type not in self.all_labels_per_type:
                self.all_labels_per_type[node_type] = set()
            val = node["attributes"]["code"]
            if not isinstance(val, str):
                val = "None"
            self.all_labels_per_type[node_type].add(val)
            node_content_per_node.add(val)
            node_code_list.append(val)
            node_content_list.append(val)
        else:
            node_code_list.append("None")
            node_content_list.append("None")
        return node_content_per_node, node_code_list, node_content_list

    def process_node_attributes_time(self, node, node_type, node_time_list, encounter_time_dict, encounter_id_dict,
                                     adjacency_node_id):
        if "time" in node["attributes"]:
            time_stamp = node["attributes"]["time"]
            if time_stamp == None:
                time_stamp = "None"
            node_time_list.append(time_stamp)
        else:
            time_stamp = "None"
            node_time_list.append(time_stamp)

        if node_type == "Encounter":
            encounter_time_dict[node['key']] = time_stamp
            encounter_id_dict[node['key']] = adjacency_node_id - 1
        return node_time_list, encounter_time_dict, encounter_id_dict

    def postprocessing_all_labels_per_type(self):
        if "None" not in self.all_labels_per_type:
            self.all_labels_per_type["None"] = set()
            self.all_labels_per_type["None"].add("None")

        if "End" not in self.all_labels_per_type:
            self.all_labels_per_type["End"] = set()
            self.all_labels_per_type["End"].add("End")

    def process_context_features(self, data):
        context_features = None
        if self.context_drop != "all":
            feature_dict = {}
            for key, val in data['attributes'].items():
                if key in ['class', 'patient_reference']:
                    continue
                if isinstance(val, dict):
                    for sub_key, sub_val in val.items():
                        feature_dict[f"{key}_{sub_key}"] = [sub_val]
                else:
                    feature_dict[key] = [val]
            context_df = pd.DataFrame(feature_dict)
            context_df, mappings = self.encode_categorical_features(context_df)
            context_features = torch.tensor(context_df.values, dtype=torch.float).unsqueeze(0)
        return context_features

    def meta_save(self, idx, unique_patient_id, node_types_per_node, node_ids_per_node, node_content_per_node,
                  node_content_list, node_code_list, node_time_list, encounter_id_tensor,
                  encounter_to_nodes_idx, encounter_time_dict, encounter_id_dict, stats, id_to_labels_map,
                  id_to_labels_map_with_types):
        self.meta[idx]["id"] = unique_patient_id
        self.meta[idx]["node_type"] = node_types_per_node
        self.meta[idx]["node_id"] = node_ids_per_node
        self.meta[idx]["node_content"] = node_content_per_node
        self.meta[idx]["node_content_list"] = node_content_list
        self.meta[idx]["node_code_list"] = node_code_list
        self.meta[idx]["node_time_list"] = node_time_list
        if self.patient_encounter_dict != None:
            self.meta[idx]["node_to_encounter"] = encounter_id_tensor
            self.meta[idx]["encounter_to_nodes_idx"] = encounter_to_nodes_idx
        self.meta[idx]["encounter_time_dict"] = encounter_time_dict
        self.meta[idx]["encounter_id_dict"] = encounter_id_dict
        self.meta[idx]["stats"] = stats
        self.meta[idx]["id_to_labels_map"] = id_to_labels_map
        self.meta[idx]["id_to_labels_map_with_types"] = id_to_labels_map_with_types

    def encode_last_encounter_labels_per_patient(self, data_list, node_idx, code, patient_file_idx,
                                                 latest_encounter_metrics_id, labels_to_id_map,
                                                 node_labels_y_hat_last):

        encounter_to_nodes_idx = self.meta[patient_file_idx]["encounter_to_nodes_idx"]
        node_idx_tuples_single_encounter = encounter_to_nodes_idx.get(latest_encounter_metrics_id, [])

        all_nodes_within_single_encounter = []
        for node_idx_enc, enc_idx in node_idx_tuples_single_encounter:
            all_nodes_within_single_encounter.append(node_idx_enc)

        if node_idx in all_nodes_within_single_encounter:
            if code in labels_to_id_map:
                mapped_label_to_index = labels_to_id_map[code]
                node_labels_y_hat_last[mapped_label_to_index] = 1.0
            else:
                mapped_label_to_index = labels_to_id_map["None"]
            label_index = torch.tensor(mapped_label_to_index, dtype=torch.long)
            data_list[patient_file_idx].y_hat_latest[node_idx] = label_index
        return node_labels_y_hat_last, data_list

    def encode_encounter_labels_per_patient(self, data_list, node_idx, code, patient_file_idx, encounter_order,
                                            labels_to_id_map,
                                            node_labels_y_patient_encounter_labels):

        for encounter_metrics_id in encounter_order:
            node_labels_y_hat_encounter = node_labels_y_patient_encounter_labels[encounter_metrics_id]

            encounter_to_nodes_idx = self.meta[patient_file_idx]["encounter_to_nodes_idx"]
            node_idx_tuples_single_encounter = encounter_to_nodes_idx.get(encounter_metrics_id, [])
            all_nodes_within_single_encounter = []

            for node_idx_enc, enc_idx in node_idx_tuples_single_encounter:
                all_nodes_within_single_encounter.append(node_idx_enc)

            if node_idx in all_nodes_within_single_encounter:
                if code in labels_to_id_map:
                    mapped_label_to_index = labels_to_id_map[code]
                    node_labels_y_hat_encounter[mapped_label_to_index] = 1.0

            node_labels_y_patient_encounter_labels[encounter_metrics_id] = node_labels_y_hat_encounter

        return node_labels_y_patient_encounter_labels, data_list

    def encode_all_lalbels_per_patient(self, data_list, node_idx, code, patient_file_idx, labels_to_id_map,
                                       node_labels_y_hat):
        if code in labels_to_id_map:
            mapped_label_to_index = labels_to_id_map[code]
            node_labels_y_hat[mapped_label_to_index] = 1.0
        else:
            mapped_label_to_index = labels_to_id_map["None"]
        label_index_position = torch.tensor(mapped_label_to_index, dtype=torch.long)
        data_list[patient_file_idx].y_hat[node_idx] = label_index_position
        return node_labels_y_hat, data_list

    def construct_all_codes_y(self, data_list):

        self.id_to_labels_map_with_types = {}
        for key, value_list in self.all_labels_per_type.items():
            for code in list(value_list):
                self.id_to_labels_map_with_types[code] = key

        self.all_labels_per_type = {k: sorted(list(v)) for k, v in self.all_labels_per_type.items()}

        if self.fixed_vocab_path is not None:
            with open(self.fixed_vocab_path, "r") as f:
                payload = json.load(f)

            labels_to_id_map = {k: int(v) for k, v in payload["labels_to_id_map"].items()}
            self.id_to_labels_map = {v: k for k, v in labels_to_id_map.items()}
            self.total_labels = len(labels_to_id_map)

        else:
            all_labels = [label for key in sorted(self.all_labels_per_type.keys())
                          for label in self.all_labels_per_type[key]]
            unique_labels = sorted(set(all_labels))

            labels_to_id_map = {label: i for i, label in enumerate(unique_labels)}
            self.id_to_labels_map = {v: k for k, v in labels_to_id_map.items()}
            self.total_labels = len(labels_to_id_map)

            if self.save_vocab_path is not None:
                print("SAVING VOCAB TO:", self.save_vocab_path)
                with open(self.save_vocab_path, "w") as f:
                    json.dump({"labels_to_id_map": labels_to_id_map}, f, indent=2)

        node_labels_y_hat = torch.zeros(self.total_labels, dtype=torch.float)
        node_labels_y_hat_last = torch.zeros(self.total_labels, dtype=torch.float)

        for patient_file_idx, raw_path in enumerate(tqdm(self.raw_paths, desc="Processing graphs")):
            node_content_list = self.meta[patient_file_idx]["node_content_list"]
            patient_id = self.meta[patient_file_idx]["id"]
            data_list[patient_file_idx].y_hat = torch.zeros((len(node_content_list), 1), dtype=torch.long)
            data_list[patient_file_idx].y_hat_latest = torch.zeros((len(node_content_list), 1), dtype=torch.long)

            node_labels_y_patient_encounter_labels = {}

            encounter_time_dict = self.meta[patient_file_idx]["encounter_time_dict"]
            encounter_order = [k for k, v in sorted(encounter_time_dict.items(), key=lambda x: x[1])]
            latest_encounter_metrics_id = encounter_order[-1]

            for encounter_metrics_id in encounter_order:
                if encounter_metrics_id not in node_labels_y_patient_encounter_labels.keys():
                    node_labels_y_hat_all = torch.zeros(self.total_labels, dtype=torch.float)
                    node_labels_y_patient_encounter_labels[encounter_metrics_id] = node_labels_y_hat_all

            for node_idx, code in enumerate(node_content_list):
                node_labels_y_hat, data_list = self.encode_all_lalbels_per_patient(data_list, node_idx, code,
                                                                                   patient_file_idx, labels_to_id_map,
                                                                                   node_labels_y_hat)

                node_labels_y_hat_last, data_list = self.encode_last_encounter_labels_per_patient(data_list, node_idx,
                                                                                                  code,
                                                                                                  patient_file_idx,
                                                                                                  latest_encounter_metrics_id,
                                                                                                  labels_to_id_map,
                                                                                                  node_labels_y_hat_last)

                node_labels_y_hat_encounter, data_list = self.encode_encounter_labels_per_patient(data_list, node_idx,
                                                                                                  code,
                                                                                                  patient_file_idx,
                                                                                                  encounter_order,
                                                                                                  labels_to_id_map,
                                                                                                  node_labels_y_patient_encounter_labels)

            data_list[patient_file_idx].y_hat_batch = node_labels_y_hat.long()
            data_list[patient_file_idx].y_hat_batch_last = node_labels_y_hat_last.long()

            self.meta[patient_file_idx]["y_hat_batch_all_encs"] = node_labels_y_hat_encounter
        return data_list

    def process(self):
        data_list = []
        label_mapping = {code: idx for idx, code in enumerate(self.label_codes)}
        label_mapping['None'] = -1
        edge_type_mapping = {}
        edge_type_counter = 0
        graph_labels = torch.zeros(0)
        node_labels_per_graph = {}

        for idx, raw_path in enumerate(tqdm(self.raw_paths, desc="Processing graphs")):
            with open(raw_path, 'r') as f:
                data = json.load(f)

            self.meta[idx] = {}
            node_types_per_node = {}
            node_ids_per_node = {}
            node_content_per_node = set()
            node_content_list = []
            node_code_list = []
            node_time_list = []
            nodes = {}
            src_indices, dst_indices, edge_types = [], [], []
            encounter_time_dict = {}
            encounter_id_dict = {}
            node_global_mapping = {}
            adjacency_node_id = 0
            neg_edge_label_index = []

            unique_patient_id = data["attributes"]["patient_reference"]

            graph_label_key = "prufgrund"
            graph_labels, graph_label_encoded = self.get_graph_labels(data, graph_label_key, label_mapping,
                                                                      graph_labels)
            graph_label = torch.tensor(graph_label_encoded, dtype=torch.long)

            y = torch.zeros(0, dtype=torch.long)
            for node in data.get('nodes', []):
                node_type, node_id = node['key'].split(":")
                if node_type not in nodes:
                    nodes[node_type] = []
                node["attributes"]["patient_reference"] = unique_patient_id
                nodes[node_type].append(node)

                if node_id not in node_global_mapping:
                    node_global_mapping[node_id] = adjacency_node_id
                    adjacency_node_id += 1

                if node_type not in self.node_type_mapping:
                    self.node_type_mapping[node_type] = self.node_type_counter
                    self.node_type_counter += 1

                node_types_per_node[adjacency_node_id - 1] = node_type
                node_ids_per_node[adjacency_node_id - 1] = node_id

                node_content_per_node, node_code_list, node_content_list = self.process_node_attributes_code(node,
                                                                                                             node_type,
                                                                                                             node_content_per_node,
                                                                                                             node_code_list,
                                                                                                             node_content_list)

                node_time_list, encounter_time_dict, encounter_id_dict = self.process_node_attributes_time(node,
                                                                                                           node_type,
                                                                                                           node_time_list,
                                                                                                           encounter_time_dict,
                                                                                                           encounter_id_dict,
                                                                                                           adjacency_node_id)
                node_type_idx = self.node_type_mapping[node_type]
                y = torch.cat((y, torch.tensor([node_type_idx])))


            end_node_id = f"end_{unique_patient_id}"

            if end_node_id not in node_global_mapping:
                node_global_mapping[end_node_id] = adjacency_node_id
                end_adjacency_idx = adjacency_node_id
                adjacency_node_id += 1

            node_types_per_node[end_adjacency_idx] = "End"
            node_ids_per_node[end_adjacency_idx] = end_node_id
            node_content_per_node.add("End")
            node_code_list.append("End")
            node_content_list.append("End")
            node_time_list.append("end")

            end_type_idx = self.node_type_mapping["End"]
            y = torch.cat((y, torch.tensor([end_type_idx])))

            if len(encounter_time_dict) > 0:
                sorted_encounters = sorted(encounter_time_dict.items(), key=lambda x: x[1])
                last_encounter_key = sorted_encounters[-1][0]
                last_encounter_adj_id = encounter_id_dict[last_encounter_key]

                src_indices.append(last_encounter_adj_id)
                dst_indices.append(end_adjacency_idx)

                if "NEXT" not in edge_type_mapping:
                    edge_type_mapping["NEXT"] = edge_type_counter
                    edge_type_counter += 1
                edge_types.append(edge_type_mapping["NEXT"])


            encounter_time_dict = dict(sorted(encounter_time_dict.items(), key=lambda x: x[1]))

            encounter_id_tensor, encounter_to_nodes_idx = self.process_encounter_membership(unique_patient_id,
                                                                                            node_ids_per_node)

            self.postprocessing_all_labels_per_type()

            edge_index, edge_type, neg_edge_label_index_tensor = self.process_edges(data, node_global_mapping,
                                                                                    src_indices, dst_indices,
                                                                                    edge_type_mapping,
                                                                                    edge_type_counter,
                                                                                    edge_types, neg_edge_label_index)

            loader = data_loader()
            x_list = []

            if self.use_svd_embeddings and self._svd_embedding is not None:
                for node_idx in range(len(node_ids_per_node)):
                    node_type = node_types_per_node[node_idx]
                    code      = node_code_list[node_idx]

                    if node_type == "Encounter":
                        slot = self._svd_code_to_idx.get("Encounter", 0)
                    elif code in self._svd_code_to_idx:
                        slot = self._svd_code_to_idx[code]
                    else:
                        slot = self._svd_code_to_idx.get("None", 0)

                    x_list.append(self._svd_embedding.weight[slot].detach())

            elif self.embedding_mode == "gnn" and self._code_embedding is not None:
                for node_idx in range(len(node_ids_per_node)):
                    node_type = node_types_per_node[node_idx]
                    code      = node_code_list[node_idx]
                    if node_type == "Encounter":
                        slot = self._code_to_idx.get("Encounter", 0)
                    elif code in self._code_to_idx:
                        slot = self._code_to_idx[code]
                    else:
                        slot = self._code_to_idx.get("None", 0)
                    x_list.append(self._code_embedding.weight[slot].detach())

            else:
                self.type_embeddings = loader.initialize_type_embeddings(
                    self.node_type_mapping, num_features=self.init_feature_dim
                )
                for node_idx in range(len(node_ids_per_node)):
                    node_type = node_types_per_node[node_idx]
                    type_idx  = self.node_type_mapping[node_type]
                    x_list.append(self.type_embeddings.weight[type_idx])

            x = torch.stack(x_list, dim=0)

            context_features = self.process_context_features(data)

            stats = {"num_nodes": len(node_global_mapping),
                     "num_edge_types": len(edge_type_mapping),
                     "num_node_types": len(torch.unique(y)),
                     }

            data = Data(x=x,
                        edge_index=edge_index,
                        edge_type=edge_type,
                        y=y,
                        neg_edge_label_index=neg_edge_label_index_tensor,
                        pos_edge_label_index=edge_index,
                        context_features=context_features,
                        graph_label=graph_label,
                        stats=stats,
                        meta_id=idx)
            data_list.append(data)

            self.meta_save(idx, unique_patient_id, node_types_per_node, node_ids_per_node, node_content_per_node,
                           node_content_list, node_code_list, node_time_list, encounter_id_tensor,
                           encounter_to_nodes_idx, encounter_time_dict, encounter_id_dict, stats, self.id_to_labels_map,
                           self.id_to_labels_map_with_types)

            node_labels_per_graph[idx] = node_content_per_node

        max_dim = max(
            d.context_features.size(2) if d.context_features is not None else 0
            for d in data_list
        )

        data_list = self.construct_all_codes_y(data_list)

        data_list = [self.pad_context_features(d, dim=max_dim) for d in data_list]
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

        torch.save(self.meta, os.path.join(self.processed_dir, "meta.pt"))

    @staticmethod
    def encode_categorical_features(df: pd.DataFrame):
        mappings = {}
        for col in df.select_dtypes(include=['object', 'category']):
            df[col], mappings[col] = pd.factorize(df[col])
        return df, mappings

    def process_only_tensors(self):
        data_list = []
        label_mapping = {code: idx for idx, code in enumerate(self.label_codes)}
        label_mapping['None'] = -1
        edge_type_mapping = {}
        edge_type_counter = 0
        node_types_set = set()
        graph_labels = torch.zeros(0)

        for idx, raw_path in enumerate(tqdm(self.raw_paths, desc="Processing graphs")):
            with open(raw_path, 'r') as f:
                data = json.load(f)

            self.meta[idx] = {}

            nodes = {}
            src_indices, dst_indices, edge_types = [], [], []

            node_global_mapping = {}
            adjacency_node_id = 0

            neg_edge_label_index = []

            unique_patient_id = data["attributes"]["patient_reference"]

            graph_label_key = "prufgrund"

            if graph_label_key in data["attributes"]:
                graph_label = data["attributes"][graph_label_key]

                if graph_label_key == "prufgrund":
                    graph_label = "Yes"

                graph_label_encoded = label_mapping[graph_label]
            else:
                graph_label = "No"
                graph_label_encoded = label_mapping[graph_label]

            graph_labels = torch.cat((graph_labels, torch.tensor([graph_label_encoded])))

            y = torch.zeros(0, dtype=torch.long)
            for node in data.get('nodes', []):
                node_type, node_id = node['key'].split(":")
                if node_type not in nodes:
                    nodes[node_type] = []
                node["attributes"]["patient_reference"] = unique_patient_id
                nodes[node_type].append(node)
                node_types_set.add(node_type)

                if node_id not in node_global_mapping:
                    node_global_mapping[node_id] = adjacency_node_id
                    adjacency_node_id += 1

                if node_type not in self.node_type_mapping:
                    self.node_type_mapping[node_type] = self.node_type_counter
                    self.node_type_counter += 1

                node_type_idx = self.node_type_mapping[node_type]
                y = torch.cat((y, torch.tensor([node_type_idx])))

            for edge in data.get('edges', []):
                source_type, source_id = edge['source'].split(":")
                target_type, target_id = edge['target'].split(":")
                edge_label = edge['attributes'].get('label', '')

                src_idx = node_global_mapping[source_id]
                dst_idx = node_global_mapping[target_id]

                src_indices.append(src_idx)
                dst_indices.append(dst_idx)

                if edge_label not in edge_type_mapping:
                    edge_type_mapping[edge_label] = edge_type_counter
                    edge_type_counter += 1

                edge_types.append(edge_type_mapping[edge_label])

            edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
            edge_type = torch.tensor(edge_types, dtype=torch.long)

            adjancency_node_ids = edge_index.unique().tolist()
            edge_set = set((u.item(), v.item()) for u, v in edge_index.t())
            while len(neg_edge_label_index) < edge_index.size(1):
                i = random.choice(adjancency_node_ids)
                j = random.choice(adjancency_node_ids)
                if i != j and (i, j) not in edge_set and (j, i) not in edge_set:
                    neg_edge_label_index.append([i, j])

            neg_edge_label_index_tensor = torch.tensor(neg_edge_label_index).t().contiguous()

            graph_label = torch.tensor(graph_label_encoded, dtype=torch.long)

            loader = data_loader()
            x = loader.initialize_homo_node_xavier_pyg(nodes, num_features=50)

            context_features = None
            if self.context_drop != "all":
                feature_dict = {}
                for key, val in data['attributes'].items():
                    if key in ['class', 'patient_reference']:
                        continue
                    if isinstance(val, dict):
                        for sub_key, sub_val in val.items():
                            feature_dict[f"{key}_{sub_key}"] = [sub_val]
                    else:
                        feature_dict[key] = [val]
                context_df = pd.DataFrame(feature_dict)
                context_df, mappings = self.encode_categorical_features(context_df)
                context_features = torch.tensor(context_df.values, dtype=torch.float).unsqueeze(0)

            stats = {"num_nodes": len(node_global_mapping),
                     "num_edge_types": len(edge_type_mapping),
                     "num_node_types": len(torch.unique(y)),
                     }

            data = Data(x=x,
                        edge_index=edge_index,
                        edge_type=edge_type,
                        y=y,
                        neg_edge_label_index=neg_edge_label_index_tensor,
                        pos_edge_label_index=edge_index,
                        context_features=context_features,
                        graph_label=graph_label,
                        stats=stats,
                        meta_id=idx)
            data_list.append(data)

            self.meta[idx]["id"] = unique_patient_id

        max_dim = max(
            d.context_features.size(2) if d.context_features is not None else 0
            for d in data_list
        )

        def pad_context_features(d, dim=max_dim):
            if d.context_features is None:
                d.context_features = torch.zeros((1, 1, dim), dtype=torch.float)
            elif d.context_features.size(2) < dim:
                pad_size = dim - d.context_features.size(2)
                padding = torch.zeros((d.context_features.size(0), d.context_features.size(1), pad_size),
                                      dtype=torch.float)
                d.context_features = torch.cat([d.context_features, padding], dim=2)
            return d

        data_list = [pad_context_features(d) for d in data_list]

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

        torch.save(self.meta, os.path.join(self.processed_dir, "meta.pt"))

