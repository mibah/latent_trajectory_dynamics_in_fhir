import sys
import os
import pickle
from src.nn_models.GCN_3Layer import GCN_Trainer

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)
print("Current sys.path:", sys.path)

import torch
from src.utils.data_loader import data_loader
from src.utils.graph_utils import Supervised_utils
from src.configurations.training_config import parse_config, TrainingConfig

from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
from src.configurations.hetero_graph_config import hetero_graph_config
from src.evaluation.evaluator import Evaluation

os.environ['TORCH'] = torch.__version__
print(torch.__version__)
device = 'cuda' if torch.cuda.is_available() else 'cpu'


class Configurator:
    def __init__(self):
        print("init")
        self.config_struct = None

    def get_data(self, config: TrainingConfig):
        data_set_name = config.data_set_name
        embedding_path_name = config.embedding_path_name
        num_epochs = config.num_epoch
        default_feature_size = config.default_feature_size
        hidden_channels = config.hidden_channels
        batch_size = config.batch_size

        current_dir = os.path.dirname(os.path.abspath(__file__))
        one_level_up_dir = os.path.dirname(current_dir)
        data_file_path = os.path.join(one_level_up_dir, 'data', data_set_name)
        temp_dir = os.path.join(data_file_path, 'homo/tmp')
        os.makedirs(temp_dir, exist_ok=True)
        temp_file_path = os.path.join(temp_dir, 'batches.pkl')


        graph_config = hetero_graph_config()
        icd_codes = graph_config.icd_codes
        loader = data_loader()
        graph_utils = Supervised_utils()
        batches = loader.load_homo_batch_from_json(
            directory_path=data_file_path,
            batch_size=batch_size,
            num_features=default_feature_size,
            temp_file_path=temp_file_path,
            icd_codes=icd_codes,
            refresh_graph=config.refresh_graph,
            with_features=config.with_features,
            super_node=config.super_node,
            embedding_path=embedding_path_name)
        return batches

    def get_device(self, config) -> Optional[torch.device]:
        if not config.no_cuda and torch.cuda.is_available():
            device = torch.device(f"cuda:{config.device}")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = True
            return device
        return torch.device("cpu")

    def get_config(self, config_path, optional_path = None):
        if optional_path is not None:
            base_path = Path(__file__).resolve().parent
            relative_config_path = base_path / optional_path
            self.config_struct = parse_config(str(relative_config_path))
            return self.config_struct
        else:
            self.config_struct = parse_config(config_path)
            return self.config_struct

    def get_model(self, config: TrainingConfig, graph_config, data):
        batch = data[0]
        batch_raw = batch["raw"]
        nodes = batch_raw["nodes"]
        default_feature_size = config.default_feature_size

        model = GCN_Trainer(default_feature_size,
                                   num_features=default_feature_size,
                                   num_classes=len(nodes.keys()),
                                   config=graph_config)
        return model

    def save_model(self, config: TrainingConfig, model: torch.nn.Module, epoch: int) -> None:
        saver_dict = {"model": model.state_dict()}
        path_ = f"{config.output_model_dir}/{config.pretrainer}/{config.data_set_name}"
        Path(path_).mkdir(parents=True, exist_ok=True)
        torch.save(saver_dict, f"{path_}/epoch{epoch}_model_complete.pth")

    def save_embeddings(self, config: TrainingConfig, node_embeddings):
        Path(f"{config.embedding_out_path}/{config.data_set_name}").mkdir(parents=True, exist_ok=True)
        path = f"{config.embedding_out_path}/{config.data_set_name}/{config.model}_embeddings.pkl"
        with open(path, "wb") as f:
            pickle.dump([node_embeddings], f)

    def load_model(self, config: TrainingConfig, device: torch.device, epoch) -> dict:
        path = f"{config.output_model_dir}/{config.pretrainer}/{config.data_set_name}"
        file_name = f"{path}/epoch{epoch}_model_complete.pth"
        print(f"\nLoad checkpoint from path {file_name}...")
        return torch.load(file_name, map_location=device)

    def get_evaluator(self, config):
        evaluator = Evaluation(config)
        return evaluator

    def get_main_context(self, params):

        main_context = {}

        current_dir = os.path.dirname(os.path.abspath(__file__))
        current_dir = os.path.dirname(current_dir)
        current_dir = os.path.dirname(current_dir)
        data_file_path = os.path.join(current_dir, 'data',
                                      "paris")

        temp_dir = os.path.join(data_file_path, 'homo/tmp')
        os.makedirs(temp_dir, exist_ok=True)
        temp_file_path = os.path.join(temp_dir, 'batches.pkl')

        context_drop = self.config_struct.context_drop
        if context_drop == ["all"]:
            context_dimensions = 0
        else:
            context_dimensions = 18 - len(context_drop)

        batch_size = self.config_struct.batch_size
        batch_size = 1
        heads = self.config_struct.heads
        test_percentage = self.config_struct.test_percentage
        task = self.config_struct.task
        graph_config = hetero_graph_config()
        data_split = self.config_struct.data_split
        k_folds = params["k_folds"] if params is not None and "k_folds" in params else 4
        fold_idx = params["fold_idx"] if params is not None and "fold_idx" in params else 0

        embedding_type = self.config_struct.embedding_type
        graph_label_key = params[
            "graph_label_key"] if params is not None and "graph_label_key" in params else "prufgrund"
        graph_label_key, icd_codes = graph_config.get_labels(graph_label_key)

        use_wandb = True
        wandb_project = "sup_graph"
        wandb_run_name = "sup_graph_gat_read"
        group_id = params["group_id"] if params is not None and "group_id" in params else 15
        group_name = f"{data_split}_gat_{group_id}"

        main_context["data_file_path"] = data_file_path
        main_context["temp_dir"] = temp_dir
        main_context["context_drop"] = context_drop
        main_context["context_dimensions"] = context_dimensions
        main_context["batch_size"] = batch_size
        main_context["heads"] = heads
        main_context["test_percentage"] = test_percentage
        main_context["task"] = task
        main_context["graph_config"] = graph_config
        main_context["data_split"] = data_split
        main_context["k_folds"] = k_folds
        main_context["fold_idx"] = fold_idx
        main_context["embedding_type"] = embedding_type
        main_context["graph_label_key"] = graph_label_key
        main_context["icd_codes"] = icd_codes
        main_context["use_wandb"] = use_wandb
        main_context["wandb_project"] = wandb_project
        main_context["wandb_run_name"] = wandb_run_name
        main_context["group_id"] = group_id
        main_context["group_name"] = group_name

        print(
            f"num_epochs: {self.config_struct.num_epoch}, default_feature_size: {self.config_struct.default_feature_size}, hidden_channels: {self.config_struct.hidden_channels}, "
            f"lr: {self.config_struct.lr}, contex_dimensions: {context_dimensions}, batch_size: {batch_size}, heads: {heads}, test_percentage: {test_percentage},"
            f"data_split: {data_split}, k_folds: {k_folds}, embedding_type: {embedding_type}, graph_label_key: {graph_label_key}, "
            f"num_classes: {self.config_struct.num_class}, data_set_name: {self.config_struct.data_set_name}, wand_project: {wandb_project}, wand_run_name: {wandb_run_name},"
            f"wand_group_name: {group_name}")

        return main_context