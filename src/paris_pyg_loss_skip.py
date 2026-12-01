import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)
import wandb
import torch
from src.configurations.hetero_graph_config import hetero_graph_config
from src.nn_models.GVAE_paris_experi_loss_skip import VariationalGCNEncoder, ConditionalVGAE
from src.configurations.configurator import Configurator
from torch_geometric.loader import DataLoader
from src.utils.pyg_loader import HeteroJSONDataset
import shutil
from utils.generation_utils import visualize_generated_vs_real
from utils.generation_utils import analyze_dataset
from src.utils.model_checkpoint_manager import ModelCheckpointManager
import warnings

import numpy as np
import matplotlib.pyplot as plt

from src.nn_models.patient_routing import PatientRouter
from src.nn_models.GVAE_moe_hard import build_hard_moe_model

def dataset_analysis(dataset):


    from src.utils.encounter_impact_analyzer import EncounterImpactAnalyzer

    print("\n" + "🔬 " * 40)
    print("CHECKING ENCOUNTER-LEVEL IMPACT")
    print("🔬 " * 40)

    analyzer = EncounterImpactAnalyzer(dataset)

    print("\n📊 Testing with Top-500 vocabulary...")

    from vocabulary_filter import VocabularyFilter
    vocab_filter = VocabularyFilter(dataset)
    sorted_codes = sorted(vocab_filter.code_counts.items(),
                          key=lambda x: x[1],
                          reverse=True)
    filtered_vocab_500 = set(code for code, count in sorted_codes[:500])

    impact_500 = analyzer.analyze_encounter_impact(filtered_vocab_500)

    print("\n" + "=" * 80)
    print("DECISION ANALYSIS")
    print("=" * 80)

    if impact_500['empty_percentage'] < 5.0:
        print("✅ SAFE: <5% encounters become empty")
        print(f"   → Can use 500-code vocabulary safely")
        print(f"   → {impact_500['empty_encounters']} / {impact_500['total_encounters']} "
              f"encounters affected")
        decision = "USE_500"

    elif impact_500['empty_percentage'] < 10.0:
        print("⚠️  MODERATE RISK: 5-10% encounters become empty")
        print(f"   → Should test with larger vocabulary")
        print(f"   → OR handle empty encounters in training")
        decision = "TEST_LARGER"

    else:
        print("🚨 HIGH RISK: >10% encounters become empty")
        print(f"   → Need larger vocabulary")
        print(f"   → Testing alternative sizes...")
        decision = "NEED_LARGER"

    print("=" * 80 + "\n")

    if decision != "USE_500":
        print("\n📊 Testing alternative vocabulary sizes...\n")

        for vocab_size in [600, 700, 800, 1000]:
            sorted_codes = sorted(vocab_filter.code_counts.items(),
                                  key=lambda x: x[1],
                                  reverse=True)
            filtered_vocab_test = set(code for code, count in sorted_codes[:vocab_size])

            impact_test = analyzer.analyze_encounter_impact(filtered_vocab_test)

            print(f"Vocab size {vocab_size}:")
            print(f"  • Empty encounters: {impact_test['empty_percentage']:.1f}%")
            print(f"  • Mean codes/encounter: {impact_test['mean_codes_after']:.1f}")

            if impact_test['empty_percentage'] < 5.0:
                print(f"  ✅ This size is SAFE!\n")
                recommended_size = vocab_size
                break
        else:
            print("\n⚠️  All sizes have >5% empty. Using 500 with handling.\n")
            recommended_size = 500

    print("\n" + "💡 " * 40)
    print("FINAL RECOMMENDATION")
    print("💡 " * 40)

    if decision == "USE_500":
        print(f"✅ Use 500-code vocabulary")
        print(f"   • Empty encounters: {impact_500['empty_percentage']:.1f}%")
        print(f"   • Coverage: 86.0%")
        print(f"   • Safe for training")

    else:
        print(f"✅ Use {recommended_size}-code vocabulary")
        print(f"   • Balances safety and reduction")
        print(f"   • Handles empty encounters better")
        print(f"   • May need to adjust coverage expectations")

    print("\n💡 Note on Empty Encounters:")
    print("   Small number of empty encounters (<5%) is acceptable because:")
    print("   1. They can be filtered during training")
    print("   2. Most patients still have many valid encounters")
    print("   3. Alternative: pad with <UNK> token instead of removing")
    print("\n")

    from vocabulary_filter import VocabularyFilter

    print("\n" + "🔍 " * 40)
    print("VOCABULARY ANALYSIS")
    print("🔍 " * 40)

    vocab_filter = VocabularyFilter(dataset)

    print("\n📊 Step 1: Analyzing current vocabulary...")
    stats = vocab_filter.analyze(show_plots=False)

    print("\n📊 Step 2: Comparing filtering strategies...")
    comparison_results = vocab_filter.compare_strategies()

    print("\n📊 Step 3: Applying Paris et al. (2019) strategy...")
    paris_result = vocab_filter.apply_paris_strategy(
        min_count=50,
        keep_top_k=944,
        group_by_chapter=True
    )

    print("\n📊 Step 4: Suggesting optimal vocabulary...")
    suggestion = vocab_filter.suggest_optimal_vocabulary(target_size=500)

    print("\n📊 Step 5: Applying suggested strategy...")
    if suggestion['strategy'] == 'top_k':
        filtered = vocab_filter.apply_coverage_filter(
            target_coverage=suggestion['coverage'] / 100
        )
    else:
        filtered = vocab_filter.apply_frequency_filter(
            min_count=suggestion['param']
        )

    print("\n" + "✅ " * 40)
    print("VOCABULARY ANALYSIS COMPLETE")
    print("✅ " * 40)
    print(f"\n💡 Recommendation:")
    print(f"   Original vocabulary: {stats['total_codes']} codes")
    print(f"   Suggested vocabulary: {suggestion['vocab_size']} codes")
    print(f"   Coverage retained: {suggestion['coverage']:.1f}%")
    print(f"   Reduction: {(1 - suggestion['vocab_size'] / stats['total_codes']) * 100:.1f}%")
    print("\n")

    print("\n" + "=" * 70)
    print("DEBUG: DATASET LABEL MAPPINGS")
    print("=" * 70)
    print(f"Total labels: {dataset.total_labels}")
    print(
        f"Number of entries in id_to_labels_map: {len(dataset.id_to_labels_map) if dataset.id_to_labels_map else 'None'}")
    print(f"Number of entries in node_type_mapping: {len(dataset.node_type_mapping)}")
    print(f"\nnode_type_mapping: {dataset.node_type_mapping}")
    print(f"\nFirst 20 id_to_labels_map entries:")
    if dataset.id_to_labels_map:
        for i, (k, v) in enumerate(list(dataset.id_to_labels_map.items())[:20]):
            print(f"  {k}: {v}")
    print(f"\nFirst 20 id_to_labels_map_with_types entries:")
    if dataset.id_to_labels_map_with_types:
        for i, (k, v) in enumerate(list(dataset.id_to_labels_map_with_types.items())[:20]):
            print(f"  {k}: {v}")
    print(f"\nall_labels_per_type keys: {list(dataset.all_labels_per_type.keys())}")
    print(f"Sample from all_labels_per_type['Condition'] (first 5):")
    if 'Condition' in dataset.all_labels_per_type:
        print(f"  {dataset.all_labels_per_type['Condition'][:5]}")
    print("=" * 70 + "\n")

    print("\n" + "=" * 60)
    print("ENCOUNTER STATISTICS PER PATIENT")
    print("=" * 60)

    encounter_counts = []
    for idx in range(len(dataset)):
        meta = dataset.meta[idx]

        encounter_time_dict = meta.get("encounter_time_dict", {})
        num_encounters = len(encounter_time_dict)
        encounter_counts.append(num_encounters)

        if idx < 10:
            patient_id = meta["id"]
            print(f"Patient {idx:3d} (ID: {patient_id}): {num_encounters:2d} encounters")

    print("\n" + "=" * 60)
    print("EMPIRICAL HAZARD ANALYSIS")
    print("=" * 60)


    import numpy as np
    encounter_counts = np.array(encounter_counts)

    print("\n" + "-" * 60)
    print("SUMMARY STATISTICS:")
    print(f"Total patients: {len(encounter_counts)}")
    print(f"Min encounters: {encounter_counts.min()}")
    print(f"Max encounters: {encounter_counts.max()}")
    print(f"Mean encounters: {encounter_counts.mean():.2f}")
    print(f"Median encounters: {np.median(encounter_counts):.2f}")
    print(f"Std encounters: {encounter_counts.std():.2f}")

    print("\n" + "-" * 60)
    print("DISTRIBUTION:")
    unique, counts = np.unique(encounter_counts, return_counts=True)
    for enc_count, patient_count in zip(unique, counts):
        percentage = (patient_count / len(encounter_counts)) * 100
        bar = "█" * int(percentage / 2)
        print(f"{enc_count:2d} encounters: {patient_count:3d} patients ({percentage:5.1f}%) {bar}")

    single_encounter_patients = np.sum(encounter_counts == 1)
    print("\n" + "=" * 60)
    print(
        f"⚠️  CRITICAL: {single_encounter_patients} patients ({(single_encounter_patients / len(encounter_counts) * 100):.1f}%) have only 1 encounter!")
    print(f"    These are vulnerable to the END-prediction gradient explosion bug.")
    print("=" * 60 + "\n")


    print("\n=== END Node Check ===")
    print("Node type mapping:", dataset.node_type_mapping)
    print("First graph y:", dataset[0].y)
    print("Unique node types:", torch.unique(dataset[0].y))
    print("'End' in mapping?", 'End' in dataset.node_type_mapping)

    meta = dataset.my_meta[0]
    print("Node types:", meta['node_type'])
    print("END nodes:", [k for k, v in meta['node_type'].items() if v == 'End'])

def plot_empirical_hazard_from_counts(encounter_counts, max_t=None):
    encounter_counts = np.asarray(encounter_counts)

    if max_t is None:
        max_t = encounter_counts.max()

    hazard = []
    survival = []

    surv_prob = 1.0

    for t in range(1, max_t + 1):
        ended_at_t = np.sum(encounter_counts == t)
        alive_at_t = np.sum(encounter_counts >= t)

        if alive_at_t == 0:
            break

        h_t = ended_at_t / alive_at_t
        hazard.append(h_t)

        surv_prob *= (1 - h_t)
        survival.append(surv_prob)

    hazard = np.array(hazard)
    survival = np.array(survival)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    ax[0].plot(range(1, len(hazard) + 1), hazard, marker="o")
    ax[0].set_title("Empirical Hazard: P(END | alive)")
    ax[0].set_xlabel("Encounter index t")
    ax[0].set_ylabel("Hazard")
    ax[0].grid(True)

    ax[1].plot(range(1, len(survival) + 1), survival, marker="o")
    ax[1].set_title("Empirical Survival Curve")
    ax[1].set_xlabel("Encounter index t")
    ax[1].set_ylabel("P(T > t)")
    ax[1].grid(True)

    plt.tight_layout()
    plt.show(block=True)

os.environ['TORCH'] = torch.__version__
print(torch.__version__)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
warnings.filterwarnings(
    "ignore",
    message="resource_tracker: There appear to be"
)

def main(params=None, resume_from_checkpoint=False):
    configurator = Configurator()
    config = configurator.get_config(
        "src/configurations/sup_graph_gat_config.yaml", "sup_graph_gat_config.yaml")
    main_context = configurator.get_main_context(params)
    if main_context["use_wandb"]:
        wandb.init(project=main_context["wandb_project"], name=main_context["wandb_run_name"]+f"_fold:{main_context['fold_idx']}"+f"_label:{main_context['graph_label_key']}", group=main_context["group_name"])

    processed_dir = os.path.join(main_context['data_file_path'], "processed")
    shutil.rmtree(processed_dir, ignore_errors=True)

    graph_config = hetero_graph_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_channels = 64
    latent_dim = 256
    context_dim = 3
    lr = 0.01
    batch_size = 1


    checkpoint_dir = f"checkpoints/skip_experi_metastasis_{main_context['wandb_run_name']}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    data_meta = analyze_dataset(os.path.join(main_context['data_file_path'], "raw"))
    largest_encounter_size = data_meta["largest_encounter_size"]
    largest_trajectory_length = data_meta["largest_trajectory_length"]


    dataset = HeteroJSONDataset(
        root=main_context['data_file_path'],
        label_codes=main_context['icd_codes'],
        context_drop=main_context['context_drop'],
        super_node=False,
        embedding_type=main_context['embedding_type'],
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True,
        init_feature_dim=in_channels,
        embedding_mode="gnn",
    )

    code = "C77"
    id_to_label = dataset.id_to_labels_map
    label_to_id = {v: k for k, v in id_to_label.items()}
    code_idx = label_to_id.get(code)
    print("Index:", code_idx)

    classes = dataset.total_labels

    dataset_analysis(dataset)

    n = len(dataset)
    q = 0.8
    cutoff = int(np.quantile(np.arange(n), q))

    train_dataset = dataset[:cutoff]
    test_dataset = dataset[cutoff:]

    pyg_loader_train = DataLoader(train_dataset, batch_size=32, shuffle=True)
    pyg_loader_test = DataLoader(test_dataset, batch_size=32, shuffle=True)
    pyg_loader_eval = DataLoader(train_dataset, batch_size=1, shuffle=False)

    model_config = {
        'in_channels': in_channels,
        'latent_dim': latent_dim,
        'context_dim': context_dim,
        'classes': classes,
        'largest_encounter_size': largest_encounter_size,
    }

    encoder = VariationalGCNEncoder(in_channels, latent_dim, context_dim, num_labels=classes).to(device)

    model = ConditionalVGAE(encoder, in_channels, latent_dim, classes, largest_encounter_size=largest_encounter_size).to(device)
    model.gradient_tracking_enabled = True

    model = model.to(device)

    window_size = 4
    checkpoint_manager = ModelCheckpointManager(checkpoint_dir=checkpoint_dir, window_size=window_size, model_config=model_config)
    context = torch.randn(context_dim)

    if resume_from_checkpoint:
        print("\n" + "="*50)
        print("RESUMING FROM CHECKPOINT - SKIPPING TRAINING")
        print("="*50 + "\n")

        print("Loading best checkpoint from manager...")
        model = checkpoint_manager.load_best(model, trained=True)

    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
        if context is not None:
            context = context.to(device)
        epochs = 50
        beta_schedule = model.make_beta_schedule(
            n_iter=epochs,
            n_cycle=4,
            ratio=0.5,
            start=0.0,
            stop=0.005,
            mode="cyclic"
        )


        for epoch in range(epochs):
            beta = float(beta_schedule[epoch])
            model.set_epoch(epoch)

            if epoch % 5 == 0:
                print(f"📊 Epoch {epoch}: beta = {beta:.4f}")

            total_loss = 0
            train_loss, recon_loss, kl_loss, feature_loss = model.train_step_pyg(optimizer=optimizer, context=None, step_counter=1, batches=pyg_loader_train, beta=beta, lambda_prior=5, dataset=dataset, device=device)
            total_loss += train_loss

            print(f"Epoch {epoch+1} "
                  f"Loss: {train_loss:.4f}, Recon: {recon_loss:.4f}, "
                  f"KL: {kl_loss:.4f}, Feature: {feature_loss:.4f}")

            wandb.log({
                "loss_epoch": train_loss,
                "kl loss_epoch": kl_loss,
                "feature_loss": feature_loss
            })

            if epoch % 5 == 0:
                total_auc = 0
                total_ap = 0
                total_loss = 0
                total_graphs = 0

                for counter_id, data in enumerate(pyg_loader_test):
                    batch_size = data.num_graphs
                    data = data.to(device)
                    if context is not None:
                        context = context.to(device)
                    auc, ap, test_loss = model.test_step(data, context, dataset=dataset)

                    total_auc += auc * batch_size
                    total_ap += ap * batch_size
                    total_loss += test_loss * batch_size

                    total_graphs += batch_size

                avg_auc = total_auc / total_graphs
                avg_ap = total_ap / total_graphs
                avg_loss = total_loss / total_graphs

                print(
                    f"Epoch {epoch:03d} | Train Loss (accumulated): {total_loss:.4f} | Avg. Loss: {avg_loss:.4f} | Avg. AUC: {avg_auc:.4f} | Avg. AP: {avg_ap:.4f}")
                print(
                    f"[Loss Function] Total: {train_loss:.6f} | Recon: {recon_loss:.6f} | "
                    f"KL: {kl_loss:.6f} | Feature: {feature_loss:.6f}"
                )

                wandb.log({
                    "test avg loss": avg_loss,
                    "test avg auc": avg_auc,
                    "test avg ap": avg_ap,
                    "train loss (accum.)": total_loss,
                    "kl loss": kl_loss,
                    "loss": train_loss
                })

                checkpoint_manager.save_epoch(model, epoch, avg_loss, kl_loss)

        epoch_loss_avg = total_loss / len(pyg_loader_train)
        print(f"Epoch {epoch + 1} Average Loss: {epoch_loss_avg:.4f}")

        model = checkpoint_manager.load_best(model)


    os.makedirs("results", exist_ok=True)
    model.print_gradient_influence_summary()
    model.save_gradient_influence_history("results/gradient_history.csv")
    model.plot_gradient_influence_evolution(save_path="results/gradient_evolution.png")

    data_list = [data for data in pyg_loader_eval]
    context = []
    visualize_generated_vs_real(model, data_list, context, dataset, num_graphs=4, random_sample=False, last_flag = False)

    if main_context['use_wandb']:
        wandb.finish()

    print("done")


if __name__ == "__main__":
    main(resume_from_checkpoint=False)

