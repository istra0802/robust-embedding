"""
Train a CLEAN ComplEx model on the Countries dataset using dicee.

This mirrors 03_train_clean.py but for the Countries/ComplEx experiment.
Hyperparameters can be overridden by env vars (KGE_DIM/EPOCHS/BATCH/LR) so
the clean run and the poisoned runs (08_train_poisoned.py) stay identical.

Usage:
    python scripts/03_train_clean_countries.py
"""
import os
from dicee.executer import Execute
from dicee.config import Namespace

args = Namespace()
args.model = "ComplEx"
args.dataset_dir = "data/Countries_S1_clean"
args.path_to_store_single_run = "Experiments/Countries_ComplEx_clean"
args.scoring_technique = "KvsAll"
args.embedding_dim = int(os.environ.get("KGE_DIM", 32))
args.num_epochs = int(os.environ.get("KGE_EPOCHS", 128))
args.batch_size = int(os.environ.get("KGE_BATCH", 256))
args.lr = float(os.environ.get("KGE_LR", 0.05))
args.eval_model = "train_val_test"
args.random_seed = 1

if __name__ == "__main__":
    reports = Execute(args).start()
    print("Train MRR:", reports["Train"]["MRR"])
    print("Val   MRR:", reports["Val"]["MRR"])
    print("Test  MRR:", reports["Test"]["MRR"])
