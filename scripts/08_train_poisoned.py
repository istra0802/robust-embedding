"""
Step 7 - retrain TransE on a poisoned dataset with EXACTLY the same
hyperparameters as the clean run (paper Section 4: "All hyperparameters
for training on original and poisoned data remain the same").

Usage:
    python scripts/08_train_poisoned.py data/UMLS_poisoned_symmetry_truth \
        Experiments/UMLS_TransE_poisoned_symmetry_truth
"""
import os
import sys
from dicee.executer import Execute
from dicee.config import Namespace

dataset_dir = sys.argv[1]
out_dir = sys.argv[2]
model = sys.argv[3] if len(sys.argv) > 3 else "TransE"   # e.g. ComplEx

# Hyperparameters can be overridden by env vars so clean and poisoned runs
# stay identical. Defaults reproduce the original UMLS/TransE settings.
args = Namespace()
args.model = model
args.dataset_dir = dataset_dir
args.path_to_store_single_run = out_dir
args.scoring_technique = "KvsAll"
args.embedding_dim = int(os.environ.get("KGE_DIM", 32))
args.num_epochs = int(os.environ.get("KGE_EPOCHS", 256))
args.batch_size = int(os.environ.get("KGE_BATCH", 1024))
args.lr = float(os.environ.get("KGE_LR", 0.01))
args.eval_model = "train_val_test"
args.random_seed = 1   # same seed as clean run -> isolates the effect of poisoning

if __name__ == "__main__":
    reports = Execute(args).start()
    print("Train MRR:", reports["Train"]["MRR"])
    print("Val   MRR:", reports["Val"]["MRR"])
    print("Test  MRR:", reports["Test"]["MRR"])
