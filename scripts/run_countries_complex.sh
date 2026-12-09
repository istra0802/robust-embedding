#!/usr/bin/env bash
#
# run_countries_complex.sh — the WHOLE pipeline on the Countries dataset with
# the ComplEx model, reusing the same scripts as the UMLS/TransE project.
#
# The only differences from the UMLS run are set here as env vars:
#   KGE_MODEL=ComplEx   -> the numpy attack/eval code uses the ComplEx
#                          (multiplicative, complex-valued) scoring + the
#                          ComplEx relation formulas (conjugate / complex
#                          product) instead of TransE's additive ones.
#   KGE_LR/EPOCHS/BATCH -> training hyperparameters (same for clean + poisoned).
#   KGE_* paths         -> Countries file/folder names.
#
# Prerequisites: .venv active, data staged in data/Countries_S1_clean
# (train.txt / valid.txt / test.txt).
#
# Usage from the repo root:
#   bash scripts/run_countries_complex.sh
set -e

# ---- shared settings for the whole Countries/ComplEx run ------------------ #
export KGE_MODEL=ComplEx
export KGE_DIM=32 KGE_EPOCHS=128 KGE_BATCH=256 KGE_LR=0.05
export KGE_CLEAN_DIR=data/Countries_S1_clean
export KGE_CLEAN_EMB=out/cc_clean
export KGE_TARGETS=out/cc_targets.tsv
export KGE_DELETED_DIR=data/Countries_deleted
export KGE_DEL_FILE=out/cc_del_deletion.tsv

echo "== 1/8 train clean ComplEx =="
python scripts/03_train_clean_countries.py
python scripts/04_extract_embeddings.py Experiments/Countries_ComplEx_clean out/cc_clean

echo "== 2/8 select target triples (rank<=10) =="
python scripts/05_select_targets.py out/cc_clean data/Countries_S1_clean out/cc_targets.tsv --max_rank 10

echo "== 3/8 generate the 3 addition attacks (truth heuristic) =="
for PAT in symmetry inversion composition; do
  python scripts/06_generate_attack.py out/cc_clean data/Countries_S1_clean \
      out/cc_targets.tsv "$PAT" truth "out/cc_adv_${PAT}_truth.tsv"
done

echo "== 4/8 build poisoned datasets + retrain ComplEx + extract =="
for PAT in symmetry inversion composition; do
  python scripts/07_build_poisoned_dataset.py data/Countries_S1_clean \
      "out/cc_adv_${PAT}_truth.tsv" "data/Countries_poisoned_${PAT}_truth"
  python scripts/08_train_poisoned.py "data/Countries_poisoned_${PAT}_truth" \
      "Experiments/Countries_ComplEx_poisoned_${PAT}_truth" ComplEx
  python scripts/04_extract_embeddings.py \
      "Experiments/Countries_ComplEx_poisoned_${PAT}_truth" "out/cc_poisoned_${PAT}_truth"
done

echo "== 5/8 deletion attack (choose -> remove -> verify) =="
python scripts/10_generate_deletion.py
python scripts/11_build_deleted_dataset.py
python scripts/12_verify_deletion.py

echo "== 6/8 train deleted ComplEx + extract =="
python scripts/08_train_poisoned.py data/Countries_deleted Experiments/Countries_ComplEx_deleted ComplEx
python scripts/04_extract_embeddings.py Experiments/Countries_ComplEx_deleted out/cc_deleted

echo "== 7/8 MRR comparison (clean vs 3 additions vs deletion) =="
python scripts/09_evaluate_compare.py \
  --targets out/cc_targets.tsv \
  --clean_emb out/cc_clean --clean_dir data/Countries_S1_clean \
  --runs symmetry_truth:out/cc_poisoned_symmetry_truth:data/Countries_poisoned_symmetry_truth \
         inversion_truth:out/cc_poisoned_inversion_truth:data/Countries_poisoned_inversion_truth \
         composition_truth:out/cc_poisoned_composition_truth:data/Countries_poisoned_composition_truth \
         deletion:out/cc_deleted:data/Countries_deleted \
  --out_csv results/comparison_countries_complex.csv \
  --out_png results/comparison_countries_complex.png

echo "== 8/8 plausibility scores (dicee triple_score) =="
export KGE_BASELINE=clean
export KGE_SCORE_CSV=results/comparison_score_countries_complex.csv
export KGE_SCORE_CHG_CSV=results/comparison_score_countries_complex_changes.csv
export KGE_PLAUS_MODELS="clean:Experiments/Countries_ComplEx_clean,symmetry_truth:Experiments/Countries_ComplEx_poisoned_symmetry_truth,inversion_truth:Experiments/Countries_ComplEx_poisoned_inversion_truth,composition_truth:Experiments/Countries_ComplEx_poisoned_composition_truth,deletion:Experiments/Countries_ComplEx_deleted"
python scripts/13_plausibility_scores.py

echo ""
echo "== DONE =="
echo "MRR comparison : results/comparison_countries_complex.csv"
echo "Plausibility   : results/comparison_score_countries_complex.csv"
cat results/comparison_countries_complex.csv