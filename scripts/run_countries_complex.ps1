# run_countries_complex.ps1 — Windows PowerShell version of the Countries/ComplEx pipeline.
# Run from the repo root (D:\Project\robust-embedding) with the venv active:
#     .\.venv\Scripts\Activate.ps1
#     powershell -ExecutionPolicy Bypass -File scripts\run_countries_complex.ps1
#
# It reuses the same scripts as the UMLS/TransE project; only these env vars change.

$ErrorActionPreference = "Stop"
function Check { if ($LASTEXITCODE -ne 0) { throw "A step failed (exit $LASTEXITCODE)." } }

# ---- shared settings for the whole Countries/ComplEx run ----
$env:KGE_MODEL   = "ComplEx"
$env:KGE_DIM     = "32"
$env:KGE_EPOCHS  = "128"
$env:KGE_BATCH   = "256"
$env:KGE_LR      = "0.05"
$env:KGE_CLEAN_DIR    = "data/Countries_S1_clean"
$env:KGE_CLEAN_EMB    = "out/cc_clean"
$env:KGE_TARGETS      = "out/cc_targets.tsv"
$env:KGE_DELETED_DIR  = "data/Countries_deleted"
$env:KGE_DEL_FILE     = "out/cc_del_deletion.tsv"

Write-Host "== 1/8 train clean ComplEx =="
python scripts/03_train_clean_countries.py; Check
python scripts/04_extract_embeddings.py Experiments/Countries_ComplEx_clean out/cc_clean; Check

Write-Host "== 2/8 select target triples (rank<=10) =="
python scripts/05_select_targets.py out/cc_clean data/Countries_S1_clean out/cc_targets.tsv --max_rank 10; Check

Write-Host "== 3/8 generate the 3 addition attacks (truth heuristic) =="
foreach ($PAT in "symmetry","inversion","composition") {
  python scripts/06_generate_attack.py out/cc_clean data/Countries_S1_clean out/cc_targets.tsv $PAT truth "out/cc_adv_${PAT}_truth.tsv"; Check
}

Write-Host "== 4/8 build poisoned datasets + retrain ComplEx + extract =="
foreach ($PAT in "symmetry","inversion","composition") {
  python scripts/07_build_poisoned_dataset.py data/Countries_S1_clean "out/cc_adv_${PAT}_truth.tsv" "data/Countries_poisoned_${PAT}_truth"; Check
  python scripts/08_train_poisoned.py "data/Countries_poisoned_${PAT}_truth" "Experiments/Countries_ComplEx_poisoned_${PAT}_truth" ComplEx; Check
  python scripts/04_extract_embeddings.py "Experiments/Countries_ComplEx_poisoned_${PAT}_truth" "out/cc_poisoned_${PAT}_truth"; Check
}

Write-Host "== 5/8 deletion attack (choose -> remove -> verify) =="
python scripts/10_generate_deletion.py; Check
python scripts/11_build_deleted_dataset.py; Check
python scripts/12_verify_deletion.py; Check

Write-Host "== 6/8 train deleted ComplEx + extract =="
python scripts/08_train_poisoned.py data/Countries_deleted Experiments/Countries_ComplEx_deleted ComplEx; Check
python scripts/04_extract_embeddings.py Experiments/Countries_ComplEx_deleted out/cc_deleted; Check

Write-Host "== 7/8 MRR comparison =="
python scripts/09_evaluate_compare.py `
  --targets out/cc_targets.tsv `
  --clean_emb out/cc_clean --clean_dir data/Countries_S1_clean `
  --runs symmetry_truth:out/cc_poisoned_symmetry_truth:data/Countries_poisoned_symmetry_truth `
         inversion_truth:out/cc_poisoned_inversion_truth:data/Countries_poisoned_inversion_truth `
         composition_truth:out/cc_poisoned_composition_truth:data/Countries_poisoned_composition_truth `
         deletion:out/cc_deleted:data/Countries_deleted `
  --out_csv results/comparison_countries_complex.csv `
  --out_png results/comparison_countries_complex.png; Check

Write-Host "== 8/8 plausibility scores =="
$env:KGE_BASELINE       = "clean"
$env:KGE_SCORE_CSV      = "results/comparison_score_countries_complex.csv"
$env:KGE_SCORE_CHG_CSV  = "results/comparison_score_countries_complex_changes.csv"
$env:KGE_PLAUS_MODELS   = "clean:Experiments/Countries_ComplEx_clean,symmetry_truth:Experiments/Countries_ComplEx_poisoned_symmetry_truth,inversion_truth:Experiments/Countries_ComplEx_poisoned_inversion_truth,composition_truth:Experiments/Countries_ComplEx_poisoned_composition_truth,deletion:Experiments/Countries_ComplEx_deleted"
python scripts/13_plausibility_scores.py; Check

Write-Host ""
Write-Host "== DONE =="
Get-Content results/comparison_countries_complex.csv
