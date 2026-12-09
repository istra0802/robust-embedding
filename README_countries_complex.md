# Countries + ComplEx run (same project, new dataset + model)

This reuses the UMLS/TransE pipeline on the **Countries** dataset with the
**ComplEx** model. The scripts were made model-aware; the TransE/UMLS runs
are unchanged (every change defaults to the old behaviour).

## What changed and why

ComplEx is a *multiplicative, complex-valued* model, so its scoring and its
relation-pattern formulas differ from TransE's *additive* ones.

- **src/kge_utils.py** — added ComplEx scoring `Re(<h,r,conj(t)>)` next to
  TransE's `-||h+r-t||`. A `KGE_MODEL` env var picks which one is used
  (default `TransE`). All ranking/eval now goes through this switch.
- **src/attacks.py** — added the ComplEx relation formulas: inverse = complex
  **conjugate** of the relation; composition = element-wise **complex product**
  of two relations (TransE used `-r` and `r1+r2`). Decoy selection is unchanged
  because it only calls the soft-truth score, which already follows `KGE_MODEL`.
- **src/deletion_attack.py** — the "most-supportive triple" score now follows
  `KGE_MODEL` too.
- **scripts/08_train_poisoned.py** — takes the model as a 3rd argument
  (default TransE) and reads hyperparameters from env vars.
- **scripts/10/11/12** — dataset/target/output paths are now env-overridable.
- **scripts/13_plausibility_scores.py** — models/targets/output are
  env-overridable (`KGE_PLAUS_MODELS`, `KGE_TARGETS`, ...). dicee's
  `triple_score` is already model-agnostic.
- **scripts/03_train_clean_countries.py** — clean ComplEx trainer (new).
- **scripts/run_countries_complex.sh** — runs the whole thing (new).

## How to run

```bash
source .venv/bin/activate
# data/Countries_S1_clean/{train,valid,test}.txt must exist (included here)
bash scripts/run_countries_complex.sh
```

## Result (tested)

Clean ComplEx target-set MRR ≈ 0.457. Effect of each attack
(`MRR_drop_%` positive = model degraded = attack worked):

| run         | MRR   | Hits@1 | Hits@10 | MRR_drop_% |
|-------------|-------|--------|---------|------------|
| clean       | 0.457 | 0.176  | 1.000   | —          |
| symmetry    | 0.388 | 0.206  | 0.824   | +15.1%     |
| inversion   | 0.330 | 0.147  | 0.706   | +27.7%     |
| composition | 0.235 | 0.118  | 0.559   | +48.5%     |
| deletion    | 0.454 | 0.206  | 0.882   | +0.6%      |

All three addition attacks degrade ComplEx (composition strongest). Deletion
removed only 3 triples here, so its effect is small.
