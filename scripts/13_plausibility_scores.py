"""
Task 1 - Plausibility scores for the TEST data (first 20 triples).

The professor asked for the plausibility score of the TEST data, computed
with dicee's own predict function, for the first 20 test triples, before
vs after each attack.

Plausibility is computed with dicee's own `triple_score` function
(logits=False -> a probability between 0 and 1).

"Plausibility score" = how strongly the model believes a triple is true
(0 to 1). clean = before attack; each other model = after that attack.
A DECREASE after the attack means the attack worked (the model believes
the true target fact less).

Usage (from the repo root, with .venv active):
    python scripts/13_plausibility_scores.py
"""
import os
import csv
from dicee import KGE


# ---- which trained models to score -------------------------------------- #
# Default = the UMLS/TransE stability setup. For another run (e.g. Countries/
# ComplEx) pass KGE_PLAUS_MODELS="name:path,name:path,..." and the plausibility
# code is model-agnostic because it uses dicee's own triple_score.
DEFAULT_MODELS = {
    "clean_1":           "Experiments/UMLS_TransE_clean",
    "clean_2":           "Experiments/UMLS_TransE_clean_seed2", #for clean 2
    "clean_3":           "Experiments/UMLS_TransE_clean_seed3", #for clean 3
    "symmetry_truth":    "Experiments/UMLS_TransE_poisoned_symmetry_truth",
    "inversion_truth":   "Experiments/UMLS_TransE_poisoned_inversion_truth",
    "composition_truth": "Experiments/UMLS_TransE_poisoned_composition_truth",
    "deletion":          "Experiments/UMLS_TransE_deleted",
}

_env_models = os.environ.get("KGE_PLAUS_MODELS", "").strip()
if _env_models:
    MODELS = {}
    for pair in _env_models.split(","):
        name, path = pair.split(":", 1)
        MODELS[name.strip()] = path.strip()
else:
    MODELS = DEFAULT_MODELS


# which column is the baseline that everything else is compared against
BASELINE = os.environ.get("KGE_BASELINE", "clean_1")


TEST_TARGETS_FILE = os.environ.get("KGE_TARGETS", "out/targets.tsv")  # true facts, rank <= 10
N_SHOW            = int(os.environ.get("KGE_NSHOW", 20))              # first N test triples
SCORE_CSV         = os.environ.get("KGE_SCORE_CSV", "results/comparison_score_test.csv")
SCORE_CHG_CSV     = os.environ.get("KGE_SCORE_CHG_CSV", "results/comparison_score_test_changes.csv")


def load_triples(path):
    triples = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                parts = line.split("\t")
                if len(parts) == 3:
                    triples.append(tuple(parts))
    return triples


def score_one(model, s, r, o):
    """
    PLAUSIBILITY score of (s, r, o) via dicee's triple_score (0..1).

    Uses dicee's own triple_score function with logits=False, so it returns
    the plausibility as a probability between 0 and 1 (1 = model fully
    believes the triple). This is the exact dicee function for plausibility.
    """
    val = model.triple_score(h=[s], r=[r], t=[o], logits=False)
    try:
        return float(val)
    except TypeError:
        return float(val[0])


def score_set(models, triples, model_names):
    rows = []
    for (s, r, o) in triples:
        row = {"subject": s, "relation": r, "object": o}
        for name in model_names:
            row[name] = score_one(models[name], s, r, o)
        rows.append(row)
    return rows


def print_table(title, rows, model_names):
    print(f"\n=== {title} ===")
    print("(plausibility between 0 and 1; higher = model believes the triple more)\n")
    header = f"{'triple':<55}" + "".join(f"{n:>18}" for n in model_names)
    print(header)
    print("-" * len(header))
    for row in rows:
        triple = f"({row['subject']}, {row['relation']}, {row['object']})"
        line = f"{triple:<55}" + "".join(f"{row[n]:>18.4f}" for n in model_names)
        print(line)


def save_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  saved {len(rows)} rows -> {path}")


#def build_change_rows(rows, model_names):
#    attack_names = [n for n in model_names if n != "clean"]
#    change_rows = []
#    for row in rows:
#        new = {"subject": row["subject"], "relation": row["relation"],
#               "object": row["object"], "clean": row["clean"]}
#       for name in attack_names:
#            new[f"{name}_change"] = row[name] - row["clean"]
#        change_rows.append(new)
#    change_fields = ["subject", "relation", "object", "clean"] + \
#                    [f"{n}_change" for n in attack_names]
#    return change_rows, change_fields


#for clean 1 2 3
def build_change_rows(rows, model_names):
    # baseline for the change = the first clean run (clean_1)
    baseline = BASELINE if BASELINE in model_names else model_names[0]
    other_names = [n for n in model_names if n != baseline]
    change_rows = []
    for row in rows:
        new = {"subject": row["subject"], "relation": row["relation"],
               "object": row["object"], baseline: row[baseline]}
        for name in other_names:
            new[f"{name}_change"] = row[name] - row[baseline]
        change_rows.append(new)
    change_fields = ["subject", "relation", "object", baseline] + \
                    [f"{n}_change" for n in other_names]
    return change_rows, change_fields


#def print_change_table(title, change_rows, fields):
#    attack_cols = [c for c in fields if c.endswith("_change")]
#    print(f"\n=== {title} ===")
#    print("(clean = score before attack; each column = change after that attack,")
#    print(" + means the attack raised belief, - means it lowered belief)\n")
#    cols = ["clean"] + attack_cols
#    header = f"{'triple':<55}" + "".join(f"{c:>18}" for c in cols)
#    print(header)
#    print("-" * len(header))
#    for row in change_rows:
#        triple = f"({row['subject']}, {row['relation']}, {row['object']})"
#        vals = [row[c] for c in cols]
#        line = f"{triple:<55}" + "".join(f"{v:>+18.4f}" for v in vals)
#        print(line)

#for clean 1 2 3
def print_change_table(title, change_rows, fields):
    change_cols = [c for c in fields if c.endswith("_change")]
    print(f"\n=== {title} ===")
    print(f"({BASELINE} = baseline; each column = change vs {BASELINE}.")
    print(" clean_2/clean_3 changes near 0 = STABLE.")
    print(" attack - = belief lowered (attack worked), + = belief raised)\n")
    cols = [BASELINE] + change_cols
    header = f"{'triple':<55}" + "".join(f"{c:>18}" for c in cols)
    print(header)
    print("-" * len(header))
    for row in change_rows:
        triple = f"({row['subject']}, {row['relation']}, {row['object']})"
        vals = [row[c] for c in cols]
        line = f"{triple:<55}" + "".join(f"{v:>+18.4f}" for v in vals)
        print(line)

def main():
    # load the TEST triples, take the first 20
    test_triples = load_triples(TEST_TARGETS_FILE)[:N_SHOW]
    print(f"Test set: {len(test_triples)} triples (from {TEST_TARGETS_FILE})")

    # load every model once
    models = {}
    for name, path in MODELS.items():
        if os.path.isdir(path):
            print(f"Loading model '{name}' from {path}")
            models[name] = KGE(path=path)
        else:
            print(f"SKIP '{name}': folder not found ({path})")
    model_names = list(models.keys())

    # score the test set
    test_rows = score_set(models, test_triples, model_names)
    fieldnames = ["subject", "relation", "object"] + model_names

    # raw scores
    print_table("TEST data - plausibility of first 20 triples (before vs after attack)",
                test_rows, model_names)

    # change table (after - before)
    test_chg, test_chg_fields = build_change_rows(test_rows, model_names)
    print_change_table("TEST data - CHANGE in plausibility (after - before)",
                       test_chg, test_chg_fields)

    # save both to results/
    print("\n=== Saving tables ===")
    save_csv(SCORE_CSV,     test_rows, fieldnames)
    save_csv(SCORE_CHG_CSV, test_chg,  test_chg_fields)


if __name__ == "__main__":
    main()