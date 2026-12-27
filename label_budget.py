import argparse
import json
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


BUDGETS = [20, 40, 80, 120, 160, 200, 300, 400, 600]
SEED_SIZE = 20
BATCH = 20


def build_features(texts, analyzer):
    vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=(1, 4) if analyzer == "char_wb" else (1, 2),
                                 sublinear_tf=True)
    return vectorizer.fit_transform(texts)


def train_and_score(x_pool, y_pool, labeled, x_test, y_test):
    model = LogisticRegression(C=10, max_iter=3000)
    model.fit(x_pool[labeled], y_pool[labeled])
    return model, accuracy_score(y_test, model.predict(x_test))


def run_strategy(x_pool, y_pool, x_test, y_test, strategy, seed):
    rng = np.random.default_rng(seed)
    labeled = list(rng.choice(len(y_pool), size=SEED_SIZE, replace=False))
    curve = {}

    while len(labeled) < max(BUDGETS):
        if len(set(y_pool[labeled])) < 2:
            labeled += list(rng.choice(np.setdiff1d(np.arange(len(y_pool)), labeled), size=BATCH, replace=False))
            continue

        model, accuracy = train_and_score(x_pool, y_pool, labeled, x_test, y_test)
        if len(labeled) in BUDGETS:
            curve[len(labeled)] = accuracy

        unlabeled = np.setdiff1d(np.arange(len(y_pool)), labeled)
        if strategy == "random":
            picked = rng.choice(unlabeled, size=BATCH, replace=False)
        else:
            probabilities = np.sort(model.predict_proba(x_pool[unlabeled]), axis=1)
            margin = probabilities[:, -1] - probabilities[:, -2]
            picked = unlabeled[np.argsort(margin)[:BATCH]]
        labeled += list(picked)

    _, accuracy = train_and_score(x_pool, y_pool, labeled, x_test, y_test)
    curve[len(labeled)] = accuracy
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="examples/names-by-nationality.csv")
    ap.add_argument("--text-col", default="name")
    ap.add_argument("--label-col", default="nationality")
    ap.add_argument("--analyzer", default="char_wb", choices=["char_wb", "word"])
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    warnings.filterwarnings("ignore")

    print("=" * 60)
    print("  How many labels do you need? Random vs active labeling")
    print("=" * 60)

    df = pd.read_csv(args.data).dropna(subset=[args.text_col, args.label_col])
    df[args.text_col] = df[args.text_col].astype(str).str.lower().str.strip()
    df = df.drop_duplicates(subset=[args.text_col, args.label_col]).reset_index(drop=True)

    x = build_features(df[args.text_col], args.analyzer)
    y = df[args.label_col].astype(str).to_numpy()
    pool_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.25, random_state=42, stratify=y)

    full_model = LogisticRegression(C=10, max_iter=3000).fit(x[pool_idx], y[pool_idx])
    full_accuracy = accuracy_score(y[test_idx], full_model.predict(x[test_idx]))

    results = {}
    for strategy in ["random", "active"]:
        runs = [run_strategy(x[pool_idx], y[pool_idx], x[test_idx], y[test_idx], strategy, seed) for seed in range(args.seeds)]
        results[strategy] = {b: float(np.mean([run[b] for run in runs if b in run])) for b in BUDGETS}

    print(f"{'labels':>7}{'random':>10}{'active':>10}")
    for budget in BUDGETS:
        print(f"{budget:>7}{results['random'][budget]:>10.3f}{results['active'][budget]:>10.3f}")
    print(f"All {len(pool_idx)} labels: {full_accuracy:.3f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(BUDGETS, [results["random"][b] for b in BUDGETS], "o-", color="#b9a3e3", label="Random labeling")
    ax.plot(BUDGETS, [results["active"][b] for b in BUDGETS], "o-", color="#6a3fb5", label="Active labeling (margin)")
    ax.axhline(full_accuracy, color="#888888", linestyle="--", linewidth=1, label=f"All {len(pool_idx)} labels")
    ax.set_xlabel("Labeled examples")
    ax.set_ylabel("Test accuracy")
    ax.legend(frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig("assets/label_budget.png", dpi=150)

    json.dump({"budgets": BUDGETS, "results": results, "full_labels": len(pool_idx), "full_accuracy": full_accuracy,
               "seeds": args.seeds, "data": args.data}, open("assets/label_budget.json", "w"), indent=2)
    print("Saved : assets/label_budget.png")


if __name__ == "__main__":
    main()
