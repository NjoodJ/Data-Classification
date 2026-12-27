import argparse

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline


LABEL_FIXES = {
    "positve":  "positive",
    "postive":  "positive",
    "negtive":  "negative",
    "negaitve": "negative",
}


def load_labels(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[["review", "label"]].dropna()
    df["label"] = df["label"].str.strip().str.lower().replace(LABEL_FIXES)
    df["review"] = df["review"].str.replace(r"<[^>]+>", " ", regex=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labeled_data.csv")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    print("=" * 60)
    print("  Classifier on hand-labeled reviews")
    print("=" * 60)

    df = load_labels(args.labels)
    print(f"Labeled reviews: {len(df)}")
    print(df["label"].value_counts().to_string())

    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    models = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "tfidf_logreg": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")),
            ("model", LogisticRegression(C=4, max_iter=2000, class_weight="balanced")),
        ]),
    }

    print("=" * 60)
    for name, model in models.items():
        scores = cross_val_score(model, df["review"], df["label"], cv=cv, scoring="accuracy")
        print(f"{name:<16} accuracy {np.mean(scores):.3f} ± {np.std(scores):.3f}  ({args.folds}-fold CV)")
    print("=" * 60)


if __name__ == "__main__":
    main()
