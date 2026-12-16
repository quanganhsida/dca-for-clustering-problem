import json
from pathlib import Path

import numpy as np

from util import get_prepare_args

def save_instance(instance, output_path):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(instance, f, indent=2)

    print(f"[OK] Instance saved to: {output_file}.")

def disjunctive_table(rows, categories):
#     Complete disjunctive table Y = [y_ij] of categorical data.
#     Each categorical variable becomes len(categories) columns 0/1:
#     y_ij = 1 if the value of the variable on row i is the category of column j.
    return np.array([
        [1.0 if value == c else 0.0 for value in row for c in categories]
        for row in rows
    ])

def chi2_transform(Y):
#     y'_ij = y_ij / (y_i+ * sqrt(y_+j)),
#     y_i+ = sum of row i, y_+j = sum of column j.
#     The Euclidean distance between rows of Y' is the Chi-square metric between rows of Y.
#     A column with y_+j = 0 is removed
    Y = Y[:, Y.sum(axis=0) > 0]
    y_i = Y.sum(axis=1, keepdims=True) # y_i+
    y_j = Y.sum(axis=0, keepdims=True) # y_+j
    return Y / (y_i * np.sqrt(y_j))

def prepare_iris(raw_path="../data/raw/iris/bezdekIris.data", output_path="../data/instance/iris.json"):
#     IRIS: m=150, n=4, k=3
#     Each raw line: sepal length, sepal width, petal length, petal width, class name.
    A = []
    labels = []
    class_names = []

    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            *values, name = line.split(",")
            if name not in class_names:
                class_names.append(name)
            A.append([float(v) for v in values])
            labels.append(class_names.index(name))

    instance = {
        "name": "iris",
        "k": len(class_names),
        "A": A,
        "labels": labels,
    }

    print("[INFO] IRIS prepared")
    print(f"    m       : {len(A)}")
    print(f"    n       : {len(A[0])}")
    print(f"    k       : {instance['k']}")
    print(f"    classes : {class_names}")

    save_instance(instance, output_path)

def prepare_vote(raw_path="../data/raw/vote/house-votes-84.data", output_path="../data/instance/vote.json"):
#     m = 435, k = 2.
#     Each raw line: party, vote_1,...,vote_16.
    rows = []
    labels = []
    class_names = []

    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, *votes = line.split(",")
            if name not in class_names:
                class_names.append(name)
            rows.append(votes)
            labels.append(class_names.index(name))

    Y = disjunctive_table(rows, ["y", "n", "?"])
    A = chi2_transform(Y)

    instance = {
        "name": "vote",
        "k": len(class_names),
        "A": A.tolist(),
        "labels": labels,
    }

    print("[INFO] VOTE prepared")
    print(f"    m           : {A.shape[0]}")
    print(f"    variables   : {len(rows[0])}")
    print(f"    n           : {A.shape[1]} (after disjunctive table + Chi-square)")
    print(f"    k           : {instance['k']}")
    print(f"    classes     : {class_names}")

    save_instance(instance, output_path)

def prepare_adn(raw_path="../data/raw/adn/splice.data", output_path="../data/instance/adn.json"):
#     m = 3175, k = 3, n = 240
    rows = []
    labels = []
    class_names = []
    removed = 0

    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, _, sequence = [part.strip() for part in line.split(",")]
            if not set(sequence) <= set("ACGT"):
                removed += 1
                continue
            if name not in class_names:
                class_names.append(name)
            rows.append(list(sequence))
            labels.append(class_names.index(name))
    
    Y = disjunctive_table(rows, ["A", "C", "G", "T"])
    A = chi2_transform(Y)

    instance = {
        "name": "adn",
        "k": len(class_names),
        "A": A.tolist(),
        "labels": labels,
    }

    print("[INFO] ADN prepared")
    print(f"    removed         : {removed} sequences with a character outside A, C, G, T")
    print(f"    m               : {A.shape[0]}")
    print(f"    variables       : {len(rows[0])}")
    print(f"    n               : {A.shape[1]} (after disjunctive table + Chi-square)")
    print(f"    k               : {instance['k']}")
    print(f"    classes         : {class_names}")

    save_instance(instance, output_path)

def main():
    args = get_prepare_args()

    if args.dataset == "iris":
        prepare_iris()
    elif args.dataset == "vote":
        prepare_vote()
    elif args.dataset == "adn":
        prepare_adn()
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

if __name__ == "__main__":
    main()
