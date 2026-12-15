import json
from pathlib import Path

from util import get_prepare_args

def save_instance(instance, output_path):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(instance, f, indent=2)

    print(f"[OK] Instance saved to: {output_file}.")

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

def main():
    args = get_prepare_args()

    if args.dataset == "iris":
        prepare_iris()
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

if __name__ == "__main__":
    main()
