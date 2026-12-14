import json
from pathlib import Path

def gen_toy_instance(output_path: str = "../data/instance/toy.json"):
    instance = {
        "name": "toy",
        "k": 2,
        "A": [
            [0, 0],
            [2, 0],
            [1, 3],

            [6, 6],
            [8, 6],
            [7, 9],
        ],
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(instance, f, indent=2)

    print(f"[OK] Toy instance saved to: {output_file}")

if __name__ == "__main__":
    gen_toy_instance()
