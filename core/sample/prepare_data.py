import json
from pathlib import Path

from util import get_prepare_args

def save_instance(instance, output_path):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(instance, f, indent=2)

    print(f"[OK] Instance saved to: {output_file}.")
