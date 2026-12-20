import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from simulator import Environment
from util import get_compare_args

SOLVERS = ["kmeans", "dca1", "dca2"]

def load_solution(solution_dir, name, solver, seed):
    path = Path(solution_dir) / name / f"{name}_{solver}_seed{seed}.json"
    if not path.exists():
        raise FileNotFoundError(f"Solution file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def build_row(env, solutions):
#     Data, m, n, k, then Iter, CPU, ObjVal, PMO of each solver.
    row = {"data": env.name, "m": env.m, "n": env.n, "k": env.k}
    for solver in SOLVERS:
        sol = solutions[solver]
        row[f"{solver}_iter"] = sol["iter"]
        row[f"{solver}_cpu"] = round(sol["running_time"], 4)
        row[f"{solver}_objval"] = round(sol["objective"], 5)
        row[f"{solver}_pmo"] = round(pmo(env, sol["X"]), 2)
    return row

def print_table(env, solutions):
    print(f"[TABLE] {env.name} (m = {env.m}, n = {env.n}, k = {env.k})")
    print(f"    {'solver':<8}{'Iter':>6}{'CPU (s)':>10}{'ObjVal':>14}{'PMO (%)':>10}")
    for solver in SOLVERS:
        sol = solutions[solver]
        print(f"    {solver:<8}{sol['iter']:>6}{sol['running_time']:>10.4f}{sol['objective']:>14.5f}{pmo(env, sol['X']):>10.2f}")

def save_table(rows, output_path):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Table saved to: {output_file}")

def main():
    args = get_compare_args()

    rows = []
    for dataset in args.datasets:
        env = Environment(Path(args.instance_dir) / f"{dataset}.json")

        solutions = {
            solver: load_solution(args.solution_dir, env.name, solver, args.seed)
            for solver in SOLVERS
        }

        print_table(env, solutions)
        rows.append(build_row(env, solutions))

    save_table(rows, Path(args.comparison_dir) / "comparison_table.csv")

if __name__ == "__main__":
    main()
