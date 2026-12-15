import csv
import json
from pathlib import Path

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
#     Data, m, n, k, then Iter, CPU, ObjVal of each solver.
    row = {"data": env.name, "m": env.m, "n": env.n, "k": env.k}
    for solver in SOLVERS:
        sol = solutions[solver]
        row[f"{solver}_iter"] = sol["iter"]
        row[f"{solver}_cpu"] = round(sol["running_time"], 4)
        row[f"{solver}_objval"] = round(sol["objective"], 2)
    return row

def print_table(env, solutions, seed):
    print(f"[TABLE] {env.name} (m = {env.m}, n = {env.n}, k = {env.k}, seed = {seed})")
    print(f"    {'solver':<8}{'Iter':>6}{'CPU (s)':>10}{'ObjVal':>12}")
    for solver in SOLVERS:
        sol = solutions[solver]
        print(f"    {solver:<8}{sol['iter']:>6}{sol['running_time']:>10.4f}{sol['objective']:>12.2f}")

def save_table(row, output_path):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print(f"[OK] Table saved to: {output_file}")

def main():
    args = get_compare_args()
    env = Environment(args.instance_file)

    solutions = {
        solver: load_solution(args.solution_dir, env.name, solver, args.seed)
        for solver in SOLVERS
    }

    print_table(env, solutions, args.seed)

    row = build_row(env, solutions)
    save_table(row, Path(args.comparison_dir) / f"{env.name}_seed{args.seed}_table.csv")

if __name__ == "__main__":
    main()
