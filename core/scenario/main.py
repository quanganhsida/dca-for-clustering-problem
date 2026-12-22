import json
from pathlib import Path

from simulator import Environment, solve_adca1, solve_adca2, solve_dca1, solve_dca2, solve_kmeans

def save_solution(result, solution_dir):
    name = result["instance"]
    output_file = Path(solution_dir) / name / f"{name}_{result['solver']}_seed{result['seed']}.json"
    output_file.parent.mkdir(parents=True,exist_ok=True)

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"[OK] Solution saved to: {output_file}")

def main(args):
    env = Environment(args.instance_file)

    print("[INFO] Instance loaded")
    print(f"    name     : {env.name}")
    print(f"    m        : {env.m}")
    print(f"    n        : {env.n}")
    print(f"    k        : {env.k}")
    print(f"    solver   : {args.solver}")

    if args.solver == "kmeans":
        result = solve_kmeans(env, args.seed)
    elif args.solver == "dca1":
        result = solve_dca1(env, args.seed, args.epsilon)
    elif args.solver == "dca2":
        result = solve_dca2(env, args.seed, args.epsilon, args.q)
    elif args.solver == "adca1":
        result = solve_adca1(env, args.seed, args.epsilon, args.q_adca)
    elif args.solver == "adca2":
        result = solve_adca2(env, args.seed, args.epsilon, args.q, args.q_adca)
    else:
        raise ValueError(f"Unknown solver: {args.solver}")

    save_solution(result, args.solution_dir)
