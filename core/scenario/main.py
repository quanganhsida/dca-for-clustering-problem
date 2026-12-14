from simulator.env import Environment

from simulator.solver.kmeans.solver import solve_kmeans
from simulator.solver.dca1.solver import solve_dca1
from simulator.solver.dca2.solver import solve_dca2

def main(args):
    env = Environment(args.instance_file)

    print("[INFO] Instance loaded")
    print(f"    name     : {env.name}")
    print(f"    m        : {env.m}")
    print(f"    n        : {env.n}")
    print(f"    k        : {env.k}")
    print(f"    solver   : {args.solver}")

    if args.solver == "kmeans":
        solve_kmeans(env, args.seed)
    elif args.solver == "dca1":
        solve_dca1(env, args.seed, args.epsilon)
    elif args.solver == "dca2":
        solve_dca2(env, args.seed, args.epsilon, args.q)
    else:
        raise ValueError(f"Unknown solver: {args.solver}")
