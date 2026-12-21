from time import perf_counter

import numpy as np

def init_X(env, seed):
#     X^(0): each X_l^(0) is randomly chosen among the points of A.
    rng = np.random.default_rng(seed)
    idx = rng.choice(env.m, size=env.k, replace=False)
    return env.A[idx].copy()

def dca_step(env, X):
#     (5.1) X^(p+1) := X^(p) - (1/m) sum_{i=1,...,m} e_{j{i}}^[k] (X^(p)_{j(i)} - a^i),
#     with j(i) in K_i(X^(p)).
    j = env.sq_distances(X).argmin(axis=1)
    G = np.zeros_like(X)
    np.add.at(G, j, X[j] - env.A) # row j(i) of G accumulates X_{j(i)} - a^i
    return X - G / env.m

def solve_dca1(env, seed, epsilon):
    X = init_X(env, seed)
    F = env.objective(X)
    history = [F]
    p = 0

    start_time = perf_counter()
    while True:
        X_next = dca_step(env, X)
        F_next = env.objective(X_next)
        p += 1
        history.append(F_next)

        stop = (
                np.linalg.norm(X_next - X) <= epsilon * (np.linalg.norm(X) + 1)
            or abs(F_next - F) <= epsilon * (abs(F) + 1)
                )
        X, F = X_next, F_next
        if stop:
            break
    running_time = perf_counter() - start_time

    print("[SOLUTION] DCA1")
    print(f"    Iter               : {p}")
    print(f"    Objective F        : {F}")
    print(f"    Running_time       : {running_time:.4f} seconds")
    print(f"    X                  :\n{X}")

    return {
        "instance": env.name,
        "solver": "dca1",
        "seed": seed,
        "epsilon": epsilon,
        "iter": p,
        "objective": float(F),
        "running_time": running_time,
        "history": [float(v) for v in history],
        "X": X.tolist(),
    }
