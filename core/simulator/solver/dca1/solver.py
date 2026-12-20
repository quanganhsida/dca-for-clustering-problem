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
    pmo = env.pmo(X)  # DEBUG
    print(f"[ITER] p={0:4d}  F={F:.8f}"  # DEBUG
          f"  sizes={np.bincount(env.sq_distances(X).argmin(axis=1), minlength=env.k).tolist()}"  # DEBUG
          f"  PMO={'-' if pmo is None else f'{pmo:.2f}'}")  # DEBUG

    start_time = perf_counter()
    while True:
        X_next = dca_step(env, X)
        F_next = env.objective(X_next)
        p += 1
        history.append(F_next)
        pmo = env.pmo(X_next)  # DEBUG
        print(f"[ITER] p={p:4d}  F={F_next:.8f}"  # DEBUG
              f"  |dF|={abs(F_next - F):.2e} (thr {epsilon * (abs(F) + 1):.2e})"  # DEBUG
              f"  ||dX||={np.linalg.norm(X_next - X):.2e} (thr {epsilon * (np.linalg.norm(X) + 1):.2e})"  # DEBUG
              f"  sizes={np.bincount(env.sq_distances(X_next).argmin(axis=1), minlength=env.k).tolist()}"  # DEBUG
              f"  PMO={'-' if pmo is None else f'{pmo:.2f}'}"  # DEBUG
              f"{'  F INCREASED' if F_next > F + 1e-12 else ''}")  # DEBUG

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
