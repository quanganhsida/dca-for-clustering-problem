from time import perf_counter

import numpy as np

def init_X(env, seed):
#     X^(0): each X_l^(0) is randomly chosen among the points of A.
    rng = np.random.default_rng(seed)
    idx = rng.choice(env.m, size=env.k, replace=False)
    return env.A[idx].copy()

def kmeans_step(env, X):
#     (t2) S(a^i) := argmin_l ||X_l - a^i||^2, assign a^i to pi_S(a^i).
#     (t3) X_l := Z_l, the centroid of pi_l.
    S = env.sq_distances(X).argmin(axis=1)
    Z = X.copy()
    for l in range(env.k):
        pi_l = env.A[S == l] # Assign a^i to pi_S(a^i)
        if len(pi_l) > 0:
            Z[l] = pi_l.mean(axis=0)
    return Z

def solve_kmeans(env,seed):
    X = init_X(env, seed)
    history = [env.objective(X)]
    n_iter = 0
    S_prev = env.sq_distances(X).argmin(axis=1) # DEBUG
    pmo = env.pmo(X) # DEBUG
    print(
        f"[ITER] p={0:4d} F={history[0]: .8f}" #DEBUG
        f"  sizes={np.bincount(S_prev, minlength=env.k).tolist()}" #DEBUG
        f"  PMO={'-' if pmo is None else f'{pmo:.2f}'}" #DEBUG
    )

    start_time = perf_counter()
    while True:
        Z = kmeans_step(env, X)
        n_iter += 1
        history.append(env.objective(Z))
        S = env.sq_distances(Z).argmin(axis=1) #DEBUG
        pmo = env.pmo(Z) #DEBUG
        print(f"[ITER] p={n_iter:4d}  F={history[-1]:.8f}  moved={int((S != S_prev).sum())}"  # DEBUG
              f"  sizes={np.bincount(S, minlength=env.k).tolist()}"  # DEBUG
              f"  PMO={'-' if pmo is None else f'{pmo:.2f}'}"  # DEBUG
              f"{'  F INCREASED' if history[-1] > history[-2] + 1e-12 else ''}")  # DEBUG
        S_prev = S  # DEBUG
        if np.array_equal(Z, X):
            break
        X = Z
    running_time = perf_counter() - start_time

    print("[SOLUTION] K-means")
    print(f"    Iter         : {n_iter}")
    print(f"    objective F  : {env.objective(X)}")
    print(f"    running_time : {running_time:.4f} seconds")
    print(f"    X            :\n{X}")

    return {
        "instance": env.name,
        "solver": "kmeans",
        "seed": seed,
        "iter": n_iter,
        "objective": float(history[-1]),
        "running_time": running_time,
        "history": [float(F) for F in history],
        "X": X.tolist(),
    }
