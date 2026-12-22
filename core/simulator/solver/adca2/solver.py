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

def kmdca(env, X, q):
#     Procedure KMDCA for t = 0,...,q-1
#     (t1)    one DCA step (3.18)-(3.19), computed by (5.1),
#     (t2)-(t3) one k-means step: assign a^i to pi_S(a^i), X_l := Z_l.
#     Output: X^(q), used as X^(0) of the main ADCA.
    history = []
    for t in range(q):
        X = dca_step(env, X)    #(t1)
        X = kmeans_step(env, X) #(t2)
        history.append(env.objective(X))
    return X, history

def solve_adca2(env, seed, epsilon, q, q_adca):
    # choose random init X and get their obj value
    X = init_X(env, seed)
    history = [env.objective(X)]

#     begin
    start_time = perf_counter()
    X, kmdca_history = kmdca(env, X, q)
    history += kmdca_history

    X_prev = X.copy()
    F = history[-1]
    offset = len(history) - 1 # history[offset + t] = F(X^t)
    t = 1.0
    p = 0
    while True:
#         t_(p+1) = (1 + sqrt(1 + 4 t_p^2)) / 2
        t_next = (1 + np.sqrt(1 + 4 * t**2)) / 2

#         Z^p = X^p + ((t_p - 1) / t_(p+1)) (X^p - X^(p-1))
        Z = X + ((t - 1) / t_next) * (X - X_prev)

#         V^p = Z^p if F(Z^p) <= max_{t=max{0,p-q},...,p} F(X^t) else V^p = X^p
        if env.objective(Z) <= max(history[offset + max(0, p-q_adca): offset + p + 1]):
            V = Z
        else:
            V = X

#         X^(p+1) = DCA step
        X_next = dca_step(env, V)
        F_next = env.objective(X_next)
        p += 1
        history.append(F_next)

        stop = (
                np.linalg.norm(X_next - X) <= epsilon * (np.linalg.norm(X) + 1)
            or abs(F_next - F) <= epsilon * (abs(F) + 1)
        )

        X_prev, X, F, t = X, X_next, F_next, t_next
        if stop:
            break

    running_time = perf_counter() - start_time


    print("[SOLUTION] ADCA2")
    print(f"    q           : {q}")
    print(f"    q_adca      : {q_adca}")
    print(f"    Iter        : {p}")
    print(f"    Objective F : {F}")
    print(f"    Running time: {running_time:.4f} seconds")
    print(f"    X           :\n{X}")

    return {
        "instance": env.name,
        "solver": "adca2",
        "seed": seed,
        "epsilon": epsilon,
        "q": q,
        "q_adca": q_adca,
        "iter": p,
        "objective": float(F),
        "running_time": running_time,
        "history": [float(v) for v in history],
        "X": X.tolist(),
    }
