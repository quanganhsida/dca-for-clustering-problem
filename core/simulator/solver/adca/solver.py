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

def solve_adca(env, seed, epsilon, q):
#     y^k in dH(v^k)
#     x^(k+1) = argmin G(x) - <y^k, x>
    X = init_X(env, seed)
    X_prev = X.copy()
    F = env.objective(X)
    history = [F]
    t = 1
    p = 0

    start_time = perf_counter()
    while True:
        t(p+1) = (1 + sqrt(1 + 4 t))
