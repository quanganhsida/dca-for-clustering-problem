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
