import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

class Environment:
    """
    Environment for a clustering instance:
    dataset A = {a1, ..., a^m} in R^n, to be split into k clusters.

    Each instance must contain: name, k, A, labels (real dataset only)
    """

    def __init__(self, instance_path: str):
        self.instance_path = Path(instance_path)
        self.instance = self._load_instance()

        self.name = self.instance["name"]
        self.k = self.instance["k"]
        self.A = np.array(self.instance["A"], dtype=float)
        self.labels = self.instance.get("labels")

        self.m, self.n = self.A.shape

    def _load_instance(self):
        if not self.instance_path.exists():
            raise FileNotFoundError(f"Instance file not found: {self.instance_path}")

        with self.instance_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def sq_distances(self, X):
#         D[i, l] = ||X_l - a_i||^2
#         Distance from each centroid X to all data point a^i
        return ((self.A[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)

    def objective(self, X):
#         F(X) = sum_{i=1,...,m} min{l=1,...,k} ||X_l - a_i||^2
        return self.sq_distances(X).min(axis=1).sum()

    def pmo(self, X):
    #     PMO: percentage of misclassified objects.
    #     (t2) S(a^i) = argmin_l ||X_l - a^i||^2 gives the cluster pi_{S(a^i)} of a^i
    #     N[l, c] = number of points of cluster pi_l whose true class is c
        if self.labels == None:
            return None

        X = np.asarray(X, dtype=float)
        S = self.sq_distances(X).argmin(axis=1)

        n_classes = max(self.labels) + 1
        N = np.zeros((self.k, n_classes), dtype=int)
        for l, c in zip(S, self.labels):
            N[l,c] += 1

        rows, cols = linear_sum_assignment(N, maximize=True)
        well_classified = N[rows, cols].sum()

        return 100 * (self.m - well_classified) / self.m
