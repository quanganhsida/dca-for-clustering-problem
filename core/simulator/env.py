import json
from pathlib import Path

import numpy as np

class Environment:
    """
    Environment for a clustering instance:
    dataset A = {a1, ..., a^m} in R^n, to be split into k clusters.
    """

    def __init__(self, instance_path: str):
        self.instance_path = Path(instance_path)
        self.instance = self._load_instance()

        self.name = self.instance["name"]
        self.k = self.instance["k"]
        self.A = np.array(self.instance["A"], dtype=float)
        self._check_instance()

        self.m, self.n = self.A.shape

    def _load_instance(self):
        if not self.instance_path.exists():
            raise FileNotFoundError(f"Instance file not found: {self.instance_path}")

        with self.instance_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _check_instance(self):
        if self.A.ndim != 2 or self.A.shape[0] == 0 or self.A.shape[1] == 0:
            raise ValueError(f"A must be a non-empty m x n matrix, got shape {self.A.shape}.")

        if not 1 <= self.k <= self.A.shape[0]:
            raise ValueError(f"k must satisfy 1 <= k <= m, got k = {self.k}, m = {self.A.shape[0]}.")
