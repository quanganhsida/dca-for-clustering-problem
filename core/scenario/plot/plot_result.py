import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from simulator import Environment
from util import get_plot_args

SOLVERS = ["kmeans", "dca1", "dca2", "adca1", "adca2"]
LABELS = {"kmeans": "K-means", "dca1": "DCA1", "dca2": "DCA2", "adca1": "ADCA1", "adca2": "ADCA2"}
# ADCA1 (ADCA2) has the color of DCA1 (DCA2) and a dashed line: same start, accelerated steps.
COLORS = {"kmeans": "#257de0", "dca1": "#f47230", "dca2": "#00b894", "adca1": "#f47230", "adca2": "#00b894"}
LINESTYLES = {"kmeans": "-", "dca1": "-", "dca2": "-", "adca1": "--", "adca2": "--"}
MARKERS = {"kmeans": "o", "dca1": "s", "dca2": "^", "adca1": "D", "adca2": "v"}
# (row, column) of each solver in the clusters figure: ADCA1 (ADCA2) below DCA1 (DCA2).
PANELS = {"kmeans": (0, 0), "dca1": (0, 1), "dca2": (0, 2), "adca1": (1, 1), "adca2": (1, 2)}

CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLUSTER_MARKERS = ["o", "s", "^", "D", "v", "P", "h", "*"]

def load_solution(solution_dir, name, solver, seed):
    path = Path(solution_dir) / name / f"{name}_{solver}_seed{seed}.json"
    if not path.exists():
        raise FileNotFoundError(f"Solution file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def save_figure(fig, output_path):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Figure saved to: {output_file}")

def plot_convergence(env, solution_dir, seed, output_path):
    """
    F(X^(p)) along the iterations p of the five solvers, all started from the same X^(0).
    For DCA2 and ADCA2, the first q steps are the rounds of procedure KMDCA.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4))

    kmdca_q = set()
    for solver in SOLVERS:
        sol = load_solution(solution_dir, env.name, solver, seed)
        history = sol["history"]
        ax.plot(range(len(history)), history, color=COLORS[solver], linewidth=2, linestyle=LINESTYLES[solver],
                marker=MARKERS[solver], markersize=5, label=LABELS[solver])

        if solver in ("dca2", "adca2"):
            kmdca_q.add(sol["q"])

    for q in kmdca_q:
        ax.axvline(q, color="#666666", linestyle=":", linewidth=1)
        ax.text(q + 0.3, ax.get_ylim()[1] * 0.95, f"end of KMDCA (q = {q})",
                color="#666666", fontsize=9, va="top")

    ax.set_xlabel("iteration p")
    ax.set_ylabel(r"$F(X^{(p)})$")
    ax.set_title(f"{env.name}: convergence from the same $X^{{(0)}}$ (seed = {seed})")
    ax.grid(color="#dddddd", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)

    save_figure(fig, output_path)

def project_2d(env, X):
    """
    Coordinates for plotting: the data itself if n = 2,
    otherwise the projection on the first two principal components of A.
    """
    if env.n == 2:
        return env.A, X, ("$x_1$", "$x_2$")

    mean = env.A.mean(axis=0)
    _, _, Vt = np.linalg.svd(env.A - mean, full_matrices=False)
    W = Vt[:2].T
    return (env.A - mean) @ W, (X - mean) @ W, ("PC 1", "PC 2")

def plot_clusters(env, solution_dir, seed, output_path):
    """
    One panel per solver: each point a^i colored by its cluster S(a^i),
    final centroids X_l marked by a large cross.
    Top row: K-means, DCA1, DCA2. Bottom row: ADCA1 below DCA1, ADCA2 below DCA2.
    """
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.4), sharex=True, sharey=True)

    for solver in SOLVERS:
        ax = axes[PANELS[solver]]
        sol = load_solution(solution_dir, env.name, solver, seed)
        X = np.array(sol["X"])
        S = env.sq_distances(X).argmin(axis=1)
        A2, X2, axis_labels = project_2d(env, X)

        order = np.argsort(X2[:, 0])
        for c, l in enumerate(order):
            ax.scatter(A2[S == l, 0], A2[S == l, 1], s=28, color=CLUSTER_COLORS[c], marker=CLUSTER_MARKERS[c],
                       edgecolors="white", linewidths=0.5, label=f"Cluster {c + 1}")
        for c, l in enumerate(order):
            ax.scatter(X2[l, 0], X2[l, 1], s=170, color=CLUSTER_COLORS[c], marker="X",
                       edgecolors="#191919", linewidths=1.2, label="Centroid" if c == 0 else None)

        ax.set_title(f"{LABELS[solver]}  (F = {sol['objective']:.5f})")
        ax.set_xlabel(axis_labels[0])
        ax.set_ylabel(axis_labels[1])
        ax.tick_params(labelbottom=True, labelleft=True) # shared axes would hide them
        ax.grid(color="#dddddd", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)

#     The empty bottom-left panel holds the legend.
    handles, labels = axes[PANELS["kmeans"]].get_legend_handles_labels()
    axes[1, 0].axis("off")
    axes[1, 0].legend(handles, labels, loc="center", frameon=False)
    fig.suptitle(f"{env.name}: final clusters and centroids (seed = {seed})")
    fig.tight_layout()

    save_figure(fig, output_path)

def main():
    args = get_plot_args()
    env = Environment(args.instance_file)

    if args.plot_type == "convergence":
        output_path = Path(args.figure_dir) / env.name / f"{env.name}_convergence.pdf"
        plot_convergence(env, args.solution_dir, args.seed, output_path)
    elif args.plot_type == "clusters":
        output_path = Path(args.figure_dir) / env.name / f"{env.name}_clusters.pdf"
        plot_clusters(env, args.solution_dir, args.seed, output_path)
    else:
        raise ValueError(f"Unknown plot type: {args.plot_type}")

if __name__ == "__main__":
    main()
