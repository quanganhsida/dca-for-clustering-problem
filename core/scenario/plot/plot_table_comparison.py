import csv
from pathlib import Path

import matplotlib.pyplot as plt

from util import get_plot_table_args

SOLVERS = ["kmeans", "dca1", "dca2", "adca1", "adca2"]
LABELS = {"kmeans": "K-means", "dca1": "DCA1", "dca2": "DCA2", "adca1": "ADCA1", "adca2": "ADCA2"}

def load_table(table_csv):
    path = Path(table_csv)
    if not path.exists():
        raise FileNotFoundError(f"Table file not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def format_cell(key, value):
    if key == "data":
        return value.upper()
    if key.endswith("_cpu"):
        return f"{float(value):.4f}"
    if key.endswith("_objval"):
        return f"{float(value):.5f}"
    if key.endswith("_pmo"):
        return f"{float(value):.2f}"
    return value

def plot_table(rows, output_path):
#     Table in the style of Table 2 of the paper:
#     Data, m, n, k, then Iter, CPU, Objval, PMO of K-means, DCA1, DCA2, ADCA1, ADCA2.

    plt.rcParams["font.family"] = "STIXGeneral"
    plt.rcParams["mathtext.fontset"] = "stix"

    # (key, header, width in points, alignment)
    data_cols = [("data", "", 62, "left"), ("m", "$m$", 34, "right"), ("n", "$n$", 22, "right"), ("k", "$k$", 22, "right")]
    solver_cols = [("iter", "Iter", 28, "left"), ("cpu", "CPU", 40, "right"), ("objval", "Objval", 52, "left"), ("pmo", "PMO", 30, "right")]
    gap, group_gap, row_h, margin = 8, 16, 14, 6

    # each column: (x_left, width, key, header, alignment, solver group)
    columns = []
    x = margin
    for key, header, w, align in data_cols:
        columns.append((x, w, key, header, align, None))
        x += w + gap
    for solver in SOLVERS:
        x += group_gap - gap
        for key, header, w, align in solver_cols:
            columns.append((x, w, f"{solver}_{key}", header, align, solver))
            x += w + gap
    width = x - gap + margin

    # vertical positions, in points from the top
    y_caption, y_top = 12, 22
    y_group, y_group_rule = y_top + 12, y_top + 16
    y_header, y_header_rule = y_top + 28, y_top + 33
    y_first = y_header_rule + 13
    y_bottom = y_first + row_h * (len(rows) - 1) + 6
    height = y_bottom + margin

    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def put(col, y, text):
        x_left, w, _, _, align, _ = col
        x_text = x_left if align == "left" else x_left + w
        ax.text(x_text, y, text, ha=align, va="baseline", fontsize=9)

    def rule(x0, x1, y, lw):
        ax.plot([x0, x1], [y, y], color="black", linewidth=lw)

#     names = ", ".join(row["data"].upper() for row in rows)
    caption = r"$\bf{Table:}$  The performance of $\bf{DCA1}$, $\bf{DCA2}$, $\bf{ADCA1}$, $\bf{ADCA2}$ and $\bf{K}$-$\bf{means}$"
    ax.text(margin, y_caption, caption, ha="left", va="baseline", fontsize=9)
    rule(margin, width - margin, y_top, 0.8)

    put(columns[0], y_group, "Data")
    for solver in SOLVERS:
        cols = [c for c in columns if c[5] == solver]
        ax.text(cols[0][0], y_group, LABELS[solver], ha="left", va="baseline", fontsize=9)
        rule(cols[0][0], cols[-1][0] + cols[-1][1], y_group_rule, 0.5)

    for col in columns:
        put(col, y_header, col[3])
    rule(margin, width - margin, y_header_rule, 0.5)

    for r, row in enumerate(rows):
        for col in columns:
            put(col, y_first + r * row_h, format_cell(col[2], row[col[2]]))
    rule(margin, width - margin, y_bottom, 0.8)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print(f"[OK] Table figure saved to: {output_file}")

def main():
    args = get_plot_table_args()

    rows = load_table(args.table_csv)
    plot_table(rows, args.figure_file)

if __name__ == "__main__":
    main()
