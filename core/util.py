import argparse

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--scenario", type=str, default="main",)
    parser.add_argument("--instance_file", type=str, default="../data/instance/toy.json",)
    parser.add_argument("--solver", type=str, default="kmeans", choices=["kmeans", "adca1", "adca2", "dca1", "dca2"],)
    parser.add_argument("--seed", type=int, default=0,)
    parser.add_argument("--epsilon", type=float, default=1e-6,)
    parser.add_argument("--q", type=int, default=2,)
    parser.add_argument("--q_adca", type=int, default=5,)
    parser.add_argument("--solution_dir", type=str, default="../data/solution",)

    return parser.parse_args()

def get_prepare_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="iris", choices=["iris", "vote", "adn"],)

    return parser.parse_args()

def get_compare_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--instance_dir", type=str, default="../data/instance",)
    parser.add_argument("--datasets", type=str, nargs="+", default=["iris", "vote", "adn"],)
    parser.add_argument("--solution_dir", type=str, default="../data/solution",)
    parser.add_argument("--seed", type=int, default=0,)
    parser.add_argument("--comparison_dir", type=str, default="../data/comparison",)

    return parser.parse_args()

def get_plot_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--instance_file", type=str, default="../data/instance/iris.json",)
    parser.add_argument("--solution_dir", type=str, default="../data/solution",)
    parser.add_argument("--seed", type=int, default=0,)
    parser.add_argument("--plot_type", type=str, default="convergence", choices=["convergence", "clusters"],)
    parser.add_argument("--figure_dir", type=str, default="../data/figure",)

    return parser.parse_args()

def get_plot_table_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--table_csv", type=str, default="../data/comparison/comparison_table.csv",)
    parser.add_argument("--figure_file", type=str, default="../data/figure/comparison_table.pdf",)

    return parser.parse_args()
