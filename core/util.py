import argparse

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--scenario", type=str, default="main")
    parser.add_argument("--instance_file", type=str, default="data/instance/irisss.json")
    parser.add_argument("--solver", type=str, default="dca2")

    return parser.parse_args()
