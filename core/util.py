import argparse

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--scenario", type=str, default="main",)

    return parser.parse_args()
