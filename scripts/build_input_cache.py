"""Encode training observations with the Wan VAE and text encoder."""

import argparse
from pathlib import Path

import torch

from amomo.checkpoints import default_model_root
from amomo.preparation import build_input_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", required=True, type=Path)
    parser.add_argument("--model-root", default=default_model_root(), type=Path)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Cache directory, also used for resuming",
    )
    parser.add_argument(
        "--relocate",
        nargs=2,
        metavar=("ORIGINAL_PREFIX", "LOCAL_PREFIX"),
        help="Map absolute observation paths in an existing population",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    build_input_cache(args.population, args.model_root, args.output, args.relocate)


if __name__ == "__main__":
    main()
