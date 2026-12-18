"""Convert AFUN and AMoMo robot datasets to an RGB-D training/evaluation population."""

import argparse
import json
from pathlib import Path

from amomo.preparation import plan_population, prepare_population


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        nargs="+",
        default=(),
        help="Local AMoMo robot Parquet dataset directories (amomo-molmospaces, amomo-interndata-m1, amomo-droid)",
    )
    parser.add_argument(
        "--afun",
        type=Path,
        help="Extracted yeszhong/AFUN training directory (44,749 samples)",
    )
    parser.add_argument(
        "--afun-eval",
        type=Path,
        help="Extracted yeszhong/AFUN_eval directory (afun_test, scenefun3d_test, robomind2_test)",
    )
    parser.add_argument(
        "--droid-depth",
        type=Path,
        help="Directory of DROID depth Parquet shards or per-sample aligned .npy/.png depth maps",
    )
    parser.add_argument(
        "--droid-depth-unit",
        choices=("mm", "m"),
        default="mm",
        help="Unit for raw per-sample DROID depth files when --droid-depth is not Parquet shards (default: mm)",
    )
    parser.add_argument(
        "--splits",
        choices=("all", "train", "eval"),
        default="all",
        help="Which splits to include from the supplied sources (default: all)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New population directory (required unless --dry-run is set)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect manifests/shards and print planned sample counts without writing files",
    )
    args = parser.parse_args()
    if not (args.dataset or args.afun or args.afun_eval):
        parser.error("Supply at least one of --dataset, --afun, or --afun-eval")
    splits = ("train", "eval") if args.splits == "all" else (args.splits,)
    if args.dry_run:
        plan = plan_population(
            args.dataset,
            afun=args.afun,
            afun_eval=args.afun_eval,
            droid_depth=args.droid_depth,
            splits=splits,
        )
        print(json.dumps(plan, indent=2))
        return
    if args.output is None:
        parser.error("--output is required when not running with --dry-run")
    prepare_population(
        args.dataset,
        args.output,
        args.droid_depth,
        afun=args.afun,
        afun_eval=args.afun_eval,
        splits=splits,
        droid_depth_unit=args.droid_depth_unit,
    )


if __name__ == "__main__":
    main()
