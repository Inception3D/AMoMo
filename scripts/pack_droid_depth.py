"""Pack aligned per-sample DROID depth maps (.npy or .png) into verified Parquet shards."""

import argparse
from pathlib import Path

from amomo.preparation import pack_droid_depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--droid-dataset",
        type=Path,
        required=True,
        help="Local amomo-droid directory containing trajectories/*.parquet",
    )
    parser.add_argument(
        "--depth-dir",
        type=Path,
        required=True,
        help="Directory of aligned per-sample depth files (<sample_id>.npy/.png or __-flattened names)",
    )
    parser.add_argument(
        "--depth-unit",
        choices=("mm", "m"),
        default="mm",
        help="Metric unit of the input depth rasters (default: mm)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New output directory where depth/*.parquet and SHA256SUMS will be written",
    )
    args = parser.parse_args()
    count = pack_droid_depth(
        args.droid_dataset,
        args.depth_dir,
        args.output,
        depth_unit=args.depth_unit,
    )
    print(f"Packed {count} DROID depth maps into {args.output / 'depth'}")


if __name__ == "__main__":
    main()
