"""Score an AMoMo checkpoint in both contact modes on the evaluation benchmarks."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F

from amomo.backbone import sample_future_noise
from amomo.checkpoints import default_model_root, file_sha256, json_sha256
from amomo.data import CachedPopulation, verify
from amomo.inference import add_checkpoint_arguments, predict, prediction_model
from amomo.inputs import ObservationEncoder, read_observation
from amomo.preparation import afun_eval_samples, dataset_samples

AFUN = ("eval_afun_test", "eval_scenefun3d_test", "eval_robomind2_test")
ROBOT = ("eval_droid_grasp_test", "eval_molmospaces_test", "eval_interndata_m1_test")
METRICS = ("ADE_a", "FDE_a", "ADE_r", "FDE_r")
OBSERVATION = (
    "latent",
    "text",
    "attention",
    "rgb",
    "geometry",
    "intrinsics",
    "t0_input",
)
LIBERO_MANIFESTS = {
    "397495a7f449f2351220fc62f9ff7f321daa1ad0395024e0942e76cf45343397",
    "dd1096829e5403543050a6dd7c88dd94c3e1a9f22e3e2d3a41c9e6d402061a1a",
}
LIBERO_CANONICAL_SHA256 = (
    "f01b54ff8bb2798fd518cf8bfb21a7e0cd5c766be59d7d511f82186a1c6d0c13"
)


def errors_cm(predicted, target):
    p, g = (np.asarray(v, dtype=np.float64) for v in (predicted, target))
    if any(v.shape != (16, 3) or not np.isfinite(v).all() for v in (p, g)):
        raise ValueError("Expected 16 finite XYZ points in metres per trajectory")
    absolute = np.linalg.norm(p - g, axis=-1)
    relative = np.linalg.norm((p - p[:1]) - (g - g[:1]), axis=-1)
    return 100 * np.array(
        [absolute.mean(), absolute[-1], relative.mean(), relative[-1]]
    )


def cached_rows(population, cache, relocate, accept):
    ds = CachedPopulation(population, cache, training=False, relocate=relocate)
    for idx, meta in enumerate(ds.items):
        if not accept(meta["split"]):
            continue
        item = ds[idx]
        query = item["uv"][0]
        present = torch.isfinite(query).all() and ((query >= 0) & (query < 1)).all()
        yield (
            item["split"],
            item["sample_id"],
            {k: item[k] for k in OBSERVATION},
            item["xyz"],
            query.tolist() if present else None,
        )


def direct_afun_eval_rows(afun_eval_root, get_encoder, accept):
    encoder = None
    for row, xyz50, k in afun_eval_samples(afun_eval_root):
        if not accept(row["split"]):
            continue
        if encoder is None:
            encoder = get_encoder()
        xyz = F.interpolate(
            xyz50.float().T[None],
            size=16,
            mode="linear",
            align_corners=True,
        )[0].T
        uv = xyz[:, :2] / xyz[:, 2:] * k[:2] + k[2:]
        query = uv[0]
        present = torch.isfinite(query).all() and ((query >= 0) & (query < 1)).all()
        rgb, item = read_observation(
            row["rgb_path"],
            row["depth_path"],
            row["depth_unit"],
            k,
            native_hw=row["native_hw"],
        )
        item.update(encoder.encode(rgb, row["prompt"]))
        yield (
            row["split"],
            row["sample_id"],
            item,
            xyz,
            query.tolist() if present else None,
        )


def direct_robot_eval_rows(datasets, droid_depth, droid_depth_unit, get_encoder, accept):
    encoder = None
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        for dataset in datasets:
            for _, split_name, trajectory, color, depth in dataset_samples(
                Path(dataset),
                Path(droid_depth) if droid_depth is not None else None,
                splits=("eval",),
                droid_depth_unit=droid_depth_unit,
            ):
                if not accept(split_name):
                    continue
                if encoder is None:
                    encoder = get_encoder()
                rgb_blob = color["image"]["bytes"]
                depth_blob = depth["depth_bytes"]
                if hashlib.sha256(rgb_blob).hexdigest() != color["sha256"]:
                    raise ValueError(
                        f"RGB checksum mismatch for {trajectory['sample_id']}"
                    )
                if hashlib.sha256(depth_blob).hexdigest() != depth["sha256"]:
                    raise ValueError(
                        f"Depth checksum mismatch for {trajectory['sample_id']}"
                    )
                rgb_suffix = (
                    Path(color["image"].get("path") or "").suffix.lower() or ".png"
                )
                rgb_file = scratch / f"obs{rgb_suffix}"
                depth_file = scratch / f"depth.{depth['format']}"
                rgb_file.write_bytes(rgb_blob)
                depth_file.write_bytes(depth_blob)

                xyz50 = torch.tensor(
                    trajectory["trajectory50_camera_m"], dtype=torch.float32
                )
                k = torch.tensor(
                    trajectory["intrinsics_normalized"], dtype=torch.float32
                )
                xyz = F.interpolate(
                    xyz50.float().T[None],
                    size=16,
                    mode="linear",
                    align_corners=True,
                )[0].T
                uv = xyz[:, :2] / xyz[:, 2:] * k[:2] + k[2:]
                query = uv[0]
                present = (
                    torch.isfinite(query).all()
                    and ((query >= 0) & (query < 1)).all()
                )
                rgb, item = read_observation(
                    rgb_file,
                    depth_file,
                    depth["unit"],
                    k,
                    native_hw=[trajectory["height"], trajectory["width"]],
                )
                item.update(encoder.encode(rgb, trajectory["instruction"]))
                yield (
                    split_name,
                    trajectory["sample_id"],
                    item,
                    xyz,
                    query.tolist() if present else None,
                )


def _validate_libero_manifest(path):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    if file_sha256(path) in LIBERO_MANIFESTS:
        return rows
    canonical = [
        {
            "id": r["id"],
            "instruction": r["instruction"],
            "depth_unit": r["depth_unit"],
            "intrinsics": r["intrinsics"],
            "gt16": r["gt16"],
            "gt_contact_uv": r["gt_contact_uv"],
            "input_sha256": r["input_sha256"],
        }
        for r in rows
    ]
    if json_sha256(canonical) != LIBERO_CANONICAL_SHA256:
        raise ValueError(
            "Expected the frozen 800-row initial-observation LIBERO manifest"
        )
    return rows


def libero_rows(path, get_encoder, relocate, accept):
    rows = _validate_libero_manifest(path)
    encoder = None
    base_dir = path.parent
    for row in rows:
        if not accept("LIBERO"):
            continue
        if encoder is None:
            encoder = get_encoder()
        paths = {}
        for key in ("rgb", "depth"):
            source = Path(row[key + "_path"])
            if relocate and source.is_relative_to(relocate[0]):
                source = Path(relocate[1]) / source.relative_to(relocate[0])
            elif not source.is_absolute():
                source = base_dir / source
            verify(source, row["input_sha256"][key])
            paths[key] = source
        rgb, item = read_observation(
            paths["rgb"], paths["depth"], row["depth_unit"], row["intrinsics"]
        )
        item.update(encoder.encode(rgb, row["instruction"]))
        yield "LIBERO", row["id"], item, row["gt16"], row["gt_contact_uv"]


def summarize(splits):
    means = {name: np.mean(values, axis=0) for name, values in splits.items()}
    groups = {
        "AFUN-eval": AFUN,
        "Robot test sets": ROBOT,
        "All": (*AFUN, *ROBOT, "LIBERO"),
    }
    output = {
        name: dict(n=len(splits[name]), **dict(zip(METRICS, v.tolist(), strict=True)))
        for name, v in means.items()
    }
    for name, sets in groups.items():
        if all(s in means for s in sets):
            average = np.mean([means[s] for s in sets], axis=0)
            output[name] = dict(zip(METRICS, average.tolist(), strict=True))
    return output


def format_report_table(report):
    lines = []
    for mode, label in (("none", "Without contact"), ("gt_contact", "With GT contact")):
        if mode not in report:
            continue
        lines.append(f"\n[{label}]")
        lines.append(
            f"{'Split / Group':<26s} {'N':>6s} {'ADE_a':>8s} {'FDE_a':>8s} {'ADE_r':>8s} {'FDE_r':>8s}"
        )
        lines.append("-" * 70)
        for split_name, entry in report[mode].items():
            n_str = str(entry["n"]) if "n" in entry else "avg"
            lines.append(
                f"{split_name:<26s} {n_str:>6s} "
                f"{entry['ADE_a']:>8.2f} {entry['FDE_a']:>8.2f} "
                f"{entry['ADE_r']:>8.2f} {entry['FDE_r']:>8.2f}"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=default_model_root(),
        help="Local Wan2.2-TI2V-5B-Diffusers directory (defaults to $WAN_ROOT or ckpt/Wan2.2-TI2V-5B-Diffusers)",
    )
    add_checkpoint_arguments(parser)
    parser.add_argument("--population", type=Path)
    parser.add_argument("--input-cache", type=Path)
    parser.add_argument(
        "--afun-eval",
        type=Path,
        help="Extracted yeszhong/AFUN_eval directory for direct evaluation",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        nargs="+",
        default=(),
        help="Local AMoMo robot dataset directories (evaluates test-*.parquet splits directly)",
    )
    parser.add_argument(
        "--droid-depth",
        type=Path,
        help="Aligned DROID depth Parquet shards or per-sample depth files when evaluating amomo-droid",
    )
    parser.add_argument(
        "--droid-depth-unit",
        choices=("mm", "m"),
        default="mm",
    )
    parser.add_argument("--libero-rows", type=Path)
    parser.add_argument(
        "--relocate", nargs=2, metavar=("ORIGINAL_PREFIX", "LOCAL_PREFIX")
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        help="Optional subset of split names to score (e.g. eval_afun_test LIBERO)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional per-split sample limit for quick smoke checks",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for per-sample future noise draws (default: 42)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for predictions.jsonl and metrics_cm.json",
    )
    parser.add_argument("--cpu-offload", action="store_true")
    args = parser.parse_args()
    if bool(args.population) != bool(args.input_cache) or not (
        args.population or args.afun_eval or args.dataset or args.libero_rows
    ):
        parser.error(
            "Supply (--population and --input-cache), --afun-eval, --dataset, and/or --libero-rows"
        )
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    shared_encoder = None

    def get_encoder():
        nonlocal shared_encoder
        if shared_encoder is None:
            shared_encoder = ObservationEncoder(
                args.model_root, "cuda", cpu_offload=args.cpu_offload
            )
        return shared_encoder

    selected_splits = set(args.splits) if args.splits else None
    per_split_counts = defaultdict(int)

    def accept(split):
        if selected_splits is not None and split not in selected_splits:
            return False
        if args.limit is not None and per_split_counts[split] >= args.limit:
            return False
        return True

    sources = []
    if args.population:
        sources.append(
            cached_rows(args.population, args.input_cache, args.relocate, accept)
        )
    if args.afun_eval:
        sources.append(direct_afun_eval_rows(args.afun_eval, get_encoder, accept))
    if args.dataset:
        sources.append(
            direct_robot_eval_rows(
                args.dataset,
                args.droid_depth,
                args.droid_depth_unit,
                get_encoder,
                accept,
            )
        )
    if args.libero_rows:
        sources.append(
            libero_rows(args.libero_rows, get_encoder, args.relocate, accept)
        )

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    model = prediction_model(args)
    args.output.mkdir(parents=True, exist_ok=False)
    scores = {mode: defaultdict(list) for mode in ("none", "gt_contact")}
    seen = set()

    with (args.output / "predictions.jsonl").open("x") as stream:
        for rows in sources:
            for split, sample_id, item, gt, contact in rows:
                if (split, sample_id) in seen:
                    raise ValueError(
                        f"Duplicate evaluation sample: {split}/{sample_id}"
                    )
                seen.add((split, sample_id))
                per_split_counts[split] += 1
                # Compare contact modes with the same deterministic draw for this observation.
                noise = sample_future_noise(
                    item["latent"], seed=args.seed, sample_id=sample_id
                )
                item = dict(item, future_noise=noise)
                for mode, uv in (("none", None), ("gt_contact", contact)):
                    result = predict(model, item, sample_id=sample_id, contact_uv=uv)
                    scores[mode][split].append(errors_cm(result["xyz_camera_m"], gt))
                    stream.write(
                        json.dumps(
                            dict(result, split=split, mode=mode, contact_uv=uv),
                            allow_nan=False,
                        )
                        + "\n"
                    )
    if not seen:
        raise ValueError("No evaluation samples matched the requested splits")
    report = {mode: summarize(splits) for mode, splits in scores.items()}
    if args.limit is not None or selected_splits is not None:
        report["meta"] = dict(
            partial=True,
            seed=args.seed,
            limit=args.limit,
            splits=sorted(selected_splits) if selected_splits else None,
        )
    (args.output / "metrics_cm.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(format_report_table(report), flush=True)


if __name__ == "__main__":
    main()
