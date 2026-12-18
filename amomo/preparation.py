"""Prepare AFUN and robot trajectory populations and encode their RGB-D observations."""

import hashlib
import io
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from .checkpoints import PAPER, file_sha256
from .data import CACHE_SCHEMA, POPULATION_SCHEMA, TARGET_ID, load_population, verify
from .inputs import ObservationEncoder, read_observation

AFUN_EVAL_SUBSETS = ("afun_test", "scenefun3d_test", "robomind2_test")


def resample50(curve):
    """Linearly resample a 3D camera-frame trajectory to 50 waypoints over normalized index."""
    points = np.asarray(curve, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) == 0
        or not np.isfinite(points).all()
    ):
        raise ValueError("Trajectory must be a non-empty finite [N, 3] array")
    grid = np.linspace(0.0, 1.0, len(points))
    target = np.linspace(0.0, 1.0, 50)
    resampled = np.column_stack([np.interp(target, grid, points[:, d]) for d in range(3)])
    if (resampled[:, 2] <= 0).any():
        raise ValueError("Trajectory contains points at or behind the camera (z <= 0)")
    return torch.from_numpy(resampled.astype(np.float32))


def parse_afun_folder(folder, instruction):
    """Read native image dimensions, normalized intrinsics, and 50-point target from an AFUN sample folder."""
    rgb_path = folder / "obs_frame.png"
    depth_path = folder / "obs_frame_depth.npy"
    traj_path = folder / "trajectory.json"
    for required in (rgb_path, depth_path, traj_path):
        if not required.is_file():
            raise FileNotFoundError(required)
    with Image.open(rgb_path) as image:
        width, height = image.size
    payload = json.loads(traj_path.read_text())
    cam_k = payload["camera_info"]["intrinsics"]
    intrinsics = torch.tensor(
        [
            cam_k["fx"] / width,
            cam_k["fy"] / height,
            cam_k["cx"] / width,
            cam_k["cy"] / height,
        ],
        dtype=torch.float32,
    )
    if not torch.isfinite(intrinsics).all() or (intrinsics[:2] <= 0).any():
        raise ValueError(f"Invalid camera intrinsics in {traj_path}")
    if "trajectories" in payload:
        candidates = [
            m
            for m in payload["trajectories"]
            if m.get("interval_language") == instruction
        ]
        if not candidates:
            raise ValueError(f"Unmatched instruction in {traj_path}: {instruction!r}")
        motion = candidates[0]
    else:
        motion = payload
    xyz = resample50([p["position_3d"] for p in motion["trajectory_3d"]])
    return [height, width], intrinsics, xyz, rgb_path, depth_path


def afun_train_samples(afun_root):
    manifest_path = Path(afun_root) / "manifest.json"
    entries = json.loads(manifest_path.read_text())["samples"]
    for entry in entries:
        folder = Path(afun_root) / entry["path"]
        prompt = entry["language"]
        native_hw, k, xyz, rgb_path, depth_path = parse_afun_folder(folder, prompt)
        row = dict(
            sample_id=f"afun/{entry['path']}",
            dataset=entry["dataset"],
            split="train",
            prompt=prompt,
            native_hw=native_hw,
            rgb_path=str(rgb_path.resolve()),
            rgb_sha256=file_sha256(rgb_path),
            depth_path=str(depth_path.resolve()),
            depth_unit="mm",
        )
        yield row, xyz, k


def afun_eval_samples(afun_eval_root):
    root = Path(afun_eval_root)
    for subset in AFUN_EVAL_SUBSETS:
        manifest_path = root / subset / "manifest.json"
        entries = json.loads(manifest_path.read_text())["samples"]
        for entry in entries:
            folder = root / subset / entry["path"]
            prompt = entry["language"]
            native_hw, k, xyz, rgb_path, depth_path = parse_afun_folder(folder, prompt)
            row = dict(
                sample_id=f"afun_eval/{subset}/{entry['path']}",
                dataset=entry["dataset"],
                split=f"eval_{subset}",
                prompt=prompt,
                native_hw=native_hw,
                rgb_path=str(rgb_path.resolve()),
                rgb_sha256=file_sha256(rgb_path),
                depth_path=str(depth_path.resolve()),
                depth_unit="mm",
            )
            yield row, xyz, k


def parquet_rows(directory, prefix="train"):
    import pyarrow.parquet as pq

    pattern = f"{prefix}-*.parquet"
    shards = sorted(directory.glob(pattern))
    if not shards:
        raise ValueError(f"No {pattern} shards in {directory}")
    sums = directory.parent / "SHA256SUMS"
    digests = {}
    if sums.exists():
        for line in sums.read_text().splitlines():
            hexdigest, name = line.split(maxsplit=1)
            name = Path(name)
            if name.parent == Path(directory.name) and name.match(pattern):
                digests[name.name] = hexdigest
    if digests and set(digests) != {shard.name for shard in shards}:
        raise ValueError(f"{prefix} shards differ from {sums} in {directory}")
    for shard in shards:
        if digests:
            verify(shard, digests[shard.name])
        for batch in pq.ParquetFile(shard).iter_batches(
            batch_size=8, use_threads=False
        ):
            yield from batch.to_pylist()


def _resolve_droid_depth_file(depth_root, sample_id):
    rel = Path(sample_id)
    without_source = Path(*rel.parts[1:]) if len(rel.parts) > 1 else rel
    flat_full = sample_id.replace("/", "__")
    flat_short = str(without_source).replace("/", "__")
    for stem in (rel, without_source, Path(flat_full), Path(flat_short)):
        for suffix in (".npy", ".png"):
            candidate = depth_root / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"Missing DROID depth file for {sample_id} under {depth_root}"
    )


def _raw_droid_depth_rows(trajectories_dir, prefix, depth_root, depth_unit):
    for trajectory in parquet_rows(trajectories_dir, prefix=prefix):
        sid = trajectory["sample_id"]
        path = _resolve_droid_depth_file(depth_root, sid)
        blob = path.read_bytes()
        suffix = path.suffix.lower().lstrip(".")
        if suffix == "npy":
            arr = np.load(io.BytesIO(blob), allow_pickle=False)
        else:
            with Image.open(io.BytesIO(blob)) as image:
                arr = np.asarray(image)
        expected_hw = (trajectory["height"], trajectory["width"])
        if arr.shape != expected_hw or not np.any(np.isfinite(arr) & (arr > 0)):
            raise ValueError(
                f"Invalid DROID depth raster {path} (expected {expected_hw} with valid positive pixels)"
            )
        yield dict(
            sample_id=sid,
            depth_bytes=blob,
            format=suffix,
            dtype=str(arr.dtype),
            unit=depth_unit,
            sha256=hashlib.sha256(blob).hexdigest(),
        )


def _resolve_parquet_depth_dir(droid_depth, prefix):
    if droid_depth is None:
        return None
    for candidate in (droid_depth, droid_depth / "depth"):
        if candidate.is_dir() and any(candidate.glob(f"{prefix}-*.parquet")):
            return candidate
    return None


def store_media(path, blob, digest):
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Encoded media checksum differs for {path.name}")
    path.write_bytes(blob)


def dataset_samples(
    dataset, droid_depth, *, splits=("train", "eval"), droid_depth_unit="mm"
):
    provenance = json.loads((dataset / "provenance.json").read_text())
    source = provenance["source"]
    available = []
    if "train" in splits and any((dataset / "trajectories").glob("train-*.parquet")):
        available.append(("train", "train", provenance.get("unique_samples")))
    if "eval" in splits and any((dataset / "trajectories").glob("test-*.parquet")):
        available.append(
            ("test", f"eval_{source}_test", provenance.get("eval_samples"))
        )
    if not available:
        raise ValueError(
            f"No matching Parquet shards for splits={splits} in {dataset / 'trajectories'}"
        )

    for prefix, split_name, expected_count in available:
        depth_iter = None
        if source == "droid_grasp":
            parquet_dir = _resolve_parquet_depth_dir(droid_depth, prefix)
            if parquet_dir is None and any(
                (dataset / "depth").glob(f"{prefix}-*.parquet")
            ):
                parquet_dir = dataset / "depth"
            if parquet_dir is not None:
                depth_iter = parquet_rows(parquet_dir, prefix=prefix)
            elif droid_depth is not None and droid_depth.is_dir():
                depth_iter = _raw_droid_depth_rows(
                    dataset / "trajectories", prefix, droid_depth, droid_depth_unit
                )
            else:
                raise ValueError(
                    "DROID needs aligned depth shards or depth files. Supply their directory with --droid-depth."
                )
        else:
            depth_iter = parquet_rows(dataset / "depth", prefix=prefix)

        tables = [
            parquet_rows(dataset / "trajectories", prefix=prefix),
            parquet_rows(dataset / "rgb", prefix=prefix),
            depth_iter,
        ]
        count = 0
        for trajectory, color, depth in zip(*tables, strict=True):
            sid = trajectory["sample_id"]
            if (
                sid != color["sample_id"]
                or sid != depth["sample_id"]
                or not sid.startswith(source + "/")
            ):
                raise ValueError(f"Unmatched sample ID in {dataset}: {sid}")
            count += 1
            yield source, split_name, trajectory, color, depth
        if expected_count is not None and count != expected_count:
            raise ValueError(
                f"{split_name} row count ({count}) differs from {dataset}/provenance.json ({expected_count})"
            )


def store_sample(root, index, source, split_name, trajectory, color, depth):
    sid = trajectory["sample_id"]
    points = torch.tensor(trajectory["trajectory50_camera_m"], dtype=torch.float32)
    k = torch.tensor(trajectory["intrinsics_normalized"], dtype=torch.float32)
    if (
        points.shape != (50, 3)
        or not torch.isfinite(points).all()
        or (points[:, 2] <= 0).any()
    ):
        raise ValueError(f"Invalid camera-frame trajectory for {sid}")
    if k.shape != (4,) or not torch.isfinite(k).all() or (k[:2] <= 0).any():
        raise ValueError(f"Invalid normalized camera intrinsics for {sid}")
    if depth["format"] not in {"png", "npy"} or depth["unit"] not in {
        "mm",
        "m",
    }:
        raise ValueError(f"Invalid depth format or unit for {sid}")
    folder = Path("observations") / f"{index // 256:05d}"
    (root / folder).mkdir(exist_ok=True, parents=True)
    rgb_suffix = Path(color["image"].get("path") or "").suffix.lower()
    if rgb_suffix not in {".jpg", ".jpeg", ".png"}:
        rgb_suffix = ".rgb"
    rgb_path = folder / f"{index:06d}-rgb{rgb_suffix}"
    depth_path = folder / f"{index:06d}.{depth['format']}"
    store_media(root / rgb_path, color["image"]["bytes"], color["sha256"])
    store_media(root / depth_path, depth["depth_bytes"], depth["sha256"])
    row = dict(
        sample_id=sid,
        dataset=source,
        split=split_name,
        prompt=trajectory["instruction"],
        native_hw=[trajectory["height"], trajectory["width"]],
        rgb_path=str(rgb_path),
        rgb_sha256=color["sha256"],
        depth_path=str(depth_path),
        depth_sha256=depth["sha256"],
        depth_unit=depth["unit"],
    )
    return row, points, k


def plan_population(
    datasets=(),
    *,
    afun=None,
    afun_eval=None,
    droid_depth=None,
    splits=("train", "eval"),
):
    """Inspect dataset manifests and Parquet shard headers without writing files."""
    counts = Counter()
    sources = []
    if afun is not None and "train" in splits:
        manifest = json.loads((Path(afun) / "manifest.json").read_text())
        n = len(manifest["samples"])
        counts["train"] += n
        sources.append(dict(kind="afun", path=str(afun), split="train", rows=n))
    if afun_eval is not None and "eval" in splits:
        for subset in AFUN_EVAL_SUBSETS:
            manifest = json.loads(
                (Path(afun_eval) / subset / "manifest.json").read_text()
            )
            n = len(manifest["samples"])
            split_name = f"eval_{subset}"
            counts[split_name] += n
            sources.append(
                dict(
                    kind="afun_eval",
                    path=str(Path(afun_eval) / subset),
                    split=split_name,
                    rows=n,
                )
            )
    if datasets:
        import pyarrow.parquet as pq

        for dataset in datasets:
            dataset = Path(dataset)
            provenance = json.loads((dataset / "provenance.json").read_text())
            source = provenance["source"]
            for prefix, req_split, split_name in (
                ("train", "train", "train"),
                ("test", "eval", f"eval_{source}_test"),
            ):
                if req_split not in splits:
                    continue
                shards = sorted((dataset / "trajectories").glob(f"{prefix}-*.parquet"))
                if not shards:
                    continue
                if source == "droid_grasp":
                    parquet_dir = _resolve_parquet_depth_dir(droid_depth, prefix)
                    has_builtin = any((dataset / "depth").glob(f"{prefix}-*.parquet"))
                    if parquet_dir is None and not has_builtin and (
                        droid_depth is None or not Path(droid_depth).is_dir()
                    ):
                        raise ValueError(
                            "DROID needs aligned depth shards or depth files (--droid-depth)."
                        )
                n = sum(pq.ParquetFile(s).metadata.num_rows for s in shards)
                counts[split_name] += n
                sources.append(
                    dict(
                        kind="robot_parquet",
                        source=source,
                        path=str(dataset),
                        split=split_name,
                        shards=len(shards),
                        rows=n,
                    )
                )
    if not sources:
        raise ValueError("No matching dataset splits found for population plan")
    return dict(total_rows=sum(counts.values()), split_counts=dict(counts), sources=sources)


def pack_droid_depth(
    droid_dataset,
    depth_source,
    output,
    *,
    depth_unit="mm",
    splits=("train", "eval"),
    shard_size=192,
):
    """Pack per-sample DROID depth files (.npy or .png) into verified Parquet shards."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    droid_dataset = Path(droid_dataset)
    depth_source = Path(depth_source)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if depth_unit not in {"mm", "m"}:
        raise ValueError("depth_unit must be 'mm' or 'm'")

    schema = pa.schema(
        [
            ("sample_id", pa.string()),
            ("depth_bytes", pa.binary()),
            ("format", pa.string()),
            ("dtype", pa.string()),
            ("unit", pa.string()),
            ("sha256", pa.string()),
        ]
    )
    depth_dir = output / "depth"
    depth_dir.mkdir(parents=True, exist_ok=False)
    checksums = []
    total = 0

    for prefix, req_split in (("train", "train"), ("test", "eval")):
        if req_split not in splits:
            continue
        if not any((droid_dataset / "trajectories").glob(f"{prefix}-*.parquet")):
            continue
        rows = list(
            _raw_droid_depth_rows(
                droid_dataset / "trajectories", prefix, depth_source, depth_unit
            )
        )
        for shard_idx, start in enumerate(range(0, len(rows), shard_size)):
            shard_path = depth_dir / f"{prefix}-{shard_idx:05d}.parquet"
            table = pa.Table.from_pylist(rows[start : start + shard_size], schema=schema)
            pq.write_table(table, shard_path, compression="zstd", compression_level=2)
            digest = file_sha256(shard_path)
            checksums.append(f"{digest}  depth/{shard_path.name}\n")
        total += len(rows)

    if total == 0:
        raise ValueError(f"No matching DROID trajectories found in {droid_dataset}")
    (output / "SHA256SUMS").write_text("".join(checksums))
    return total


def prepare_population(
    datasets=(),
    output=None,
    droid_depth=None,
    *,
    afun=None,
    afun_eval=None,
    splits=("train", "eval"),
    droid_depth_unit="mm",
):
    if output is None:
        raise ValueError("output directory is required")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    datasets = [Path(d) for d in (datasets or ())]
    sources = list(datasets)
    for extra in (droid_depth, afun, afun_eval):
        if extra is not None:
            sources.append(Path(extra))
    if not sources:
        raise ValueError(
            "Supply at least one of --dataset, --afun, or --afun-eval"
        )
    if any(output.resolve().is_relative_to(path.resolve()) for path in sources):
        raise ValueError("Choose an output directory outside the source datasets")
    output.parent.mkdir(parents=True, exist_ok=True)
    ids = set()
    split_counts = Counter()
    xyz, intrinsics = [], []
    stored_count = 0
    with TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp)
        with (root / "rows.jsonl").open("w") as stream:
            if afun is not None and "train" in splits:
                for row, points, k in afun_train_samples(Path(afun)):
                    sid = row["sample_id"]
                    if sid in ids:
                        raise ValueError(f"Duplicate sample ID: {sid}")
                    stream.write(json.dumps(row) + "\n")
                    ids.add(sid)
                    split_counts[row["split"]] += 1
                    xyz.append(points)
                    intrinsics.append(k)
            if afun_eval is not None and "eval" in splits:
                for row, points, k in afun_eval_samples(Path(afun_eval)):
                    sid = row["sample_id"]
                    if sid in ids:
                        raise ValueError(f"Duplicate sample ID: {sid}")
                    stream.write(json.dumps(row) + "\n")
                    ids.add(sid)
                    split_counts[row["split"]] += 1
                    xyz.append(points)
                    intrinsics.append(k)
            for dataset in datasets:
                for source, split_name, trajectory, color, depth in dataset_samples(
                    dataset,
                    Path(droid_depth) if droid_depth is not None else None,
                    splits=splits,
                    droid_depth_unit=droid_depth_unit,
                ):
                    sid = trajectory["sample_id"]
                    if sid in ids:
                        raise ValueError(f"Duplicate sample ID: {sid}")
                    row, points, k = store_sample(
                        root,
                        stored_count,
                        source,
                        split_name,
                        trajectory,
                        color,
                        depth,
                    )
                    stored_count += 1
                    stream.write(json.dumps(row) + "\n")
                    ids.add(sid)
                    split_counts[split_name] += 1
                    xyz.append(points)
                    intrinsics.append(k)
        if not ids:
            raise ValueError("Empty population")
        save_file(
            dict(xyz=torch.stack(xyz), intrinsics=torch.stack(intrinsics)),
            root / "targets.safetensors",
        )
        manifest = dict(
            schema_id=POPULATION_SCHEMA,
            target_id=TARGET_ID,
            counts=dict(split_counts),
            rows_sha256=file_sha256(root / "rows.jsonl"),
            targets_sha256=file_sha256(root / "targets.safetensors"),
        )
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(output)
    summary = ", ".join(f"{k}={v}" for k, v in sorted(split_counts.items()))
    print(f"Prepared {len(ids)} observations in {output} ({summary})")


def observation_path(population, path, relocate):
    path = Path(path)
    if relocate and path.is_relative_to(relocate[0]):
        return Path(relocate[1]) / path.relative_to(relocate[0])
    return path if path.is_absolute() else population / path


def encode_observations(encoder, rows, intrinsics, population, relocate):
    for offset in range(0, len(rows), 16):
        group = rows[offset : offset + 16]
        text, attention = encoder.encode_text([row["prompt"] for row in group])
        for i, row in enumerate(group):
            rgb = observation_path(population, row["rgb_path"], relocate)
            depth = observation_path(population, row["depth_path"], relocate)
            verify(rgb, row["rgb_sha256"])
            if "depth_sha256" in row:
                verify(depth, row["depth_sha256"])
            pixels, item = read_observation(
                rgb,
                depth,
                row.get("depth_unit", "mm"),
                intrinsics[offset + i],
                native_hw=row["native_hw"],
            )
            latent = encoder.encode_rgb(pixels).cpu()
            embedding = text[i].cpu().contiguous()
            if not torch.isfinite(latent).all() or not torch.isfinite(embedding).all():
                raise ValueError(f"Nonfinite encoder output for {row['sample_id']}")
            tensors = dict(
                latent=latent,
                text=embedding,
                attention=attention[i].cpu().contiguous(),
                rgb=item["rgb"],
                sensor_log_depth=item["t0_input"][0].half(),
                sensor_valid=item["t0_input"][1].bool(),
            )
            yield row["sample_id"], item["geometry"], tensors


def build_input_cache(population, model_root, output, relocate=None):
    import fcntl

    if any(
        output.resolve().is_relative_to(p.resolve()) for p in (population, model_root)
    ):
        raise ValueError(
            "Choose a cache directory outside the population and model directories"
        )
    digest, rows, targets = load_population(population)
    output.mkdir(parents=True, exist_ok=True)
    # A directory lock also covers retries that start before a previous writer exits.
    lock = os.open(output, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache_inputs(population, model_root, output, relocate, digest, rows, targets)
    finally:
        os.close(lock)


def cache_inputs(population, model_root, output, relocate, digest, rows, targets):
    header = dict(
        schema_id=CACHE_SCHEMA,
        base_revision=PAPER["base_revision"],
        dataset_manifest_sha256=digest,
    )
    binding_path = output / "binding.json"
    if binding_path.exists():
        if json.loads(binding_path.read_text()) != header:
            raise ValueError(f"Cache directory is bound to different inputs: {output}")
    elif any(output.iterdir()):
        raise ValueError(
            f"Choose a new or previously prepared cache directory: {output}"
        )
    else:
        with TemporaryDirectory(dir=output) as temp:
            binding = Path(temp) / "binding.json"
            binding.write_text(json.dumps(header) + "\n")
            binding.replace(binding_path)
    encoder = None
    artifacts = {}
    runtimes = {}
    for start in range(0, len(rows), 128):
        folder = output / f"shard-{start:06d}"
        group = rows[start : start + 128]
        if folder.exists():
            saved = json.loads((folder / "index.json").read_text())
            if saved["binding"] != header:
                raise ValueError(
                    f"Existing cache shard belongs to different inputs: {folder}"
                )
            runtimes[folder.name] = saved["runtime"]
            entries = saved["artifacts"]
            if len(entries) != len(group):
                raise ValueError(
                    f"Existing cache shard has a different row count: {folder}"
                )
            for index, row in enumerate(group, start):
                entry = entries[str(index)]
                if (
                    entry["sample_id"] != row["sample_id"]
                    or entry["path"] != f"{folder.name}/{index:06d}.safetensors"
                ):
                    raise ValueError(
                        f"Existing cache shard has a different sample at row {index}"
                    )
                verify(output / entry["path"], entry["sha256"])
        else:
            if encoder is None:
                encoder = ObservationEncoder(model_root, "cuda")
                runtime = {
                    name: version(name)
                    for name in (
                        "torch",
                        "diffusers",
                        "transformers",
                        "numpy",
                        "pillow",
                    )
                }
                runtime.update(
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name()
                )
            runtimes[folder.name] = runtime
            entries = {}
            with TemporaryDirectory(dir=output) as temp:
                observations = encode_observations(
                    encoder,
                    group,
                    targets["intrinsics"][start : start + 128],
                    population,
                    relocate,
                )
                for index, (sid, geometry, tensors) in enumerate(observations, start):
                    name = f"{index:06d}.safetensors"
                    shard = Path(temp) / name
                    save_file(tensors, shard)
                    entries[str(index)] = dict(
                        sample_id=sid,
                        geometry=geometry,
                        path=f"{folder.name}/{name}",
                        sha256=file_sha256(shard),
                    )
                (Path(temp) / "index.json").write_text(
                    json.dumps(dict(binding=header, runtime=runtime, artifacts=entries))
                )
                Path(temp).rename(folder)
        artifacts.update(entries)
        print(f"{len(artifacts)}/{len(rows)} observations", flush=True)
    path = output / "manifest.json"
    manifest = dict(header, encoder_runtimes=runtimes, artifacts=artifacts)
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != manifest:
            raise ValueError(f"Existing cache manifest differs: {path}")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(manifest) + "\n")
        temp.replace(path)
