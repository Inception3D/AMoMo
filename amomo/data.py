"""Read the content-hashed population and encoder cache used for training."""

import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .checkpoints import PAPER, PUBLISHED_DATA, file_sha256, json_sha256
from .geometry import ray_map

POPULATION_SCHEMA = "amomo.robot_parquet_trajectory50/v2"
TARGET_ID = "amomo.trajectory50_camera_m/v1"
V1_POPULATION_ID_SHA256 = "caccb96af85c59d3eacdb289c5c84d8a462612ac35e29b98057dfff0bcb386c8"
CACHE_SCHEMA = "amomo.rgbd_wan_input_cache/v1"


def verify(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Dataset artifact SHA256 differs: {path}")


def load_population(root):
    manifest_path = root / "manifest.json"
    digest = file_sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    identity = {key: manifest.get(key) for key in ("schema_id", "target_id")}
    if (
        digest != PUBLISHED_DATA["dataset_manifest_sha256"]
        and identity != {"schema_id": POPULATION_SCHEMA, "target_id": TARGET_ID}
        and json_sha256(identity) != V1_POPULATION_ID_SHA256
    ):
        raise ValueError("Unrecognized training population")
    verify(root / "rows.jsonl", manifest["rows_sha256"])
    verify(root / "targets.safetensors", manifest["targets_sha256"])
    targets = load_file(root / "targets.safetensors")
    with (root / "rows.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    if targets["xyz"].shape != (len(rows), 50, 3) or targets["intrinsics"].shape != (
        len(rows),
        4,
    ):
        raise ValueError("Training rows and targets have different shapes")
    return digest, rows, targets


class CachedPopulation(torch.utils.data.Dataset):
    def __init__(self, population, cache, *, training, relocate=None):
        population, cache = Path(population), Path(cache)
        population_hash, rows, targets = load_population(population)
        cache_path = cache / "manifest.json"
        cache_hash = file_sha256(cache_path)
        cache_manifest = json.loads(cache_path.read_text())
        prepared = cache_hash != PUBLISHED_DATA["input_cache_manifest_sha256"]
        if prepared and (
            cache_manifest.get("schema_id") != CACHE_SCHEMA
            or cache_manifest.get("base_revision") != PAPER["base_revision"]
        ):
            raise ValueError("Unrecognized encoder cache")
        if cache_manifest["dataset_manifest_sha256"] != population_hash:
            raise ValueError("Encoder cache belongs to a different population")
        self.data_binding = dict(
            dataset_manifest_sha256=population_hash,
            input_cache_manifest_sha256=cache_hash,
        )
        artifacts = cache_manifest["artifacts"]
        if len(artifacts) != len(rows):
            raise ValueError("Encoder cache and population have different row counts")
        self.items = []
        for index, row in enumerate(rows):
            split = row["split"]
            if not (split == "train" if training else split.startswith("eval_")):
                continue
            entry = artifacts[str(index)]
            if entry["sample_id"] != row["sample_id"]:
                raise ValueError(f"Cached sample ID differs at row {index}")
            path = Path(entry["path"])
            if prepared:
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(
                        f"Expected a cache-relative shard path at row {index}"
                    )
                path = cache / path
            elif relocate and path.is_relative_to(relocate[0]):
                path = Path(relocate[1]) / path.relative_to(relocate[0])
            self.items.append(
                dict(
                    sample_id=row["sample_id"],
                    split=split,
                    dataset=row["dataset"],
                    path=path,
                    sha256=entry["sha256"],
                    geometry=entry["geometry"],
                    index=index,
                )
            )
        if not self.items:
            raise ValueError(
                f"No {'training' if training else 'evaluation'} samples in {population}"
            )
        self.intrinsics = targets["intrinsics"]
        self.xyz = targets["xyz"]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        row = self.items[index]
        verify(row["path"], row["sha256"])
        data = load_file(row["path"])
        k = self.intrinsics[row["index"]].float()
        xyz = F.interpolate(
            self.xyz[row["index"]].float().T[None],
            size=16,
            mode="linear",
            align_corners=True,
        )[0].T
        valid = data.pop("sensor_valid")
        depth = data.pop("sensor_log_depth")
        data.update(
            sample_id=row["sample_id"],
            geometry=row["geometry"],
            intrinsics=k,
            xyz=xyz,
            uv=xyz[:, :2] / xyz[:, 2:] * k[:2] + k[2:],
            split=row["split"],
            t0_input=torch.stack(
                (
                    torch.where(valid, depth.float(), 0),
                    valid.float(),
                    *ray_map(k, data["rgb"].shape[-2:]),
                )
            ),
        )
        return data


def collate(items):
    first = items[0]
    if any(
        row["geometry"] != first["geometry"] or row["rgb"].shape != first["rgb"].shape
        for row in items
    ):
        raise ValueError("A batch must share decoder and encoder geometry")
    return {
        key: torch.stack([row[key] for row in items])
        if torch.is_tensor(value)
        else value
        if key == "geometry"
        else [row[key] for row in items]
        for key, value in first.items()
    }


def training_batches(items, settings, world):
    """Seeded geometry buckets shared by all ranks. Drop partial buckets at epoch end."""
    size = settings["batch_size"]
    keys = [json.dumps(row["geometry"], sort_keys=True) for row in items]
    repeats = settings["dataset_repeats"]
    pool = [
        i for i, row in enumerate(items) for _ in range(repeats.get(row["dataset"], 1))
    ]
    if not pool or max(Counter(keys[i] for i in pool).values()) < size:
        raise ValueError("No geometry bucket can fill a training batch")
    generator = torch.Generator().manual_seed(settings["seed"])
    batches = []
    while len(batches) < settings["steps"] * world:
        buckets = {}
        for offset in torch.randperm(len(pool), generator=generator).tolist():
            index = pool[offset]
            bucket = buckets.setdefault(keys[index], [])
            bucket.append(index)
            if len(bucket) == size:
                batches.append(bucket)
                buckets[keys[index]] = []
                if len(batches) == settings["steps"] * world:
                    return batches
