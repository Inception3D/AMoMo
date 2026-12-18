"""Train AMoMo on a cached training population with torchrun."""

import argparse
import json
import math
import os
import platform
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from amomo.checkpoints import (
    PAPER,
    default_model_root,
    file_sha256,
    load_wan22_transformer,
    retrain_metadata,
)
from amomo.data import CachedPopulation, collate, training_batches
from amomo.model import AMoMo
from amomo.objective import trajectory_loss, with_training_contact


def save_checkpoint(model, optimizer, directory, step, data_binding):
    metadata = retrain_metadata(step, data_binding)
    weights = {
        k: p.detach().cpu().contiguous()
        for k, p in model.named_parameters()
        if p.requires_grad
    }
    path = directory / f"step{step:06d}.safetensors"
    temp = path.with_suffix(".tmp")
    save_file(weights, temp, metadata=metadata)
    optimizer_path = directory / f"step{step:06d}.optimizer.pt"
    optimizer_tmp = optimizer_path.with_suffix(".tmp-optimizer")
    torch.save(dict(metadata=metadata, optimizer=optimizer.state_dict()), optimizer_tmp)
    optimizer_tmp.replace(optimizer_path)
    temp.replace(path)


def lr_factor(step, settings):
    warmup = settings["warmup_steps"]
    if step <= warmup:
        return step / warmup
    progress = (step - warmup) / (settings["steps"] - warmup)
    floor = settings["minimum_learning_rate"] / settings["learning_rate"]
    return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", default=default_model_root(), type=Path)
    parser.add_argument("--population", required=True, type=Path)
    parser.add_argument("--input-cache", required=True, type=Path)
    parser.add_argument(
        "--relocate", nargs=2, metavar=("ORIGINAL_PREFIX", "LOCAL_PREFIX")
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New training directory"
    )
    args = parser.parse_args()
    settings = PAPER["settings"]
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != len(settings["rank_batch_sizes"]):
        parser.error(
            "The main-paper recipe requires eight ranks, each with eight samples per update"
        )
    torch.set_num_threads(4)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cudnn.benchmark = False
    dist.init_process_group("nccl")
    try:
        train(args, settings, dist.get_rank(), world)
    finally:
        dist.destroy_process_group()


def train(args, settings, rank, world):
    dataset = CachedPopulation(
        args.population, args.input_cache, training=True, relocate=args.relocate
    )
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        package = Path(__file__).parent
        recipe = dict(
            settings=settings,
            source_sha256={
                p.name: file_sha256(p) for p in sorted(package.glob("*.py"))
            },
            binding=retrain_metadata(settings["steps"], dataset.data_binding),
            base_revision=PAPER["base_revision"],
            world_size=world,
            python=platform.python_version(),
            cuda=torch.version.cuda,
            devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            runtime={
                name: version(name)
                for name in ("torch", "diffusers", "safetensors", "numpy")
            },
        )
        (args.output / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    dist.barrier()
    batches = training_batches(dataset.items, settings, world)[rank::world]
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=collate,
        num_workers=settings["loader_workers"],
        pin_memory=True,
    )
    trunk = load_wan22_transformer(args.model_root).cuda()
    torch.manual_seed(settings["seed"])
    model = AMoMo(trunk).cuda().train()
    net = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[torch.cuda.current_device()], broadcast_buffers=False
    )
    torch.cuda.manual_seed(settings["seed"] + rank)
    head = list(model.head.parameters())
    adapters = [p for p in trunk.parameters() if p.requires_grad]
    rates = [settings["learning_rate"], settings["lora_learning_rate"]]
    optimizer = torch.optim.AdamW(
        [dict(params=head, lr=rates[0]), dict(params=adapters, lr=rates[1])],
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    for step, batch in enumerate(loader, 1):
        data = {
            k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }
        data = with_training_contact(
            data,
            step=step,
            seed=settings["seed"],
            drop_probability=settings["contact_dropout_probability"],
        )
        for group, rate in zip(optimizer.param_groups, rates, strict=True):
            group["lr"] = rate * lr_factor(step, settings)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = trajectory_loss(net(data), data)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head + adapters, 1, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            loss = loss.detach()
            dist.reduce(loss, dst=0)
            if rank == 0:
                print(f"step={step} loss={loss.item() / world:.6f}", flush=True)
        if rank == 0 and step % settings["checkpoint_interval"] == 0:
            save_checkpoint(model, optimizer, args.output, step, dataset.data_binding)


if __name__ == "__main__":
    main()
