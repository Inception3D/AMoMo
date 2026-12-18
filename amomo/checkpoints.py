"""Verified local loading for the Wan backbone and trajectory weights."""

import hashlib
import json
import os
import re
from importlib.resources import files
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 of a file without materializing it in memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


WAN22_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN22_MODEL_REVISION = "b8fff7315c768468a5333511427288870b2e9635"
AMOMO_MODEL_ID = "Inception3D/AMoMo"
AMOMO_CHECKPOINT_FILE = "step010000.safetensors"
DEFAULT_CKPT_DIR = Path("ckpt")
DEFAULT_WAN_ROOT = DEFAULT_CKPT_DIR / "Wan2.2-TI2V-5B-Diffusers"
DEFAULT_AMOMO_WEIGHTS = DEFAULT_CKPT_DIR / AMOMO_CHECKPOINT_FILE


def default_model_root() -> Path:
    return Path(os.environ.get("WAN_ROOT") or DEFAULT_WAN_ROOT)


def default_checkpoint_path() -> Path:
    return Path(os.environ.get("AMOMO_WEIGHTS") or DEFAULT_AMOMO_WEIGHTS)
WAN22_TRANSFORMER_CONFIG_SHA256 = (
    "dc00d9866e72cf77db6b531aaa33be4dc7148fef9338442bd0ae9181f7075e9b"
)
WAN22_TRANSFORMER_SHARD_SHA256 = (
    "511bec832a201caa410d09c5ce7dbbf8ad2708c345d82038f684fc74cce982be",
    "7c42724912b1911429125dc50c0e9a49ccbada5a601b657d4ed2e15e7597c193",
    "e9c3d0c76de786566382f8258101fea973ae37681c6e9fe0e5fe1fb93b806424",
    "a331121771790939678db6f585553fd5184609f7d02593c699a4d241b0d834c5",
    "78b655685c47efdb2349f36826bb101264e9f212a16325d584aeb5f53c88e719",
)


def validate_wan22_transformer_files(model_root: str | Path) -> Path:
    """Verify every tensor shard before deserializing any weights."""
    root = Path(model_root) / "transformer"
    if file_sha256(root / "config.json") != WAN22_TRANSFORMER_CONFIG_SHA256:
        raise ValueError("Wan2.2 TI2V 5B transformer config SHA256 differs")
    expected_files = {
        f"diffusion_pytorch_model-{index:05d}-of-00005.safetensors": digest
        for index, digest in enumerate(WAN22_TRANSFORMER_SHARD_SHA256, start=1)
    }
    index_path = root / "diffusion_pytorch_model.safetensors.index.json"
    if (
        file_sha256(index_path)
        != "d6c1f72d86fbddef8fb5ef1c03f5b56b2bfdb6ae58032db98c6019fd1dae9021"
    ):
        raise ValueError("Wan transformer weight map SHA256 differs")
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or set(weight_map.values()) != set(
        expected_files
    ):
        raise ValueError("Wan2.2 transformer shard index differs")
    for name, digest in expected_files.items():
        if file_sha256(root / name) != digest:
            raise ValueError(f"Wan2.2 transformer shard SHA256 differs: {name}")
    return root


def load_wan22_transformer(
    model_root: str | Path, *, torch_dtype: torch.dtype = torch.bfloat16
) -> nn.Module:
    """Load the verified base checkpoint and reject partial loading."""
    import diffusers
    from diffusers import WanTransformer3DModel

    if diffusers.__version__ != "0.39.0":
        raise RuntimeError("Wan2.2 requires the repository's Diffusers 0.39.0 lock")
    root = validate_wan22_transformer_files(model_root)
    model, info = WanTransformer3DModel.from_pretrained(
        root,
        torch_dtype=torch_dtype,
        local_files_only=True,
        output_loading_info=True,
    )
    if any(
        info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Wan2.2 transformer did not strict-load: {info}")
    return model


PAPER = json.loads(files(__package__).joinpath("paper_model.json").read_text())
PUBLISHED_DATA = {
    "dataset_manifest_sha256": "0b17763c047b9e5058ef85603493d5208fa934688480f953668b25a61252f507",
    "input_cache_manifest_sha256": "5aae556dd533db9f529462ccfc2ae6ebdc0b886e5586237a57f9414c610bd34c",
}
# Digests of the fixed v1 metadata, including the checkpoint identity.
V1_PUBLISHED_DATA_BINDING = "8e384bbc30ff52f4e7cfe03db795dbec83b22c9981591014a689079687a9ce89"
V1_PREPARED_DATA_BINDING = "00eb7c990e5f5f5bd28da2ed365829cb86c6612b7a6bd08acf681e24ab6eea9e"


def validate_encoders(root):
    component_hashes = {
        "vae": "955323f5d42675fd831f242866361dc7a5cb62e17e8260a49f5d43dd7ff4ee18",
        "text_encoder": "c541dda0f24ba289fc7c32659f20236e5ef068e7290d0e4199bb0dab6a495c89",
        "tokenizer": "a40a1b30153f9a1415f44dab4fb0c9abbb7e50f689b3ec61b809e13edcc1135a",
    }
    for component, expected in component_hashes.items():
        directory = Path(root) / component
        digest = hashlib.sha256()
        for path in sorted(p for p in directory.rglob("*") if p.is_file()):
            for part in (
                path.relative_to(directory).as_posix(),
                str(path.stat().st_size),
                file_sha256(path),
            ):
                digest.update(part.encode() + bytes(1))
        if digest.hexdigest() != expected:
            raise ValueError(f"Wan component hash differs: {component}")


def json_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def retrain_metadata(step, data_binding=None):
    if data_binding is None:
        data_binding = PUBLISHED_DATA
    if data_binding.keys() != PUBLISHED_DATA.keys() or not all(
        re.fullmatch(r"[0-9a-f]{64}", value) for value in data_binding.values()
    ):
        raise ValueError("Expected population and encoder cache SHA256 digests")
    return dict(
        checkpoint_id="amomo.retrain_head_and_adapters/v3",
        step=str(step),
        config_sha256=json_sha256(PAPER["settings"]),
        **data_binding,
    )


def validate_retrain_metadata(metadata):
    step = int(metadata.get("step", 0))
    if not 1 <= step <= PAPER["settings"]["steps"]:
        raise ValueError("Invalid retraining checkpoint step")
    data_binding = {key: metadata.get(key, "") for key in PUBLISHED_DATA}
    expected = retrain_metadata(step, data_binding)
    if metadata.get("checkpoint_id") == "amomo.retrain_head_and_adapters/v2":
        expected["checkpoint_id"] = metadata["checkpoint_id"]
    if metadata == expected:
        return

    # v1 stored the checkpoint identity alongside fixed method fields.
    del expected["checkpoint_id"]
    fixed = {key: value for key, value in metadata.items() if key not in expected}
    digest = (
        V1_PUBLISHED_DATA_BINDING
        if data_binding == PUBLISHED_DATA
        else V1_PREPARED_DATA_BINDING
    )
    if metadata != (expected | fixed) or json_sha256(fixed) != digest:
        raise ValueError("Retraining checkpoint metadata differs")


def load_weights(model, path, *, retrained=False):
    parameters = {key: p for key, p in model.named_parameters() if p.requires_grad}
    if not retrained and file_sha256(path) != PAPER["sha256"]:
        raise ValueError("AMoMo checkpoint SHA-256 mismatch")
    with safe_open(path, framework="pt") as handle:
        if retrained:
            validate_retrain_metadata(handle.metadata() or {})
        if set(handle.keys()) != set(parameters):
            raise ValueError("Checkpoint trainable parameter names differ")
    weights = load_file(path)
    for name, value in weights.items():
        param = parameters[name]
        if (
            value.shape != param.shape
            or value.dtype != param.dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid checkpoint tensor: {name}")
    model.load_state_dict(
        weights, strict=False
    )  # Frozen Wan tensors come from the base model.
