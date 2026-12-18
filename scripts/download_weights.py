"""Download and verify Wan2.2-TI2V-5B-Diffusers and the AMoMo checkpoint."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from amomo.checkpoints import (
    AMOMO_CHECKPOINT_FILE,
    AMOMO_MODEL_ID,
    DEFAULT_CKPT_DIR,
    PAPER,
    WAN22_MODEL_ID,
    WAN22_MODEL_REVISION,
    file_sha256,
    validate_encoders,
    validate_wan22_transformer_files,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CKPT_DIR,
        help="Destination checkpoint directory (default: ckpt)",
    )
    args = parser.parse_args()

    root = Path(args.output)
    wan_dir = root / "Wan2.2-TI2V-5B-Diffusers"
    root.mkdir(parents=True, exist_ok=True)

    print(
        f"Downloading {WAN22_MODEL_ID} ({WAN22_MODEL_REVISION[:10]}) -> {wan_dir}",
        flush=True,
    )
    snapshot_download(
        repo_id=WAN22_MODEL_ID,
        revision=WAN22_MODEL_REVISION,
        local_dir=wan_dir,
    )
    validate_encoders(wan_dir)
    validate_wan22_transformer_files(wan_dir)

    print(
        f"Downloading {AMOMO_MODEL_ID}/{AMOMO_CHECKPOINT_FILE} -> {root}",
        flush=True,
    )
    ckpt_path = Path(
        hf_hub_download(
            repo_id=AMOMO_MODEL_ID,
            filename=AMOMO_CHECKPOINT_FILE,
            local_dir=root,
        )
    )
    if file_sha256(ckpt_path) != PAPER["sha256"]:
        raise ValueError(f"Downloaded AMoMo checkpoint SHA-256 mismatch: {ckpt_path}")
    print(f"Verified weights in {root}", flush=True)


if __name__ == "__main__":
    main()
