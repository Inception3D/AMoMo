# Inference

AMoMo predicts 16 camera-frame 3D waypoints from one calibrated RGB-D observation and a natural-language instruction.

## Weights

`scripts/download_weights.py` fetches [Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) and the [AMoMo checkpoint](https://huggingface.co/Inception3D/AMoMo) into `ckpt/` (override via `--model-root` / `$WAN_ROOT` and `--checkpoint` / `$AMOMO_WEIGHTS`):

```bash
python scripts/download_weights.py
```

## Packaged Examples

```bash
python amomo/demo.py --port 8080
```

- The demo runs AMoMo on `mug-green`, `drawer` and `laptop`, then starts a [viser](https://github.com/nerfstudio-project/viser) viewer at `http://localhost:8080`. `drawer` and `laptop` use a 2D contact point; `mug-green` predicts contact and motion jointly.
- In the viewer panel, pick an example to see its RGB-D point cloud, the 16 predicted waypoints (from `start` to `end`), the input camera, and the trajectory projected on the input image. The panel also has point-size and camera-visibility controls.
- The predicted start and end points are printed to the terminal, and the waypoints are saved to `outputs/demo/<example>/trajectory.json` (`--output-dir` to change).
- `--seed` (default `42`) sets the future-noise draw; `--cpu-offload` stages model weights from host RAM for smaller GPUs.

## Input and Output Conventions

- **RGB**: `.png` or `.jpg` observation at resolution $(W, H)$.
- **Metric depth**: single-channel `.npy` or 16-bit `.png` aligned to the RGB image, in metres (`m`) or millimetres (`mm`).
- **Camera intrinsics**: normalized pinhole intrinsics `[fx/W, fy/H, cx/W, cy/H]` using pixel-centre coordinates (`(col + 0.5) / W`, `(row + 0.5) / H`).
- **Optional 2D contact point**: normalized image coordinates in $[0, 1)$. Anchors the first waypoint's 2D projection while the model predicts its metric depth $z_0$ and the remaining 15 waypoints.
- **Output**:
  - `xyz_camera_m`: `16 × 3` camera-frame coordinates in metres (`+X` right, `+Y` down, `+Z` forward).
  - `uv_normalized`: `16 × 2` normalized image-plane projections `[u, v]`.

## Python API

```python
from pathlib import Path
from amomo.checkpoints import load_wan22_transformer, load_weights
from amomo.inference import predict
from amomo.inputs import ObservationEncoder, read_observation
from amomo.model import AMoMo

wan_root = Path("ckpt/Wan2.2-TI2V-5B-Diffusers")
weights = Path("ckpt/step010000.safetensors")
rgb_path, depth_path = "example/drawer/rgb.png", "example/drawer/depth_m.npy"
intrinsics = [0.8333333333333334, 1.1111111111111112, 0.5, 0.5]
instruction = "Slide the drawer straight out."

encoder_rgb, obs = read_observation(rgb_path, depth_path, "m", intrinsics)
encoder = ObservationEncoder(wan_root, "cuda")
obs.update(encoder.encode(encoder_rgb, instruction))
del encoder

model = AMoMo(load_wan22_transformer(wan_root)).eval().cuda()
load_weights(model, weights)

result = predict(
    model,
    obs,
    sample_id="drawer",
    contact_uv=[0.5005208333333333, 0.5006944444444444],
    seed=42,
)
print(result["xyz_camera_m"])  # 16 x 3 camera-frame waypoints in metres
```
