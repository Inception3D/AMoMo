# Evaluation

`python amomo/evaluate.py` scores a checkpoint in two modes for every observation (`--seed 42` by default):

- **`none` (Without contact input)**: Predicts the 3D contact point and subsequent 15 waypoints jointly.
- **`gt_contact` (With 2D contact input)**: Conditions on the ground-truth 2D contact pixel $\mathbf{u}_c \in [0, 1)^2$ while predicting metric start depth $z_0$ and the 3D trajectory.

## Metrics

Trajectories have $N = 16$ camera-frame waypoints in metres, and errors are reported in **centimetres** (lower is better):

- **$\text{ADE}_a$ / $\text{FDE}_a$ (Absolute)**: Mean / final Euclidean distance $\|\hat{\mathbf{p}}_i - \mathbf{p}_i^\ast\|_2$ in the camera frame.
- **$\text{ADE}_r$ / $\text{FDE}_r$ (Start-relative)**: Mean / final Euclidean distance after aligning the predicted start point with the ground-truth start point.
- **Group Averages**: `AFUN-eval` (3 subsets), `Robot test sets` (3 subsets), and `All` (all 7 test sets, equally weighted).

## Running Evaluation

### 1. `AFUN_eval` (`afun_test`, `scenefun3d_test`, `robomind2_test`)

```bash
hf download yeszhong/AFUN_eval --repo-type dataset --local-dir data/afun_eval

python amomo/evaluate.py --afun-eval data/afun_eval --output outputs/eval_afun
```

### 2. Robot Test Sets (`MolmoSpaces`, `InternData-M1`, `DROID`)

`python amomo/evaluate.py --dataset` reads the `test-*.parquet` splits directly from the downloaded [AMoMo robot datasets](https://huggingface.co/datasets/Inception3D/AMoMo):

```bash
hf download Inception3D/AMoMo --repo-type dataset --local-dir data/robot

python amomo/evaluate.py \
  --dataset data/robot/amomo-molmospaces data/robot/amomo-interndata-m1 \
  --output outputs/eval_robot
```

To include `DROID` (`eval_droid_grasp_test`, 206 samples), append `data/robot/amomo-droid` to `--dataset` and pass `--droid-depth /path/to/droid_depth`.

### 3. Combined Seven-Benchmark Run (or Cached Population)

All evaluation sources can be combined in one run to produce `AFUN-eval`, `Robot test sets`, and `All` group averages:

```bash
python amomo/evaluate.py \
  --afun-eval data/afun_eval \
  --dataset data/robot/amomo-molmospaces data/robot/amomo-interndata-m1 data/robot/amomo-droid \
  --droid-depth /path/to/droid_depth \
  --libero-rows data/libero_eval/rows.jsonl \
  --output outputs/eval_all
```

If you already built a cached evaluation population (`--population` + `--input-cache`), you can pass `--population data/population --input-cache data/input-cache` in place of `--afun-eval` and `--dataset`.

- **Retrained checkpoints**: Pass `--retrained-checkpoint ckpt/amomo/step010000.safetensors`.
- **LIBERO paths**: Paths in `rows.jsonl` can be relative to its directory or remapped with `--relocate ORIGINAL_PREFIX LOCAL_PREFIX`.
- **Subset / smoke runs**: Pass `--splits eval_molmospaces_test` or `--limit 10` to score a subset.

## Output Files

- `predictions.jsonl`: Per-sample, per-mode (`none` and `gt_contact`) 16-waypoint predictions.
- `metrics_cm.json`: Per-split and group-averaged `ADE_a`, `FDE_a`, `ADE_r`, `FDE_r` in centimetres.
