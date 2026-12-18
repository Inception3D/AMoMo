# Dataset Preparation

AMoMo trains on **94,563** observations (**44,749** from **AFUN** and **49,814** from **MolmoSpaces**, **InternData-M1**, and **DROID**) and evaluates on **2,976** samples across **seven test sets**.

## Dataset Overview

| Dataset / Subset | Role | Split ID | Samples | Depth Format & Unit | Source |
| --- | --- | --- | ---: | --- | --- |
| AFUN | Training | `train` | 44,749 | `.npy` (`float32`, `mm`) | [`yeszhong/AFUN`](https://huggingface.co/datasets/yeszhong/AFUN) |
| MolmoSpaces (`amomo-molmospaces`) | Training | `train` | 23,863 | Parquet `.npy` (`float16`, `m`) | [`Inception3D/AMoMo`](https://huggingface.co/datasets/Inception3D/AMoMo) |
| InternData-M1 (`amomo-interndata-m1`) | Training | `train` | 23,441 | Parquet `.png` (`uint16`, `mm`) | [`Inception3D/AMoMo`](https://huggingface.co/datasets/Inception3D/AMoMo) |
| DROID (`amomo-droid`, `4×` repeat) | Training | `train` | 2,510 | `.npy`/`.png` (`mm`) | [`Inception3D/AMoMo`](https://huggingface.co/datasets/Inception3D/AMoMo) + `--droid-depth` |
| **Total Training** | | | **94,563** | | |
| AFUN test | Evaluation (`AFUN-eval`) | `eval_afun_test` | 121 | `.npy` (`float32`, `mm`) | [`yeszhong/AFUN_eval`](https://huggingface.co/datasets/yeszhong/AFUN_eval) |
| SceneFun3D test | Evaluation (`AFUN-eval`) | `eval_scenefun3d_test` | 721 | `.npy` (`float32`, `mm`) | [`yeszhong/AFUN_eval`](https://huggingface.co/datasets/yeszhong/AFUN_eval) |
| RoboMIND2 test | Evaluation (`AFUN-eval`) | `eval_robomind2_test` | 156 | `.npy` (`float32`, `mm`) | [`yeszhong/AFUN_eval`](https://huggingface.co/datasets/yeszhong/AFUN_eval) |
| DROID grasp test | Evaluation (`Robot`) | `eval_droid_grasp_test` | 206 | `.npy` (`uint16`, `mm`) | Held-out split (`test-*.parquet`) |
| MolmoSpaces test | Evaluation (`Robot`) | `eval_molmospaces_test` | 504 | `.npy` (`float16`, `m`) | Held-out split (`test-*.parquet`) |
| InternData-M1 test | Evaluation (`Robot`) | `eval_interndata_m1_test` | 468 | `.png` (`uint16`, `mm`) | Held-out split (`test-*.parquet`) |
| LIBERO | Evaluation | `LIBERO` | 800 | `.npy` (`float32`, `m`) | `--libero-rows` JSONL |
| **Total Evaluation** | | | **2,976** | | |

## 1. Download Datasets

```bash
hf download yeszhong/AFUN --repo-type dataset --local-dir data/afun
(cd data/afun && for f in data/*.tar.zst; do tar --zstd -xf "$f"; done)

hf download yeszhong/AFUN_eval --repo-type dataset --local-dir data/afun_eval
hf download Inception3D/AMoMo --repo-type dataset --local-dir data/robot
```

## 2. Optional: DROID Aligned Depth (`--droid-depth`)

`data/robot/amomo-droid` contains trajectories, intrinsics, `observation_frame` indices, and RGB frames; pass aligned DROID depth separately via `--droid-depth` as either:

1. **Per-sample depth directory**: `.npy` or 16-bit `.png` depth maps (`mm` by default, or `--droid-depth-unit m`, `0` invalid) named `<sample_id>.npy` or `__`-flattened `<sample_id>.npy`.
2. **Parquet shards**: Pack a depth directory into `depth/train-*.parquet`:

```bash
python scripts/pack_droid_depth.py \
  --droid-dataset data/robot/amomo-droid \
  --depth-dir /path/to/raw_droid_depth_maps \
  --depth-unit mm \
  --output data/droid-depth-parquet
```

## 3. Build the Population

Preview source and split counts with `--dry-run`, then build `data/population`:

```bash
python scripts/prepare_population.py \
  --afun data/afun \
  --afun-eval data/afun_eval \
  --dataset data/robot/amomo-molmospaces data/robot/amomo-interndata-m1 \
  --dry-run

python scripts/prepare_population.py \
  --afun data/afun \
  --afun-eval data/afun_eval \
  --dataset data/robot/amomo-molmospaces data/robot/amomo-interndata-m1 \
  --output data/population
```

- AFUN and AFUN_eval files are referenced in place; pass `--relocate ORIGINAL_PREFIX LOCAL_PREFIX` if dataset directories move.
- Use `--splits train` or `--splits eval` to build a single split group.

## 4. Build the Encoder Cache

Pre-encode observations with the Wan2.2 VAE and UMT5 text encoder (interrupted runs resume automatically on the same `--output` directory):

```bash
python scripts/build_input_cache.py \
  --population data/population \
  --output data/input-cache
```
