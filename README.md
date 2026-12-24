<p align="center">
  <a href="https://yubel426.github.io/AMoMo/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/amomo_logo_dark.svg">
      <img src="assets/amomo_logo.svg" width="320" alt="AMoMo">
    </picture>
  </a>
</p>

<h2 align="center">
  <img src="assets/amomo_icon.png" height="24" style="vertical-align: bottom; margin-right: 4px;" />
  AMoMo: The Future as a Query for World Motion Models
</h2>

<h5 align="center">

[![Home Page](https://img.shields.io/badge/Project-Website-3557d6.svg)](https://yubel426.github.io/AMoMo/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.29449-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2612.29449)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-AMoMo-FFD21E.svg)](https://huggingface.co/Inception3D/AMoMo)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-AMoMo-2fb3a5.svg)](https://huggingface.co/datasets/Inception3D/AMoMo)

[Xiaoqian Liang](https://yubel426.github.io/)<sup>1</sup>,
[Hongyuan Chen](https://hyuanchen.github.io/)<sup>1</sup>,
[Yongshan Zhu](https://scholar.google.com/citations?user=9sh3BnsAAAAJ&hl=en)<sup>1</sup>,
[Binbin Huang](https://hbb1.github.io/)<sup>2</sup>,
[Anpei Chen](https://apchenstu.github.io/)<sup>1</sup>
<br>
<sup>1</sup>Westlake University &ensp; <sup>2</sup>The University of Hong Kong
</h5>

<div align="center">
TL;DR: Forecasting contact and metric 3D motion from one RGB image and an instruction in 0.35 s.
</div>
<br>

https://github.com/user-attachments/assets/3899d445-0100-4553-be5c-4285b9a1cc2f
## Getting Started

### Installation

1. Clone AMoMo.
```bash
git clone https://github.com/Inception3D/AMoMo.git
cd AMoMo
```

2. Create the environment.
```bash
conda create -n amomo python=3.12 pip -y
conda activate amomo
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
```

### Download

Download [Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) and the [AMoMo checkpoint](https://huggingface.co/Inception3D/AMoMo) into `ckpt/`:

```bash
python scripts/download_weights.py
```

### Inference Demo

Run AMoMo on the packaged examples in `example/` (`mug-green`, `drawer`, `laptop`) and explore the predictions in a [viser](https://github.com/nerfstudio-project/viser) 3D viewer:

```bash
python amomo/demo.py --port 8080
```

Open `http://localhost:8080` and switch between examples from the panel.

Please refer to [docs/inference.md](docs/inference.md) for input conventions and the Python API.

### Evaluation

`amomo/evaluate.py` scores a checkpoint both without contact (`none`) and with 2D contact (`gt_contact`), writing `predictions.jsonl` and `metrics_cm.json`:

```bash
python amomo/evaluate.py \
  --afun-eval data/afun_eval \
  --dataset data/robot/amomo-molmospaces data/robot/amomo-interndata-m1 data/robot/amomo-droid \
  --droid-depth /path/to/droid_depth \
  --libero-rows data/libero_eval/rows.jsonl \
  --output outputs/eval_all
```

Please refer to [docs/evaluation.md](docs/evaluation.md) for evaluating individual test sets and metric definitions.

### Data Preparation & Training

Training uses **94,563 observations**: **44,749** from [AFUN](https://huggingface.co/datasets/yeszhong/AFUN) and **49,814** from the [AMoMo robot datasets](https://huggingface.co/datasets/Inception3D/AMoMo) (MolmoSpaces, InternData-M1, and DROID).

```bash
hf download yeszhong/AFUN --repo-type dataset --local-dir data/afun
(cd data/afun && for f in data/*.tar.zst; do tar --zstd -xf "$f"; done)
hf download yeszhong/AFUN_eval --repo-type dataset --local-dir data/afun_eval
hf download Inception3D/AMoMo --repo-type dataset --local-dir data/robot

python scripts/prepare_population.py \
  --afun data/afun --afun-eval data/afun_eval \
  --dataset data/robot/amomo-molmospaces data/robot/amomo-interndata-m1 \
  --output data/population
python scripts/build_input_cache.py \
  --population data/population --output data/input-cache

torchrun --standalone --nproc-per-node=8 amomo/train.py \
  --population data/population \
  --input-cache data/input-cache \
  --output ckpt/amomo
```

Please refer to [docs/data.md](docs/data.md) for dataset breakdown and `--droid-depth` options.

## Acknowledgements

Our work builds upon the following open-source repositories and datasets:

- [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Diffusers](https://github.com/huggingface/diffusers), [AFUN](https://huggingface.co/datasets/yeszhong/AFUN), [MolmoSpaces](https://github.com/allenai/molmospaces), [InternData-M1](https://huggingface.co/InternRobotics), [DROID](https://droid-dataset.github.io/)

We thank the authors for releasing their code, models, and data!

## Citation

If you find our work useful, please cite:

```bibtex
@article{amomo2026,
  title   = {AMoMo: The Future as a Query for World Motion Models},
  author  = {Liang, Xiaoqian and Chen, Hongyuan and Zhu, Yongshan and Huang, Binbin and Chen, Anpei},
  journal = {arXiv preprint arXiv:2612.29449},
  url     = {https://arxiv.org/abs/2612.29449},
  year    = {2026}
}
```
