# Walk Like That — Preliminary PyTorch Reproduction of [Walk Like This](https://la.disneyresearch.com/publication/walk-like-this-stylized-locomotion-for-physics-based-characters-through-example-driven-diffusion/)

PyTorch implementation of **Walk Like This: Stylized Locomotion for Physics-Based Characters through Example-Driven Diffusion** (Aurand et al., CoRL 2026), featuring our **joint 100STYLE + AMASS epoch-100 kinematic diffusion checkpoint**, interactive steering and SLERP style-blending viewer, GVHMR video-to-style reference importer, and diagnostic suite.

> **Preliminary Release Scope:** This release publishes the verified **kinematic motion diffusion model** (`epoch_0100.pt`, trained jointly on 100STYLE + AMASS for 100 epochs / 1,875,400 updates on an NVIDIA Tesla V100 GPU) along with known latent-space interpolation limitations and full reproduction diagnostics. Full-scale physics RL tracking and sim-to-real deployment are left for future work — see [LIMITATIONS.md](LIMITATIONS.md).

---

## Model Architecture

![Walk Like This — Kinematic Motion Diffusion Architecture](docs/assets/architecture.png)

*Figure 1: Overview of our PyTorch kinematic motion diffusion architecture (`StyleEncoder` + 8-step `MotionModel` denoiser, `d=256`, 4 Transformer layers, 4 heads, `FF=1024`, GELU, `J=23` articulated joints / `D=348` Eq. 6 features at 30 FPS). **Training data for the latest published checkpoint (`epoch_0100.pt`):** trained jointly for 100 epochs (1,875,400 optimizer updates, batch size 32, `camdm_adapted_v1` loss contract, 15% history masking) with 50/50 source-balanced sampling across **100STYLE** (610 usable training clips spanning all 100 styles at stride 5, 300,053 windows; evaluation/development clips held out) and **AMASS** (10,635 usable training clips across CMU, BMLmovi, BMLrub, HDM05, KIT, and Transitions at stride 10, 316,088 windows; 818 development clips held out).*

---

## Visual Previews (Epoch-100 Joint Checkpoint)

Columns below show **Reference / 100STYLE-only Epoch 100 / Joint Epoch 34 / Joint Epoch 100** (seconds 4–8 of 8s rollouts at 0.8 m/s forward command, common Neutral starting history):

|      Seen Styles (`Aeroplane`, `Dinosaur`, `Zombie`)      |    Unseen HumanEva Clips (`Box`, `Jog`, `Gestures`)    |
| :-------------------------------------------------------------: | :----------------------------------------------------------: |
| ![Seen 100STYLE styles comparison](docs/assets/seen_common.gif) | ![Unseen HumanEva comparison](docs/assets/unseen_common.gif) |

### Latent-Space SLERP Style Interpolation

Published-pair SLERP sweeps (`0% / 25% / 50% / 75% / 100%` style B across independent Neutral starts, ascending slider sweeps, and descending slider sweeps):

|                    `Aeroplane` → `FlickLegs`                    |                   `Aeroplane` → `Dinosaur`                   |
| :------------------------------------------------------------------: | :----------------------------------------------------------------: |
| ![Aeroplane to FlickLegs SLERP](docs/assets/Aeroplane_FlickLegs.gif) | ![Aeroplane to Dinosaur SLERP](docs/assets/Aeroplane_Dinosaur.gif) |

Note that while `Aeroplane` ↔ `FlickLegs` blends relatively smoothly, `Aeroplane` ↔ `Dinosaur` exhibits sharp autoregressive switching and path-dependent hysteresis. See [LIMITATIONS.md](LIMITATIONS.md) for a full quantitative breakdown.

---

## Setup

```bash
git clone --recursive https://github.com/Joel-CA/walk-like-that.git
cd walk-like-that
conda env create -f environment.yaml
conda activate walk-like-that
python -m pytest -q
```

Key dependencies (`environment.yaml`): Python 3.10, PyTorch 2.5.1, NumPy `<2`, SciPy, Matplotlib, MuJoCo 3.2.7, and Weights & Biases (`wandb`). `external/CAMDM` is retained as the baseline BVH/reference submodule (`f4419ea01d7c8e844948ef6df92f265ef5012aa9`).

---

## Pretrained Checkpoint

Our verified joint **100STYLE + AMASS epoch-100** checkpoint (`epoch_0100.pt`, 78 MB, SHA-256 `3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47`) is hosted on the [`v0.1.0-preliminary`](https://github.com/Joel-CA/walk-like-that/releases/tag/v0.1.0-preliminary) GitHub Release. It includes model weights, training configuration, skeleton metadata, and Adam optimizer state (so you can run inference or resume/fork training).

Download and verify its SHA-256 checksum into `checkpoints/epoch_0100.pt`:

```bash
python scripts/download_checkpoint.py
```

---

## Data Preparation

Download and preprocess the **100STYLE** BVH dataset:

```bash
# List or fetch from Zenodo, or download from https://www.ianxmason.com/100style/
python scripts/download_100style.py --list
python scripts/download_100style.py --file '<archive name from list>'

# Preprocess BVH clips into data/100style.pkl (automatically discovers Frame_Cuts.csv)
walk-like-that preprocess --input-dir data/100STYLE --output-path data/100style.pkl
```

- Raw BVHs (cm / Y-up / Z-forward) are converted to metres / Z-up / X-forward at 30 FPS (23 articulated joints, `D = 348` Eq. 6 features).
- Add `--holdout-styles Aeroplane Dinosaur` when training custom held-out splits.
- Optional **AMASS** joint training data can be fetched and converted using `scripts/download_amass.py` and `walk_like_that/data/preprocess_amass.py`.

---

## Usage

### Interactive Kinematic Viewer (with Live SLERP Blending)

Launch the real-time Matplotlib viewer with keyboard steering and interactive style interpolation:

```bash
bash scripts/live_demo.sh --style Aeroplane --style-b Dinosaur --blend 0.5
```

Or run directly with a specific checkpoint:

```bash
walk-like-that interactive \
  --checkpoint checkpoints/epoch_0100.pt \
  --data data/100style.pkl \
  --device auto
```

| Control                 | Action                                    |
| ----------------------- | ----------------------------------------- |
| `W` / `S`           | Forward / backward speed (`0–1.2 m/s`) |
| `A` / `D`           | Left / right strafe (`±0.3 m/s`)       |
| `Q` / `E`           | Turn rate (`±0.6 rad/s`)               |
| `Space`               | Zero commanded velocities                 |
| `Left` / `Right`    | Cycle Style A                             |
| `[` / `]`           | Adjust SLERP blend weight by `0.05`     |
| `P` / `R` / `Esc` | Pause, reset motion, or exit              |

### Offline Generation

```bash
walk-like-that generate \
  --checkpoint checkpoints/epoch_0100.pt \
  --data data/100style.pkl \
  --style-index 0 \
  --seconds 10 \
  --command 1 0 0.3 \
  --output runs/generated/example.npz \
  --preview
```

### External Video Style Reference (GVHMR)

To condition generation on a monocular video clip (no retraining required), see [`scripts/video_reference/README.md`](scripts/video_reference/README.md):

```bash
bash scripts/live_demo.sh --external-reference runs/my_video_style/custom.npz --style custom
```

### Training & Evaluation

```bash
# Train kinematic diffusion model (supports --wandb, --resume, --fork-from, --data-manifest)
walk-like-that train \
  --data data/100style.pkl \
  --output runs/diffusion \
  --config walk_like_that/config/config.yaml \
  --device cuda

# Train clip-disjoint style classifier & evaluate generated rollouts
walk-like-that train-classifier --data data/100style.pkl \
  --manifest experiments/reproduction/classifier_manifest_local.json \
  --output runs/reproduction/classifier.pt --epochs 20 --device cuda --cache-windows
walk-like-that evaluate --data data/100style.pkl \
  --generated runs/generated --classifier runs/reproduction/classifier.pt
```

### Physics Tracking Baseline (Experimental / Future Work)

A MuJoCo procedural spherical-joint humanoid and clipped PPO baseline are implemented under `walk_like_that/rl/`, though full-scale tracker training remains future work:

```bash
walk-like-that generate-dataset --checkpoint checkpoints/epoch_0100.pt \
  --data data/100style.pkl --output data/references --clips 800 --seconds 600 --device cuda
walk-like-that train-tracker --motions data/references --output runs/tracker.pt \
  --iterations 1000 --num-envs 8 --steps 32
python -m walk_like_that.rl.preview --motions data/references --checkpoint runs/tracker.pt
```

---

## Known Limitations & Future Work

Several open challenges identified during our reproduction audits remain left for future work (detailed in **[LIMITATIONS.md](LIMITATIONS.md)**):

1. **Abrupt latent interpolation & history lock-in**: Dissimilar pairs (e.g., `Aeroplane`/`Dinosaur`) exhibit sharp transitions (`4.2–8.5` point width) and hysteresis driven by strong autoregressive pose-history dependence (`~93 cm` wrist shift when swapping history alone); weaker pose-attention bias and `30%` history masking did not fix this.
2. **Unfinished proportional dataset-weighting ablation**: A cluster sampling ablation comparing stride `10 -> 5` and `50% -> 67.63%` AMASS probability was launched (`7/8` runs completed on cluster, `1` failed transiently) and remains to be completed and evaluated.
3. **Unseen transfer & incomplete physics RL**: Novel HumanEva / monocular-video transfer is mixed, and the MuJoCo RL tracker has not yet been trained at full scale.

---

## Repository Layout

```text
walk_like_that/       Core PyTorch package (models, data, inference, rl, evaluation, config)
scripts/              CLI wrappers, checkpoint/dataset downloaders, video reference importer
  slurm/              Slurm job templates & cluster orchestration scripts
  diagnostics/        Post-hoc interpolation, history-replay, and gradient audit scripts
  reproduction_loop/  Autonomous experiment supervisor and monitoring utilities
tests/                Unit & integration test suite
docs/                 Implementation notes, full reproduction log, curated preview assets, and archive
experiments/          Frozen protocol configs, JSON receipts, and per-study experiment reports
LIMITATIONS.md        Detailed analysis of latent-space interpolation issues and future work
LICENSE               Apache License 2.0
```

Further technical details:

- [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) — Architecture, coordinate frames, loss contract, and validation summary
- [docs/REPRODUCTION.md](docs/REPRODUCTION.md) — Full chronological reproduction log and benchmark evidence
- [docs/archive/REPRODUCTION_ACTIONS.md](docs/archive/REPRODUCTION_ACTIONS.md) — Action-by-action research journal

---

## Author, License & Citation

Maintained by **Joel Castro Hernandez** (`joel.e.castro@usc.edu`).

Released under the [Apache License 2.0](LICENSE). Based on **Walk Like This: Stylized Locomotion for Physics-Based Characters through Example-Driven Diffusion** (Aurand et al., CoRL 2026) and the [`external/CAMDM`](external/CAMDM) PyTorch reference submodule.
