# Known Limitations and Future Work — Walk Like That

This preliminary publication of **Walk Like That** (our open-source PyTorch reproduction of *Walk Like This*) freezes our baseline at the **joint 100STYLE + AMASS epoch-100 kinematic diffusion checkpoint** (`epoch_0100.pt`, 1,875,400 updates, SHA-256 `3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47`). While single-style locomotion, steering control, and causal streaming work reliably, systematic diagnostics uncovered several open challenges in latent-space style interpolation, unseen-style generalization, and full-stack physics tracking that remain for future work.

---

## 1. Abrupt Latent-Space Interpolation and History Lock-In

When interpolating between two unit-normalized encoded style latents (`z_A`, `z_B` on the unit sphere) via spherical linear interpolation (SLERP) at weight `w ∈ [0, 1]`, dissimilar style pairs do not transition smoothly with respect to `w`. Instead, autoregressive rollouts exhibit sharp, switch-like transitions and path-dependent hysteresis.

![Dense fixed-history vs autoregressive blend curves](docs/assets/dense_curves.png)
*Dense 40–90% Dinosaur sweep on Aeroplane/Dinosaur across three reference clips (FW, SW, TR1) and three noise seeds. Rows 1–3 hold the input history fixed (Neutral, parent 55%, parent 85%); Row 4 runs autoregressive rollout.*

### Key Diagnostic Findings

1. **Non-linear, switch-like transitions in rollout (`Aeroplane` ↔ `Dinosaur`)**:
   - Under fixed-history full diffusion, pose features change more gradually with blend weight `w` (e.g., on `Aeroplane`/`Dinosaur` FW, mean wrist spacing shifts `0.733 m -> 0.637 m` from 55% to 60% Dinosaur).
   - During autoregressive rollout, feedback amplifies small differences into endpoint-like switching (`1.296 m -> 0.501 m` over the same 55% → 60% bracket), with measured 10–90% transition widths of only **4.21–8.51 percentage points** on the epoch-100 baseline ([`MASK_DENSE_RESULTS_20261110.md`](experiments/reproduction/MASK_DENSE_RESULTS_20261110.md), [`JOINT_BLEND_DEBUG_20261109.md`](experiments/reproduction/JOINT_BLEND_DEBUG_20261109.md)).
   - Transitions are pair-dependent: `Aeroplane`/`FlickLegs` blends comparatively smoothly around midpoints, whereas `Aeroplane`/`Dinosaur` shows sharp jumps and strong ascending vs. descending hysteresis.

   ![100STYLE-only vs Joint100 fixed-history vs late rollout response](docs/assets/old_vs_joint_response.png)
   *Mean wrist spacing across Dinosaur SLERP weight `w ∈ [0, 1]` comparing fixed-history full diffusion against late autoregressive rollout (seconds 1–4) for both 100STYLE-only and Joint100 checkpoints.*

   ![Published pair Aeroplane/Dinosaur SLERP sweep](docs/assets/Aeroplane_Dinosaur.gif)
   *`Aeroplane` (0%) → `Dinosaur` (100%) SLERP rollout comparison across independent Neutral starts, ascending slider sweeps, and descending slider sweeps.*

2. **Strong autoregressive dependence on pose history**:
   - Controlled causal-replay interventions—holding style latent, trajectory command, and diffusion RNG identical while swapping only the 10-frame past history—show that history alone shifts predicted wrist spacing by **92.68–93.74 cm** near the switching boundary (along with 17.3–23.6° knee flexion and 9.0–10.0° forward lean changes) ([`JOINT_BLEND_DEBUG_20261109.md`](experiments/reproduction/JOINT_BLEND_DEBUG_20261109.md)).
   - Factorial isolation between past pose tokens and past motion-difference tokens shows the effect is driven almost entirely by **pose-history tokens** (~−93 cm contribution) rather than motion-difference tokens (<0.05 cm) ([`JOINT_HISTORY_COMPONENTS_20261109.md`](experiments/reproduction/JOINT_HISTORY_COMPONENTS_20261109.md)).
   - Even at an 80% Dinosaur latent, supplying an Aeroplane-like 55% history keeps wrist spacing near Aeroplane-like levels (`0.671–0.876 m` vs. `0.345–0.361 m`).

3. **Ruled-out code/inference causes**:
   - Code and protocol audits confirmed that unit-normalized SLERP (`walk_like_that/inference/style_interpolation.py`), overlap blending (`walk_like_that/inference/rollout.py`), velocity correction, and causal streaming cadence (17-frame nominal stride, 10-frame early trigger on command change) do not explain the sharp switching ([`INTERPOLATION_PROTOCOL_AUDIT_20261110.md`](experiments/reproduction/INTERPOLATION_PROTOCOL_AUDIT_20261110.md), [`LIVE_SCHEDULER_FIGURE3_20261110.md`](experiments/reproduction/LIVE_SCHEDULER_FIGURE3_20261110.md)).
   - Note that the paper itself presents Figure 3 interpolation qualitatively and does not define a quantitative blend-linearity objective or target transition width.

### Tested Mitigations That Did Not Resolve the Issue

| Intervention | Protocol & Scope | Outcome |
| --- | --- | --- |
| **Weaker pose-history attention bias** (`-1 -> -1.5, -2`) | 297 scored rollouts across 3 pairs × 3 seeds ([`POSE_ATTENTION_ABLATION_20261109.md`](experiments/reproduction/POSE_ATTENTION_ABLATION_20261109.md)) | `Aeroplane`/`Dinosaur` still jumps at 55→60% (`0.107 -> 0.898`, `0.109 -> 0.904`, `0.124 -> 0.891`); steering position error and toe sliding increase across all pairs. Retained default `-1`. |
| **Stronger training history masking** (`0.15 -> 0.30`) | 2,000-update paired continuation across seeds 4021 & 4022 ([`HISTORY_MASK_PILOT_COMPARISON_20261110.md`](experiments/reproduction/HISTORY_MASK_PILOT_COMPARISON_20261110.md)) | Failed predeclared ≥20% slope reduction gate in both seeds (−1.7% / +14.3% on `Aeroplane`/`Dinosaur`) and degraded steering position error (+17.8% / +19.0%) and yaw error (+57.7% / +17.7%). Retained `0.15` default. |

---

## 2. Dataset Sampling Weighting & Equal-Stride Ablation (Unfinished)

Under our joint training schedule (`epoch_0100.pt`), 100STYLE uses stride 5 (300,053 windows, 14.04 hours) while AMASS uses stride 10 (316,088 windows, 31.68 hours) with 50/50 source sampling—meaning each 100STYLE window is sampled ~2.09× as often as each stride-5 AMASS window (proportional-to-windows at equal stride 5 would be 67.63% AMASS / 32.37% 100STYLE).

- A controlled 4-arm × 2-seed (10,000-update) sampling ablation (`SAMPLING_ABLATION_V1.md`) was designed and dispatched to the GPU cluster (`experiments/reproduction/SAMPLING_ABLATION_V1.md`).
- **Status at preliminary freeze**: 7 of 8 jobs (`seed5021_A..D`, `seed5022_A,B,D`) finished on cluster while `seed5022_C` failed after 52s with a transient CUDA busy/unavailable error (`RuntimeError: CUDA-capable device(s) is/are busy or unavailable`), and the checkpoints/metrics have not yet been retrieved or evaluated locally.
- **Future work**: Re-run `seed5022_C`, pull all 8 runs from cluster, evaluate against the predeclared criteria in [`experiments/reproduction/SAMPLING_ABLATION_V1.md`](experiments/reproduction/SAMPLING_ABLATION_V1.md), and if warranted, run a full from-scratch paired training comparison with proportional AMASS weighting or explicit latent-space smoothness/mixup regularization.

---

## 3. Unseen Style Transfer & Generalization Limits

- Joint 100STYLE + AMASS training (`epoch_0100.pt`) reduces AMASS development denoising MSE by **80.7%** relative to the 100STYLE-only baseline (`0.022785 -> 0.004403`), while 100STYLE denoising MSE is **12.9%** higher (`0.002606 -> 0.002942`) ([`JOINT_FINAL_PREVIEW_20261109.md`](experiments/reproduction/JOINT_FINAL_PREVIEW_20261109.md)).
- Note that all 100 named 100STYLE classes were included in this checkpoint's training split; unseen-style tests use held-out HumanEva clips (`Box`, `Jog`, `Gestures`) and external monocular video references (GVHMR-extracted), including the default **"Chicken Dance"** demo clip (completely unseen during training).
- Transfer quality on novel references remains mixed (e.g., partial posture transfer, reduced knee crouch, and weakened unseen style expression during turning maneuvers at default CFG `w_s = 2.0`).

---

## 4. Physics Tracking, Embodiment, and Evaluation Proxies

- **Physics RL tracker**: `walk_like_that/rl/` implements and unit-tests a MuJoCo procedural spherical-joint humanoid and clipped PPO tracking baseline, but full multi-thousand-environment GPU RL training, terrain curriculum, domain randomization, and sim-to-real hardware deployment (e.g., Unitree G1) have not been executed or validated.
- **Evaluation metrics**: Style accuracy and FID rely on our own clip-disjoint convolutional classifier (`89.63%` test macro accuracy at epoch 16; [`CLASSIFIER_RESULTS.md`](experiments/reproduction/CLASSIFIER_RESULTS.md)), and foot-sliding metrics use ankle/toe joint proxies rather than ground-truth heel markers or physical contact forces. Scores are diagnostic internal measures and not directly comparable to the paper's reported tables.

---

## Summary of Future Research Directions

1. **Smooth latent interpolation**: Investigate explicit interpolation/consistency objectives (e.g., latent mixup, midpoint adversarial/classifier smoothness, or pose-history dropout schedules during continuation/from-scratch training) to decouple autoregressive history lock-in from SLERP traversal.
2. **Complete dataset-balancing evaluation**: Finish and evaluate the cluster sampling ablation (`seed5022_C` + full 8-arm comparison) to test whether proportional AMASS weighting reduces style-latent sharpness and improves unseen transfer.
3. **Physics tracking stage**: Generate large-scale transition reference datasets from the kinematic generator and train/evaluate the physics-based RL tracker at scale.
