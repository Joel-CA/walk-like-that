# Pose-only attention ablation on joint epoch100

**Do not adopt either weaker pose-attention setting as a blending fix.** The main Aeroplane/Dinosaur discontinuity persists, while steering-position error and toe-sliding proxies increase on average in all three style pairs. Some history gaps and sampled curve slopes improve, but the result is not a consistent quality improvement. Production inference, checkpoint weights and demo defaults remain unchanged.

Gallery: `runs/pose_attention_ablation_20261109/index.html` (six GIFs and comparison curves). [Machine-readable results](pose_attention_ablation_20261109.json). This follows the [training conditioning audit](CONDITIONING_AUDIT_20261109.md).

## Frozen protocol

Final joint epoch100 checkpoint, SHA256 `3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47`. Pose-history key bias: baseline −1, alternatives −1.5 and −2. Motion-difference key bias remains −1; style bias remains +2. A temporary transformer pre-hook changes only the pose-history key columns. The same additive matrix reaches every layer/head. Changing any key bias can renormalize attention across all keys; unchanged bias values do not mean unchanged attention probabilities.

Three seen-style pairs: Aeroplane/Dinosaur, Aeroplane/Zombie, Dinosaur/Zombie, each using centered 150-frame FW references. Three seeds: 2026, 2027, 2028.

- Independent blend grid: B weights 0, 0.25, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 1.00. Each rollout starts from the same Neutral FW history and runs four seconds at 0.8m/s forward. 243 scored rollouts.
- Steering/history check: four-second baseline warmups generate endpoint A/B starting states, shared exactly across all attention settings. Hold a fixed 60% B latent for eight seconds: two seconds forward 0.8m/s; two seconds forward with +0.6rad/s yaw; two seconds with −0.6rad/s yaw; two seconds forward 0.4m/s plus lateral 0.2m/s. 54 scored rollouts, 18 shared warmups.
- Reset the full CPU RNG before every scored rollout. Every bias variant must consume the same random stream for each case/seed/weight/history. Commands, starting states and references are paired; generated histories, controller corrections and conditioned trajectories may diverge as part of the autoregressive response.
- Nine full baseline controls (one per case/seed at 60% B) compare every returned tensor and RNG state with the uninstrumented rollout.

## Measurements and limitations

Blending uses the final-two-second mean heading-local pose projected onto the **baseline's** A→B endpoint-pose axis. Projection is not style accuracy, probability, or a required paper metric. The largest sampled finite-difference slope describes the observed grid, not an exact switching threshold; coarse intervals may hide other sharp changes. Own-endpoint normalization and pure-endpoint drift/span are reported separately to avoid mistaking style collapse or endpoint changes for smoother interpolation.

The history gap compares the final-two-second heading-local mean poses after A/B warmups during steering. It can shrink because both trajectories settle into the same endpoint; it is not by itself evidence of good blending. Means can obscure gait phase differences.

Steering position/yaw error uses the unbounded integrated user-command path, after discarding the first second of each scored rollout. Continuity reports root-relative acceleration and p95 displacement at call boundaries over the full rollout. These are kinematic proxies, not physical stability. Foot motion includes unconditioned ankle horizontal displacement and toe-joint sliding selected by a 2cm height threshold, with contact coverage and undefined cases. It is not the paper's heel metric; lower contact coverage can make a sliding mean misleading.

All clips are development diagnostics on seen named styles, not final-test or author-score comparisons. The live demo uses different reference windows and retained history, so these results do not claim an exact match to the user's observed 80% switching point.

## Results

The following are means across three seeds; steering quality also averages the two starting histories. Toe sliding instead pools contact transitions across those clips. Gap means are final-two-second heading-local mean-pose differences in the eight-second steering experiment.

| Style pair | Pose bias | Largest sampled curve slope | History gap (cm) | Steering position error (cm) | Seam step p95 (cm) | Toe sliding (cm/contact-frame) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aeroplane / Dinosaur | -1.0 | 15.82 | 2.364 | 1.253 | 1.989 | 1.132 |
| Aeroplane / Dinosaur | -1.5 | 15.89 | 0.179 | 1.293 | 2.054 | 1.229 |
| Aeroplane / Dinosaur | -2.0 | 15.33 | 0.042 | 1.303 | 2.236 | 1.294 |
| Aeroplane / Zombie | -1.0 | 5.17 | 0.084 | 1.374 | 1.994 | 2.118 |
| Aeroplane / Zombie | -1.5 | 4.58 | 0.042 | 1.519 | 1.963 | 2.183 |
| Aeroplane / Zombie | -2.0 | 4.09 | 0.048 | 1.618 | 2.123 | 2.236 |
| Dinosaur / Zombie | -1.0 | 4.12 | 0.002 | 1.057 | 1.624 | 1.689 |
| Dinosaur / Zombie | -1.5 | 3.72 | 0.017 | 1.178 | 1.773 | 1.800 |
| Dinosaur / Zombie | -2.0 | 3.81 | 0.002 | 1.270 | 2.132 | 1.816 |

### The original sharp blend remains

For Aeroplane/Dinosaur, moving from 55% to 60% Dinosaur changes the mean-pose projection as follows (0 = baseline Aeroplane endpoint, 1 = baseline Dinosaur endpoint):

| Pose bias | 55% Dinosaur | 60% Dinosaur |
| --- | ---: | ---: |
| -1.0 | 0.107 | 0.898 |
| -1.5 | 0.109 | 0.904 |
| -2.0 | 0.124 | 0.891 |

This is essentially the same abrupt transition at all three settings. The mean maximum sampled slope is 15.82, 15.89 and 15.33 respectively; after normalizing each variant to its own endpoints it is 15.82, 16.12 and 15.75. Thus the small raw-slope reduction at −2 is not compelling evidence of smoother blending.

Aeroplane/Zombie has a more gradual response: maximum sampled slope decreases 5.17→4.58→4.09. Dinosaur/Zombie decreases 4.12→3.72→3.81. These are modest, pair-dependent improvements, not a general resolution of endpoint-like behavior. Intermediate posture need not be linear in latent weight; the straight plot guide is not a claim about the paper's required output.

### Reduced starting-history dependence is insufficient

Aeroplane/Dinosaur's late gap decreases from 2.364cm to 0.179cm and 0.042cm, but its independent blend curve still jumps toward the Dinosaur endpoint. Convergence from different starting histories can mean reaching the same endpoint, rather than producing a better intermediate style.

The other two pairs already have baseline late gaps below 0.1cm in this steering protocol. Dinosaur/Zombie's change from 0.002cm to 0.017cm at −1.5 would look large as a ratio but is tiny in absolute terms; it is not a material regression comparable to centimeter-scale changes. The quality plot therefore uses tracking/continuity/foot ratios and leaves history gaps in the absolute-value table.

### Motion-quality tradeoffs

Mean steering-position error rises in all three pairs, from baseline 1.06–1.37cm to 1.18–1.52cm at −1.5 and 1.27–1.62cm at −2. These are small absolute changes; do not describe the policy as unstable on that evidence. Acceleration RMS increases for all three pairs. Boundary-step p95 increases except for a slight Aeroplane/Zombie reduction at −1.5; boundary-acceleration p95 increases in all three pairs.

Toe sliding increases for every pair in both the straight grid and the steering experiment. In steering, contact occupancy stays substantial (about 41–58%), and no clip lacks contact measurements. These remain generated toe-height proxies, with all their geometry/contact-selection limitations. Ankle displacement increases slightly in most cases; it is not a contact-conditioned skating measure.

Pure-endpoint mean-pose drift is approximately 0.52–0.67cm at −1.5 and 0.88–1.21cm at −2. Endpoint pose-span ratios remain about 0.97–1.01 across variants. This does not look like wholesale endpoint collapse, but neither setting preserves identical pure-style output.

## Decision and next recommendation

Retain pose/difference biases **−1/−1** and style bias **+2** in the baseline/demo. Neither tested variant fixes the primary discontinuity, and neither consistently improves the quality checks. Do not promote −1.5 merely because it reduces history dependence with smaller costs than −2. These controls also do not prove that motion differences are responsible: those inputs were deliberately retained.

Stop broad attention-strength sweeps for now. The next useful step is the outstanding **training-mode gradient/outlier check** from the conditioning audit: inspect the CMU/43/43_03 example, reproduce masked versus unmasked gradients with controlled dropout, and compare representative training-only clips before interpreting the AMASS gradient imbalance.

If that check is clean, prepare a bounded, separately versioned training ablation with a matched unchanged control to test stronger history masking. A candidate comparison is the paper's 15% against 30%, with the same starting checkpoint, update budget, data order and evaluation inputs. This is a research deviation from the paper, not a correction or automatically a closer reproduction; smooth blending is not guaranteed. Freeze the acceptance checks before submission and keep the original checkpoint as the research baseline. No training is launched by this experiment, and no further unchanged 100-epoch run is justified by these results.

## Validation and reproduction

- **297 scored rollouts + 18 shared warmups**, 315 finite NPZ archives. Each scored archive is checksum-verified; latent norms and feature shapes validate.
- **Nine exact baseline controls** compare every returned tensor and the final RNG state against uninstrumented inference.
- **297 attention/RNG checks** verify expected denoising-call counts and pairing; independently compared saved RNG states across all 99 groups of three variants.
- **Five focused tests passed**, including pose-only key changes in every transformer layer, unchanged baseline sampling, RNG equality, cleanup on exceptions, rejection of unexpected incoming bias settings and existing additive-attention/history-component behavior.
- **Six GIFs**, 30 frames each, fully decoded; plot and representative GIF frames visually inspected. All gallery links resolve.
- No cluster job, training update, model/default change or physical simulation performed.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl PYTHONPATH=. \
.envs/walk-like-that/bin/python -m walk_like_that.evaluation.pose_attention_ablation \
  --checkpoint runs/joint_final_20261109/checkpoints/epoch_0100.pt \
  --data data/100style.pkl --output runs/new_pose_attention_ablation
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/walk-mpl \
.envs/walk-like-that/bin/python scripts/diagnostics/pose_attention_report.py runs/new_pose_attention_ablation
```
