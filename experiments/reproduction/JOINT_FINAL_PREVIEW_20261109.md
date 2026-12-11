# Final joint checkpoint comparison — 2026-11-09

Review page: `runs/joint_final_20261109/index.html`.

**Epoch100 is complete and verified. Visual transfer is still mixed, despite lower denoising error.** The page compares reference / 100STYLE-only epoch100 / joint epoch34 / joint epoch100 for seen styles, novel HumanEva references, and the personal chicken-walk clip. Both common-Neutral and reference-matched starting histories are available.

## Checkpoint and matched conditions

- cluster job **13771708**: independently rechecked `COMPLETED`, exit `0:0`, elapsed `21:39:59`. Campaign final review accepted completion of the authorized training schedule.
- Joint epoch100: **1,875,400 updates**. Remote and downloaded checkpoint SHA256: `3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47`.
- Local weights: `runs/joint_final_20261109/checkpoints/epoch_0100.pt`; original remote path `$REMOTE_REPO/runs/partition_v3_resume_e11_20_20261101/train/epoch_0100.pt`.
- Same references, seed **20261103**, forward command **0.8 m/s**, attention **+2/−1**, and starting histories as the November3 comparison. Eight-second rollouts; GIFs display seconds4–8 at real-time speed. Reference phases are not aligned with generated phases.
- Seen styles: Aeroplane, Dinosaur, Zombie, using reserved 100STYLE development clips.
- Unseen reference clips: HumanEva S1 Box_1, Jog_1, Gestures_1, from a collection absent from joint training. These are not guaranteed unseen semantic motion categories. All named 100STYLE classes were trained.
- Chicken: the same previously inspected GVHMR-derived custom reference; retained original video/pose comparison on the page.
- Earlier trajectories and their metrics are reused byte-for-byte. Final trajectories and both development evaluations are newly computed. The manifest records final checkpoint identity and hashes of reused reference/trajectory/score files.

The two final models both have 100 epochs and equal counts of 100STYLE training samples, but joint training also sees AMASS and has twice as many optimizer updates. This is not a compute-matched dataset ablation.

## Fixed development probes

| Model | 100STYLE MSE | AMASS MSE |
| --- | ---: | ---: |
| 100STYLE-only epoch100 | 0.00260605 | 0.02278474 |
| Joint epoch34 | 0.00317631 | 0.00469015 |
| Joint epoch100 | 0.00294209 | 0.00440264 |

Epoch34→100 improves 100STYLE denoising MSE **7.4%** and AMASS **6.1%**. Relative to the 100STYLE-only baseline, final joint AMASS MSE is **80.7% lower**, while 100STYLE MSE remains **12.9% higher**. Local final scores reproduce recorded cluster values within `1e-8`. These are denoising scores, not style-classification accuracy, FID, or physics performance.

## What to look for in the GIFs

Seen-style signatures remain distinguishable. Against epoch34, some posture components improve while others regress: Aeroplane wrist spacing and knee flexion are closer to this reference; Zombie wrist spacing and knee flexion improve but forward lean decreases; Dinosaur wrist spacing improves but forward lean moves farther from the reference.

HumanEva transfer remains more differentiated than the 100STYLE-only baseline in the selected examples. Gestures moves closer on wrist spacing, torso lean and knee flexion. Box moves farther from its reference on those measures compared with epoch34. Jog has closer arm spacing and torso lean, but substantially less knee flexion. A fixed walking command of 0.8m/s limits interpretation of a jogging reference's leg behavior.

Chicken remains imperfect:

| Model / reference | Wrist spacing (m) | Forward lean (degrees) | Knee flexion (degrees) |
| --- | ---: | ---: | ---: |
| Reference | 0.573 | 27.162 | 55.111 |
| 100STYLE-only epoch100 | 0.341 | 27.411 | 41.417 |
| Joint epoch34 | 0.564 | 15.363 | 42.805 |
| Joint epoch100 | 0.360 | 21.407 | 41.222 |

Final forward lean improves over joint34, but wrist spacing regresses markedly and crouch remains insufficient. More training did not uniformly improve imitation of the custom style. Common versus matched history gives nearly identical late chicken statistics (lean differs by about0.056 degrees); the discrepancy is not resolved by merely initializing in the reference posture.

These are descriptive posture averages over generated seconds4–8 versus a four-second reference, not phase-aligned reconstruction errors. One reference/seed per case cannot establish general memorization, broad generalization, or a definitive ordering of checkpoints. Inspect the motion over time alongside the tables.

## Artifacts and validation

- **14 newly generated rollouts**, plus28 reused comparator trajectories: **42 finite arrays of shape240×348**, seven reference arrays of shape120×348.
- **Six GIFs**, each60 frames; all frames decoded successfully. Representative frames were visually inspected for all three common-history groups.
- All HTML links resolve, reused input hashes match, and final configuration/skeleton/joint partition match epoch34. Checkpoint model tensors are finite.
- `metrics.csv`, `manifest.json`, `validation.json`, full trajectory NPZs, and per-clip development reports are retained in the output directory. Original model/data/video blobs remain ignored by git.

Reproduce with:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl PYTHONPATH=. \
  .envs/walk-like-that/bin/python scripts/diagnostics/joint_final_preview.py \
  --checkpoint runs/joint_final_20261109/checkpoints/epoch_0100.pt \
  --output runs/joint_final_20261109 --device cuda
```

No training settings changed or new cluster job submitted. Completion of this training schedule does not complete the paper's physics stage or establish published-score reproduction.
