# Joint-training visual progress — 2026-11-03 Pacific

User requested current checkpoint evaluations on seen styles, unseen references and the personal chicken-walk clip. Generated a local review page at `runs/joint_progress_20261103/index.html`, with six GIF grids, 42 eight-second rollouts, posture/controller/FK measurements, recorded development curves and source/checkpoint provenance. Training and campaign state were not changed.

## Controlled comparison

Epochs **10, 20 and 34** (34 was the latest completed checkpoint when selected); immutable files were copied from the active NFS campaign and hashes matched cluster:

- 10: `cc0c022001ae90789fb31d7dc08c2a946b75884f67d622046d298f59cc618aff`
- 20: `846d25a19fad44ffcdad0364232e0b199e028b56c9504fd0747bf2210ba0e637`
- 34: `aa4ea586e4e04f3baa93c6b39940a44df7b5b91c3e709d39198fe21252a38f15`

All checkpoints retain identical joint-training provenance. Fixed random seed 20261103, 0.8 m/s forward command, (+2,-1) attention, same references and two history conditions: common Neutral development history versus each reference's own initial history. GIF columns are reference / epoch10 / epoch20 / epoch34. Generated panels show seconds 4–8, after the startup transient; reference panels show the four-second conditioning clip, not a synchronized target. Full eight-second trajectories are retained in NPZ files.

Seen: Aeroplane, Dinosaur, Zombie from reserved 100STYLE development clips. All100 trained every named 100STYLE style, so there is no valid unseen-label subset here. Novel references: HumanEva S1 Box_1, Jog_1 and Gestures_1, outside the six collections used by this joint run, converted with the repaired SMPL-H adapter and reanchored at the selected window's first frame. These actions may have semantic analogues in training; this is unseen-clip transfer, not proof of unseen-semantic-style generalization. Chicken uses the previously imported personal video reference and is a development example, not an untouched final test.

## Findings

| Fixed development MSE | Epoch 10 | Epoch 20 | Epoch 34 |
| --- | ---: | ---: | ---: |
| 100STYLE | 0.003901 | 0.003370 | 0.003176 |
| AMASS | 0.005338 | 0.004700 | 0.004690 |

AMASS has essentially plateaued from 20 to 34; 100STYLE improves about 5.7%. These denoising measurements do not establish rollout style fidelity.

Representative rendered frames show differentiated seen-style postures. HumanEva transfer is mixed: coarse arm configurations transfer, while jogging's leg dynamics are less similar at this fixed slow walking command. Because speed is imposed at 0.8 m/s, this alone cannot diagnose failure to reproduce jogging at a suitable command speed.

Chicken common-history posture averages, generated seconds 4–8:

| Measurement | Reference | Epoch 10 | Epoch 20 | Epoch 34 |
| --- | ---: | ---: | ---: | ---: |
| Wrist spacing, m | 0.573 | 0.370 | 0.448 | 0.564 |
| Torso forward lean, degrees | 27.16 | 23.87 | 14.40 | 15.36 |
| Knee flexion, degrees | 55.11 | 37.91 | 26.41 | 42.80 |

Epoch34 improves wrist spacing substantially and knee flexion relative to epoch20, but does not uniformly improve every feature: forward lean remains well below the reference. The model is not faithfully reproducing all aspects of the chicken pose. Common/matched histories produce similar late-window statistics; this shows limited persistence of initial-history differences in these examples, not independent proof of accurate conditioning.

Validation: 42 finite `[240,348]` rollouts; six readable 60-frame GIFs; three HumanEva reference windows reanchored to zero initial planar position; checkpoint SHA/protocol/skeleton checks; script syntax check. Inspected representative seen, unseen and chicken grid frames. Diagnostics are kinematic, not simulated physical tracking, style-classifier scores or a new paper benchmark. No training settings or checkpoint-selection policy changed.

Reproduce after downloading the pinned checkpoints and recorded curves:

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl \
  .envs/walk-like-that/bin/python scripts/diagnostics/joint_progress_preview.py \
  --output runs/joint_progress_20261103 --device cuda
```
