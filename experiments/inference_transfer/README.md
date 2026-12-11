# Inference transfer check — 2026-10-22

The tiny-set experiments learned their denoising targets, but sampling with attention biases (+2,-1) was substantially worse than (0,0) after memorization. This experiment tests whether that effect transfers to full-data checkpoints and contexts outside tiny-set fine-tuning before selecting another training intervention.

## Fixed inputs and comparisons

`inputs.json` records the immutable source paths and SHA-256 checksums for four checkpoints. The two production candidates are the existing epoch-29 control (velocity weight 0.1) and velocity-0.03 models. The two diagnostic models are the full-loss and reconstruction-only tiny-set models after 2,000 updates. Diagnostic checkpoints retain epoch-26 source metadata; they are not full-data epoch-29 models.

Each checkpoint uses four inference settings: (style bias, past bias) = (0,0), (2,0), (0,-1), and (2,-1). Zero bias retains style conditioning. We hold sampling noise, targets, histories and references fixed across settings.

`probes.json` specifies 16 native-command block cases in Neutral and Zombie: three memorized windows, three separate windows in the same forward-walking clip, and two windows in a backward-walking clip per style. Additional windows exclude both the tiny-set target and reference intervals. “New” here means outside tiny-set fine-tuning, not unseen in full-data pretraining. Every case uses three seeds, matched/common Neutral history, and matched/opposite-style reference: 192 predictions per setting, 768 per checkpoint. Exact frame-aligned errors apply only to matched history plus matched reference. Counterfactual conditions measure reference-relative pose and sensitivity to reference swaps; these are diagnostic proxies, not style classification accuracy.

The two production checkpoints also run the unchanged `experiments/lr_refinement/manifest_carc.json` benchmark at every setting, with velocity correction enabled: 96 rollouts per setting, 384 per checkpoint, including seen and held-out styles. Diagnostic checkpoints only receive block probes. This avoids treating two-style memorization as evidence of generalization.

## Decision rule declared before results

Compare each alternative with (+2,-1) on the same checkpoint. Require at least 15% lower held-out/common-history pose-mean error, with position drift, heading error, sliding and bone error no more than 10% worse; contact fraction must remain within 0.05, and neither held-out style's pose error may worsen. Additionally, Neutral and Zombie common-history drift, heading error and sliding must each stay within 10% of baseline. These development proxies require visual review for distortions, style expression and transitions.

An alternative must qualify on **both production checkpoints**. If several do, rank by the average of their pose errors divided by their respective checkpoint baselines. If none qualify, retain (+2,-1). The diagnostic checkpoints cannot select production settings. The evaluator records decisions but does not change application defaults.

## Execution and outputs

`scripts/slurm/inference_transfer.slurm` submits three array tasks, capped at two concurrent GPUs, each requesting one V100, four CPUs, 32 GB and one hour:

| Task | Checkpoints | Predictions | Full rollouts | GIFs |
| --- | --- | ---: | ---: | ---: |
| 0 | Control epoch 29 | 768 | 384 | 8 |
| 1 | Velocity 0.03 epoch 29 | 768 | 384 | 8 |
| 2 | Both tiny-set checkpoints, sequentially | 1,536 | 0 | 8 |

Total: 3,072 block predictions, 768 rollouts, 24 GIFs and four W&B runs. Runtime should be much shorter than a training job because these tasks only perform inference. The wall limit is a ceiling, not an expected runtime.

Every task verifies source hashes, dataset hash, all checkpoint hashes/metadata, and case bounds, then runs the regression tests including CUDA tests. Source and input copies live in a new isolated cluster snapshot. Each checkpoint writes its own `result.json`, per-setting reports/NPZ predictions and GIFs. Metrics and every comparison GIF are logged to W&B under `transfer-<checkpoint>-<array ID>`. Local submission/provenance records live in `runs/carc/inference_transfer/`.

## Dependent training comparison

After interpreting these results, use one fixed evaluation setting for a bounded velocity-weight-0.05 comparison from the same epoch-26 source to epoch 29, initially with continuation seeds 2027 and 2028. `velocity_005.yaml` prepares the model/loss configuration; the launch must still pass the continuation seed explicitly. Reuse the matching velocity-0.1/0.03 controls only when their evaluation settings match; otherwise re-evaluate them. Retain the prior training gate of at least 10% pose-error improvement and its per-style/control/sliding guardrails; inspect epoch preview GIFs and reject the heading/sliding regressions seen in the 0.03 replication. This training is conditional on the transfer review and is not submitted with the inference array.
