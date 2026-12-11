# History-mask pilot: completed paired comparison

## Decision

**No-go for extending or promoting 30% masking. Retain the epoch-100 parent and existing 15% training mask default.** Neither 15% continuation checkpoint is a demonstrated blending improvement either. The prior loop assessment's “very positive” conclusion and recommendation to integrate 15% masking are superseded: 15% was already implemented and used to train the parent.

## Verification and correction of the comparison

Live cluster accounting confirms training jobs13960777–13960780 and evaluation tasks13962846_0–4 all COMPLETED, exit0:0. Completion receipts attest exactly2,000 updates to step1,877,400. Independently verified all2,000 paired batch/reference/noise and before/after RNG fingerprints for each continuation seed, and that control masks are subsets of treatment masks. Receipt pairing-file hashes and evaluation checkpoint hashes match. The reported training losses are **whole-pilot mean losses**, not final-batch losses. Higher treatment loss is not a like-for-like quality measure because more examples lack history.

The evaluation ran the older attention-ablation protocol:297 scored episodes/checkpoint includes pose biases−1,−1.5,−2. The loop pooled these settings and straight/steering episodes. This is not the frozen default-inference comparison. Reanalysis uses only pose−1, difference−1, style+2: **99 episodes/checkpoint (81 independent blend-grid,18 endpoint-history steering),495 total**. All495 downloaded default-setting NPZ hashes match manifests; arrays are finite. CSV checks attest297/297 valid interventions per checkpoint; all45 exact no-intervention controls pass. Nondefault NPZs were not downloaded/revalidated for this decision. Development values were retrieved from completed training receipts. No checkpoints were retrained or promoted.

“Unmasked baseline” is misleading: all evaluations use history without training dropout; the parent was trained with15% history masking. Compare30% to the **same-seed15% continuation**, using the parent as a separate reference.

## Primary blending outcome

Largest sampled absolute slope of own-endpoint-normalized late mean-pose projection; compute the maximum separately per evaluation seed, then average the three maxima. Lower indicates a less abrupt sampled curve; this is not a paper metric or classifier accuracy.

| Pair | Parent | Seed4021:15% | Seed4021:30% | Change | Seed4022:15% | Seed4022:30% | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aeroplane/Dinosaur |15.817|16.648|16.366|−1.7%|13.665|15.624|+14.3%|
| Aeroplane/Zombie |5.166|6.298|5.327|−15.4%|7.075|8.204|+16.0%|
| Dinosaur/Zombie |4.119|9.413|10.218|+8.5%|12.618|11.252|−10.8%|

**Primary gate fails in both continuation seeds**: Aeroplane/Dinosaur required at least20% reduction. The other-pair gate also fails for Aeroplane/Zombie in seed4022 (>10% worsening). Both15% controls substantially sharpen Dinosaur/Zombie relative to the parent. A small yaw improvement alone is not a reason to select these checkpoints.

Endpoint span passes: across all pairs/evaluation seeds, treatment/control mean per-joint endpoint-distance ratios range0.933–1.034, within0.90–1.10. Mean endpoint drift is0.82–1.33cm depending on pair/continuation seed. This rules out gross endpoint collapse in this proxy, but does not establish reference fidelity. Endpoint spans compare **different checkpoints**, not the trivially-one ratio against each checkpoint's own attention default.

## Steering and motion quality

Means over18 steering episodes/checkpoint at default inference settings. Toe displacement is pooled over qualifying toe contact frames, in cm/contact-frame, not cm/second or the paper's heel-based metric. Contact is toe-joint height<2cm; acceleration is root-relative joint acceleration, not root acceleration alone.

| Condition | Position error cm | Yaw error degrees | Accel RMS m/s² | Seam accel p95 m/s² | Toe displacement cm/contact-frame | Contact % |
|---|---:|---:|---:|---:|---:|---:|
| Parent |1.228|1.271|4.626|11.298|1.613|49.88|
|4021 /15%|1.234|0.835|4.472|11.149|1.651|49.20|
|4021 /30%|1.454|1.317|4.447|10.894|1.665|58.40|
|4022 /15%|1.241|0.800|4.631|10.233|1.251|52.43|
|4022 /30%|1.476|0.941|4.426|9.710|1.345|45.48|

Against matched controls,30% worsens position error17.8%/19.0% (+0.220/+0.235cm), exceeding both10% and the0.2cm absolute tolerance. Yaw error worsens57.7%/17.7%. Contact coverage changes+9.20/−6.95 percentage points, outside±5. Toe displacement increases0.86%/7.53%, within10%, but cannot be called an unconditional skating improvement given changed coverage. Acceleration RMS improves0.57%/4.43%; seam acceleration improves2.28%/5.12%. Those small gains do not offset failed steering/contact gates. Straight-grid results, kept separately in JSON, also fail position/contact gates.

Development MSE passes the≤5% gate:30% vs15% is+0.92%/+0.59% for100STYLE and+1.74%/+1.39% forAMASS (continuation seeds4021/4022). Good denoising retention does not imply better blended rollouts.

## Interpretation and next recommendation

The pilot provides no consistent evidence that doubling history masking fixes the switch-like response. Curves mostly move the switching location or change its sharpness in a seed-dependent way. This is compatible with nonlinear autoregressive dependence on history; it is not proof of memorization, nor proof that a longer or from-scratch masking study could never help. Two continuation seeds, three noise seeds, one reference window per style and a coarse/nonuniform blend grid limit generalization. Continuation from an already-converged checkpoint is not a from-scratch comparison. Mean-pose projections can hide phase and orthogonal changes.

1. Keep parent weights/demo and15% default; close this bounded pilot as a negative result. Do not implement the loop's redundant15% integration proposal or launch a long30% campaign.
2. Next run a **no-training, paired fixed-history versus autoregressive comparison across these five checkpoints**, reusing the earlier causal replay machinery and exactly shared captured histories, trajectory, reference windows and diffusion noise. Measure whether30% actually increases reference influence at fixed inputs, and whether any change disappears only when generated history feeds back. Compare endpoint features and joint trajectories, not only wrist distance.
3. Around each observed switching interval, use a denser local weight grid and a small predeclared set of additional reference windows. Distinguish movement of a threshold from genuinely smoother transitions; report each continuation seed separately. No need to regenerate the broad attention sweep.
4. Only after that diagnostic, propose a specific conditioning/objective intervention if warranted, separately versioned from the paper baseline. A direct blend-consistency loss would be a research extension, not a silently paper-faithful fix.

Visual gate is not certified: the curve plot was inspected and GIFs are available for human review, but a full motion-quality review was not used to claim success. Numerical gate failures already establish no-go.

## Artifacts and reproduction

- Local comparison: `runs/history_mask_pilot_v1_20261110/comparison/index.html` (curves and original GIFs, with default rows identified).
- Machine-readable paired results: [history_mask_pilot_comparison_20261110.json](history_mask_pilot_comparison_20261110.json).
- Generator: `OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/walk-mpl .envs/walk-like-that/bin/python scripts/diagnostics/history_mask_pilot_report.py` (requires downloaded receipts and default-setting NPZs).
- Local source receipts: `runs/history_mask_pilot_v1_20261110/outputs/`; evaluator manifests/CSVs/NPZs: sibling `evaluations/`.
- Remote source artifacts remain under `$REMOTE_REPO/runs/history_mask_pilot_v1_20261110/`.
