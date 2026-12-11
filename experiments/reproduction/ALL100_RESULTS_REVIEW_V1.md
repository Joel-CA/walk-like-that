# Frozen all100 evaluation review — 2026-10-29

**Decision: the frozen kinematic evaluation completed; full paper reproduction is not complete.** Keep epoch100 and all original outputs unchanged. Do not accept the loop's overall COMPLETE_REVIEW request yet. No additional training or allocations are proposed for immediate execution in this review.

## Verification

Fresh read-only cluster accounting confirms scoring job 13540130 COMPLETED 0:0 in 00:28:46 (batch MaxRSS 1,715,516 KiB). Earlier scoring attempt 13539788 failed 1:0 after one second; preserve its history rather than describing every attempt as successful. Final wrapper result says complete; single scores contain 100 styles; transition summary contains 49,500/49,500 cases across 9,900 ordered pairs, each with five repetitions. This review checked final summaries and accounting, not all raw payloads independently.

Remote SHA-256 values matched the local files under runs/carc/reproduction_all100_evaluation_v1/scoring/:

- result.json: 9fdef24e3dbc9eb55426b493d27753c9a2291f88ce784be4385bd8a694d00644
- single.json: 40829630817eb42315459b466697ef4c07a868e46cd2d34c08e897694896c96d
- transition.json: a30a129be29440d8d8fd18cf016717343efd2fac177baa9afa8fc97ce45e86df

## Aggregate results and paper context

Paper values below are from the supplied PDF, Table 2 (Ours + Bias), and the transition inset near Figure 4. These are contextual comparisons, not evaluator-equivalent reproduction claims. Our classifier, objective, geometry and command assumptions remain those documented in SCIENTIFIC_DECISION_V1.md.

| Measurement | Frozen all100 result | Paper, bias variant |
| --- | ---: | ---: |
| Style accuracy | 93.954% | 96.3% |
| Imposed-condition position error | 0.71285 cm | 0.71 cm/frame |
| Imposed-condition yaw error | 0.55749 degrees | 0.67 degrees/frame |
| Transition success | 97.8081% (48,415/49,500) | 98.6% |
| FID | 1216.6144 | 0.07; different learned feature spaces, raw magnitudes not comparable |
| Foot sliding | Undefined in 100/100 styles | 0.93 cm/frame; heel-based contact |

Style accuracy is 2.346 percentage points below the paper and transition success 0.792 points below, but classifier differences prevent attributing these gaps entirely to the generator. Position/yaw agreement is encouraging, not proof that every evaluation condition matches. Mean original-command position/yaw errors are 2.16571 cm / 0.92586 degrees. Unprefixed 1.09695 cm / 0.92795 degrees measure bounded desired feedback state; they are not an unconditioned model ablation.

## Weak-style analysis

88/100 generated styles have accuracy at least 95%; nine are below 80%. Compare each against our frozen classifier on held-out real clips (different motion distributions, so these are diagnostic comparisons rather than paired effect estimates):

| Style | Generated accuracy | Real test classifier accuracy |
| --- | ---: | ---: |
| TogetherStep | 0.00% | 74.89% |
| SpinAntiClock | 0.04% | 22.59% |
| March | 10.00% | 98.56% |
| Drunk | 12.64% | 86.55% |
| CrowdAvoidance | 18.22% | 71.04% |
| SpinClock | 62.18% | 81.38% |
| Proud | 68.62% | 64.04% |
| Followed | 75.89% | 77.25% |
| Crouched | 76.60% | 4.65% |

March is the clearest first diagnostic: the classifier recognizes real March well, while generated March has 10% accuracy and the highest FID (8086.34). This could involve generator failure, the selected reference, preprocessing, or command mismatch; it does not yet identify a cause. SpinAntiClock and Crouched illustrate evaluator limitations. Generated accuracy exceeding real-data accuracy does not imply generated motion is more realistic.

Destination-averaged transition success is weakest for SpinAntiClock (42.83%), Followed (73.33%), TogetherStep (80.00%), DragRightLeg (80.20%), TwoFootJump (80.40%) and FairySteps (80.61%). Of 9,900 pairs, 9,048 succeed in all five repeats; 707 in four, 57 in three and 88 in two. The success rule requires only one destination-label hit after switching. TogetherStep's 80% transition success despite 0% continuous-rollout accuracy motivates checking sustained post-switch accuracy and label traces. It is not automatically an implementation contradiction.

## Measurement limitations

The evaluator uses ankle centres at z < 1 cm as a heel-contact proxy. No style has a defined sliding measurement. This is missing evidence, not zero sliding; the pilot already showed ankle-centre heights above 10 cm. Resolve calibrated sole/heel geometry or clearly label a separate proxy metric, using source evidence and human review for unspecified geometry. Never choose an offset/threshold to match paper scores.

FID uses our classifier's pre-head activations, not raw mocap features. Feature scaling alone changes FID while classification can remain identical. Audit normalization, feature layer and input preprocessing, and measure real-real split FID under the same frozen extractor before interpreting 1216.6. Do not rescale features to match 0.07. Classifier quality, sparse reference-clip coverage and reference/command mismatch can affect FID and accuracy jointly.

## Next steps, in order

1. Preserve the frozen baseline. Correct the progress record and keep the overall reproduction gate open: heel/contact fidelity, unseen-style evaluation, independent seeds/ablations and physics tracking remain unfinished.
2. Read-only failure review using existing outputs: March, TogetherStep, Drunk, CrowdAvoidance and SpinAntiClock, plus prespecified successful controls Neutral/Aeroplane/Zombie. Show actual conditioning reference, target-style real held-out clip, and early/middle/late rollout segments. Read frame-window label/confidence traces and reference filenames; inspect reference and target classification under identical preprocessing. Audit command compatibility (especially rotational styles). Report this as post-hoc diagnosis, not a new held-out score.
3. Audit the evaluator and geometry before retraining: real-real FID calibration; classifier confusion; physically justified heel/contact definition; sustained post-switch accuracy and latency from existing per-case reports. Preserve the original scores. Any changed evaluator becomes a separately versioned protocol.
4. If failure diagnosis implicates conditioning rather than scoring/reference choice, prepare a small paired inference-only test on the existing checkpoint: fixed references/seeds/commands, matched versus common history, and baseline (+2,-1) versus one prespecified attention alternative. Any new compute requires a concrete bounded proposal. No full 49,500-case sweep for diagnosis.
5. Retrain only after a specific implementation/objective fault or reproducible training deficiency is demonstrated. Then version the correction and use development clips for decisions, preserving this final evaluation as the original baseline. Subsequent research claims still need independent seeds, unseen-style testing and the physics stage.

The loop's current request to accept full reproduction completion overstates the achieved scope. This review does not submit a reply or authorize new jobs on the user's behalf.
