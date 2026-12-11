# Paper versus implementation: interpolation protocol audit

## Finding

**No SLERP or discrete-style-selection defect was found in the inspected path. There is one confirmed live-demo scheduling mismatch, and our dense-grid measures are custom diagnostics rather than published interpolation benchmarks.** The observed abrupt blending remains a real qualitative concern. It cannot be dismissed as a missing RL tracker: the supplemental interpolation panels explicitly identify the displayed results as diffusion-model output.

Keep the epoch100 parent and15% masking baseline. Do not add blend supervision or launch longer masking runs based on this audit.

## Sources and inspection limits

Primary text: user-supplied `Walk_Like_This_Corl.pdf`, SHA256 `f942c640e63ada7adfac018dae58c3e546e528618a393848a16785a31d30d499`; repository and Downloads copies match. Read Encoding Style/Training (§4.1,p4), inference/deployment (§4.2–4.3,pp4–5), Figure3 (p6, visually inspected), Style Encoder (§5.1,p7), interpolated tracking discussion (p9), Appendix A.1 (p15) and A.3 (p18 onward). Page references refer to the supplied PDF's printed pages.

Public sources checked on2026-11-10:

- [Author publication page](https://la.disneyresearch.com/publication/walk-like-this-stylized-locomotion-for-physics-based-characters-through-example-driven-diffusion/).
- [arXiv record](https://arxiv.org/abs/2610.18147) and [v1 HTML](https://arxiv.org/html/2610.18147v1).
- [Author-linked supplementary video](https://www.youtube.com/watch?v=roFnS6N7nJ4), DisneyResearchHub,225seconds. The browser fetch failed; direct public-page retrieval succeeded. Inspected13 public storyboard sheets sampled at2-second intervals, including the latent-space panels around84–92seconds. **This is storyboard inspection, not full video playback.** No caption track or numeric blend schedule was exposed in the retrieved metadata. Do not infer the complete timing, interpolation weights or hidden generator state from these frames.

No author inference code or checkpoint download was identified in the inspected author/arXiv pages and targeted search. This is a limited search result, not proof that none exists. Only audit text and metadata are published here; paper/video assets are not republished.

## What matches

| Item | Paper evidence | Implemented path / assessment |
|---|---|---|
| Style representation | §4.1: learned register-token output, unit normalization | `models/style_encoder.py` returns normalized register output. |
| Blending operation | §4.1 and§5.1: spherical interpolation between style latents | `inference/style_interpolation.py` normalizes endpoints and follows a spherical arc. No quaternion-style sign flip or discrete label switch. Endpoint/unit-sphere tests pass. |
| Injection | Style latent conditions the diffusion model | `interactive.py:171` constructs SLERP latent; callback passes it into every diffusion call; model uses the supplied latent directly. Slider weight is not rounded to a style label. |
| History feedback | §4.2–4.3: previous generated motion, not physical-character feedback | `rollout.py` uses its generated world history. Our kinematic loop follows that generator-side convention. |
| Attention | A.3: style+2, past−1 | Default diagnostics/live path use these values; implementation also applies past bias to difference tokens under the previously documented adaptation. No new author-code verification of that token choice in this audit. |
| Data for interpolation experiment | §5.1:100STYLE plus AMASS | The joint parent has both datasets. This establishes dataset-family alignment, not equality of subset/retargeting/training protocols. |
| Masking baseline | A.1: past zeroing probability0.15 in training | Parent15% matches.30% pilots are extensions, not paper settings. No training mask is sampled during normal eval-mode interpolation. |

No explicit interpolation-linearity or blend-consistency training objective is described in the inspected paper text. Its absence in our code is not, by itself, a reproduction defect. Normalized latents and SLERP do not imply linear change in wrist spacing or endpoint-pose projection.

## What our tests do not reproduce exactly

### Demonstration versus diagnostic

Figure3 shows Dinosaur/Aeroplane and Aeroplane/Flicklegs, plus separate unseen Shuffling/Jumping examples. The supplemental frames around84–86seconds show Aeroplane / Interpolated / Flicklegs panels; around88–92seconds show Aeroplane / Interpolated / Dinosaur. They are labeled **Motion Diffusion Model Output**. The visible latent-space diagrams contain an intermediate marker, but no readable numerical blend coefficient. Do not assume the displayed mixture is50/50, or that every pose across a panel is a different blend weight.

Our recent dense test uses Aeroplane/Dinosaur with FW,SW,TR1 windows; previous three-pair tests added Zombie combinations. **Aeroplane/FlickLegs has not been covered by these recent pilots.** Dataset spelling is `FlickLegs`. The paper does not expose exact BVH filenames, window starts, reference lengths for these particular shown mixtures, seeds, initial history or command stream. Centered150-frame references, Neutral initialization, constant0.8m/s command and4-second independent rollouts are our controlled choices, not recovered author settings.

The live demo differs from these offline tests too: it normally encodes the first up-to150frames of a forward reference, initializes from the starting selected style, and retains generated history as the slider moves. Offline tests use centered references and independently reset history/RNG per weight. Prior replay evidence shows that this difference can matter. A user-visible switch at80% and an offline switch near60% are therefore not necessarily contradictory.

### What is actually quantified in the paper

§5.1/Figure3 present interpolation qualitatively; the paper supplies no10–90% width, maximum-pose-slope target, linear perceptual calibration, or dense-weight pass criterion. Our widths/slopes remain useful diagnostic measurements, but cannot be called reproduced paper scores.

A.3's quantitative style-transition protocol is a different task: generate5seconds in style i, switch reference to style j, generate5more seconds; repeat with randomized velocity commands. It is not a continuous latent blend sweep. The paper's20-minute-per-style evaluation also differs from these4-second probes.

The p9 result of7.9degrees MPJAE and zero falls is a physics-tracking evaluation on interpolated targets. Our kinematic-only demo cannot compute comparable tracking/fall outcomes. The authors explicitly decline FID/style accuracy for interpolated styles because no corresponding ground truth exists. **However, the supplemental generator-output panels mean that absent RL is not an adequate explanation for the generator's lack of intermediate motion.** No claim that RL would fix our latent response is justified.

## Confirmed live-demo cadence mismatch

A.1 specifies F=20,P=10,30fps and K=3 overlap: normal new predictions everyF−K=17frames; early autoregression after10frames when velocity commands change.

`inference/interactive.py:173` always supplies only `future_frames//2` command frames to `rollout`, including when velocity and latent are constant. `rollout.py:106` truncates its17-frame stride to the ten supplied frames, so the viewer invokes diffusion every10frames regardless of a command change. The offline dense scripts supply whole120-frame command sequences and use the17-frame normal stride.

Reproduced on the actual parent with120frames of constant0.8m/s forward command,60% Dinosaur latent, shared initial history and seed2026:

- Offline sampler starts:0,17,34,51,68,85,102,119.
- Viewer-equivalent repeated ten-frame calls:0,10,20,30,40,50,60,70,80,90,100,110.
- The initial ten generated frames match exactly. Subsequent sampler calls consume different random draws at different times, so this is a scheduling check, not an isolated estimate of motion-quality impact.

Evidence: `runs/interpolation_protocol_audit_20261110/cadence.json`. **This mismatch cannot explain the sharp offline17-frame results.** It does warrant a focused live scheduler correction and regression test before comparing the interactive slider to offline results. Simply increasing buffer length without handling command changes would not fully implement the paper's responsiveness rule.

## Recommended next work

1. Correct live scheduling: nominal17-frame cadence; early generation at10frames when velocity commands change; preserve state corresponding to frames actually committed/displayed and preserve the three-frame overlap. Explicitly document the chosen behavior for style-only slider changes, which the inspected paper does not specify. Test constant-command equivalence against offline rollout and changes during a buffered chunk. No training required.
2. Add a small, clearly labeled Figure3-style parent-checkpoint comparison for **Aeroplane/FlickLegs and Aeroplane/Dinosaur**: endpoints plus several declared intermediate weights, with both independent-start and continuous-history playback. Use matched commands/references and show reference windows. Call it an approximation to the demonstration, not an exact reconstruction of unspecified author settings. No pilot promotion or further masking-rate sweep.
3. Retain existing dense results as diagnostics. If the qualitative gap remains after correcting the viewer and covering both published pairs, preserve it as a baseline limitation; seek author details or propose a separately versioned research intervention. Do not silently change loss/sampling assumptions to force a nicer interpolation plot.

This audit leaves missing author-demo metadata unresolved. It narrows the confirmed code action to scheduling; it does not establish a new training defect.

Validation:10 focused interactive/SLERP, attention and history-replay tests passed; `git diff --check` passed. Reproduce the cadence observation with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH=. .envs/walk-like-that/bin/python scripts/diagnostics/interpolation_cadence_check.py` (requires the local parent checkpoint and dataset).
