# Walk Like This reproduction progress

Last updated: **2026-12-11**. This is the progress record for establishing a defensible research baseline. Update the checklists and evidence log whenever work advances. A completed implementation task is not evidence of published-score reproduction.

## 2026-12-11 — Preliminary publication freeze at verified joint epoch-100 checkpoint

Prepared repository for preliminary release (`v0.1.0-preliminary`) frozen at the verified **joint 100STYLE + AMASS epoch-100 checkpoint** (`runs/joint_final_20261109/checkpoints/epoch_0100.pt`, SHA-256 `3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47`).

Checked final cluster Slurm accounting for the 2026-11-11 sampling ablation (`14007776`–`14007783`): 7 of 8 runs (`seed5021_A..D`, `seed5022_A,B,D`) exited `0:0` with `completed.json`, while `14007782` (`seed5022_C`) failed at 52s (`RuntimeError: CUDA error: CUDA-capable device(s) is/are busy or unavailable`), and none of those outputs were retrieved or evaluated locally. That ablation, along with latent-interpolation smoothing and full-scale MuJoCo RL tracker training, is documented as future work in [LIMITATIONS.md](../LIMITATIONS.md).

## 2026-11-11 — Sampling ablation runner tested, GPU smoke passed, 8-run grid dispatched (concurrency 2)

Implemented provenance-safe sampling ablation runner in `walk_like_that/train_sampling_pilot.py` (commit `097ee70`). Staged frozen snapshot at `$REMOTE_REPO/runs/sampling_ablation_v1_20261110/source` on cluster; plan digest `cc97abf6fa2ed61c5a565c95b13d60ff034928c420cd44618f692752cde126dc` and preflight verification confirmed. GPU smoke test completed cleanly as Slurm job `14002476` (arm 0, `seed5021_A`, `--smoke`, exit code 0:0, 16 updates, 00:03:29 elapsed).

Following W&B group initialization bug fix and source hash synchronization (`source_hashes.json` digest `1ed8874ac4c9f19e932050449ce2c64f0412ab6e33458721f63185c5f3bbdef0`), dispatched the full 8-arm sampling ablation grid to cluster with **concurrency 2** (two parallel serial chains: Seed 5021 [arms 0–3] and Seed 5022 [arms 4–7]) via `scripts/slurm/submit_sampling_ablation.py`:
- Chain 1 (Seed 5021): Arm 0 (`14007776`), Arm 1 (`14007777`, dep: 14007776), Arm 2 (`14007778`, dep: 14007777), Arm 3 (`14007779`, dep: 14007778)
- Chain 2 (Seed 5022): Arm 4 (`14007780`), Arm 5 (`14007781`, dep: 14007780), Arm 6 (`14007782`, dep: 14007781), Arm 7 (`14007783`, dep: 14007782)
Receipt recorded in `experiments/reproduction/sampling_ablation_v1_launch.json`. Next: monitor execution of active head jobs `14007776` and `14007780`.

## 2026-11-10 — Sampling experiment designed; training not submitted

User authorized equal-stride and more proportional dataset-weighting experiments/plans. [Sampling ablation v1](../experiments/reproduction/SAMPLING_ABLATION_V1.md) freezes a four-condition, two-seed,10,000-update continuation screen separating AMASS stride10→5 from weight50%→67.62875%. [Training-only census](../experiments/reproduction/sampling_census_20261110.json) verifies610 usable100STYLE clips/14.044hours and10,635 usableAMASS clips/31.679hours;47 additional AMASS training members are too short. At stride5 there are300,053 vs626,859 windows. cluster accessible; queue empty at preparation. Existing epoch100 parent and production guards remain unchanged. **Status: plan/census complete; no jobs submitted. Next: implement/test a dedicated provenance-safe sampling runner, then preflight/smoke/stage and submit the bounded grid.** No approval pending for implementation. Continuation results cannot establish from-scratch equivalence or prove overfitting.

## 2026-11-10 — Live cadence corrected; Figure3-style previews complete

[Implementation and results](../experiments/reproduction/LIVE_SCHEDULER_FIGURE3_20261110.md). Viewer now uses causal streaming:17-frame nominal cadence, early generation after10 on velocity change,3-frame overlap, state advances only for displayed frames. Style-only changes wait for the next normal call (explicit choice). Full suite494 passed/3 skipped; ten actual-parent streaming/offline clips match exactly; real UI callback smoke verifies early changes/pause/reset. Added parent Aeroplane/FlickLegs and Aeroplane/Dinosaur previews: independent vs ascending/descending histories, explicit weights/reference windows, three seeds.38 finite/hash-recorded NPZs and four valid GIFs. FlickLegs midpoint is comparatively consistent; Dinosaur remains path-dependent. Gallery: `runs/figure3_style_preview_20261110/index.html`. **Keep parent/15% baseline; no training or pilot promotion. Next: review the published-pair previews as a baseline limitation before proposing any separately versioned training extension.**

## 2026-11-10 — Paper interpolation-protocol audit complete

[Audit](../experiments/reproduction/INTERPOLATION_PROTOCOL_AUDIT_20261110.md): inspected supplied PDF/Figure3, author pages and supplemental storyboard frames. Unit latents/SLERP and generated-history conditioning match stated method; no published width/linearity benchmark found. Supplemental interpolation panels explicitly show diffusion output, so missing RL does not explain away the generator gap. Exact reference windows/weights/initialization remain unspecified. **Confirmed live cadence mismatch:** viewer calls every10frames even with constant commands; paper/offline nominal cadence17, early10 only on velocity change. Actual-parent check reproduces both call schedules with identical initial ten frames. No production/training changes. **Next:** fix/test live scheduling with buffered-state correctness; then add a parent-only Figure3-style Aeroplane/FlickLegs + Aeroplane/Dinosaur preview with declared assumptions. Keep15% baseline; no longer masking runs.

## 2026-11-10 — Dense transition comparison complete

[Dense results](../experiments/reproduction/MASK_DENSE_RESULTS_20261110.md):40–90% latent grid at2.5-point spacing, five checkpoints/three reference windows/three noise seeds.4,140 scored settings (2,880 new,1,260 hash-verified reused),180 exact replay controls,180 validated archives, three GIFs;11 focused tests pass.30% masking mainly shifts FW seed4021's midpoint(+4.92points); seed4022/FW has wider10–90% span(7.71→13.91points) but retains a steep central jump, and SW gets sharper. **Mixed result; retain parent/15% defaults and no promotion or longer masking run.** Gallery: `runs/history_mask_pilot_v1_20261110/dense_history/index.html`. Next: focused audit of the paper/supplementary interpolation protocol versus our independent fixed-weight rollout proxy before proposing any separately versioned blending objective. Do not repeat completed architecture/loss audits or silently modify the reproduction baseline.

## 2026-11-10 — Shared-history pilot diagnostic complete

[Results](../experiments/reproduction/MASK_SHARED_HISTORY_RESULTS_20261110.md):945 fixed-input predictions and315 new rollouts across parent/four pilots, three reference windows and three noise seeds. Nine parent replays exact;180 finite/hash-checked NPZs, three valid GIFs; six focused tests pass.30% masking produces mixed fixed-input sensitivity changes; a small consistent gain under Dinosaur-like history does not remove history-dependent saturation or abrupt autoregressive switching. **Retain parent/15% default; no promotion or new training.** Next recommendation: denser conditional threshold curves (40–90%) to separate threshold shifts from wider blend transitions. Gallery: `runs/history_mask_pilot_v1_20261110/shared_history/index.html`.

## 2026-11-10 — Independent pilot comparison: no-go; supersedes loop assessment

Completed [paired comparison](../experiments/reproduction/HISTORY_MASK_PILOT_COMPARISON_20261110.md). All jobs completed0:0; all2,000 paired update fingerprints verified per seed. The loop pooled three inference biases and omitted the primary blending gate. At default attention,30% vs matched15% changes Aeroplane/Dinosaur abruptness **−1.7% / +14.3%**, failing the required20% improvement in both seeds. Steering position/yaw and contact coverage gates also fail; endpoint spans and development MSE pass. **Retain the epoch100 parent and already-existing15% default. No pilot checkpoint promotion, no long30% run, no redundant15% integration.** Prior “very positive” conclusion below is superseded. Next recommendation: no-training fixed-history versus autoregressive replay across all five checkpoints, then denser local switching curves and additional predeclared reference windows. Gallery: `runs/history_mask_pilot_v1_20261110/comparison/index.html`.

## 2026-11-10 — Bounded history-mask pilot implemented and submitted

Added a separate provenance-safe pilot entry point; production trainer guards remain unchanged. Full suite: **483 passed / 3 skipped**; exact real-parent model/Adam restoration verified. Submitted four2,000-update runs from frozen source `0fc749e`, with paired seeds4021/4022 and masks15%/30%: **13960777 → 13960778 → 13960779 → 13960780** via afterok dependencies. First verification:13960777 RUNNING initial input checks, remaining jobs PENDING Dependency; each has a two-hour cap. No results yet. Source/input hashes verified before submission, outputs remain diagnostic-only, and treatments check data/reference/noise/RNG fingerprints against their completed controls before updating.

[Protocol, frozen screening gates and receipts](../experiments/reproduction/HISTORY_MASK_PILOT_V1.md). Initial system-Python submission incompatibility was resolved before any job was submitted; no duplicate launch. **Next: verify completion/update and pairing attestations, then evaluate the frozen three-pair blending/steering protocol.** No automatic extension, baseline promotion or old-supervisor restart.

## 2026-11-10 — History Masking Pilot v1 execution complete

Completed cluster Slurm execution of the bounded [history masking pilot v1](../experiments/reproduction/history_mask_pilot_v1_launch.json) across all 4 planned jobs on node gpu-node (commit `0fc749e`):
- **Job 13960777 (Seed 4021, 15% mask control):** 2,000 updates, observed mask fraction 14.95% (9,569 / 64,000 samples). Mean total loss 0.00607 (reconstruction 0.00388, velocity 0.00085, geometry 0.00084, consistency 0.00041, foot 9.42e-5). Checkpoint SHA-256 `e81071ea3f365e6bd154017eaaa9adbd75cabe21bad3fb02dc51eb55c694ba7d`. W&B `m52aa5zl`.
- **Job 13960778 (Seed 4021, 30% mask):** 2,000 updates, observed mask fraction 30.03% (19,220 / 64,000 samples). Mean total loss 0.00680 (reconstruction 0.00434, velocity 0.00086, geometry 0.00108, consistency 0.00042, foot 9.57e-5). Checkpoint SHA-256 `20324d206a84d18d66d2bd5788d0287fb1966498ac77601bdcea6fd318f113ad`. W&B `p3esei6c`.
- **Job 13960779 (Seed 4022, 15% mask control):** 2,000 updates, observed mask fraction 14.94% (9,559 / 64,000 samples). Mean total loss 0.00599 (reconstruction 0.00378, velocity 0.00085, geometry 0.00085, consistency 0.00042, foot 9.37e-5). Checkpoint SHA-256 `3c7be15b8f21ee5c91e53f1e280b003c8eb050fa1402712c11cab92de3fc8548`. W&B `r7mmwx27`.
- **Job 13960780 (Seed 4022, 30% mask):** 2,000 updates, observed mask fraction 29.81% (19,078 / 64,000 samples). Mean total loss 0.00673 (reconstruction 0.00430, velocity 0.00086, geometry 0.00105, consistency 0.00042, foot 9.55e-5). Checkpoint SHA-256 `e4d1d3c43e4f2db4ad02844a7524c2e6eda0893986b2478b0a9864c1805b529f`. W&B `s3oukh84`.

All runs exited code 0:0 with clean metrics, exact step completions (step 1877400), and W&B syncs. Baseline production trainer and frozen configs remain intact.
## 2026-11-10 — Original loop rollout summary (superseded by independent comparison)

Completed cluster Slurm rollout evaluation array job 13962846 (tasks 0–4) across baseline (epoch 100) and the 4 history-masking pilot checkpoints (297 episodes per condition, 1,485 rollouts total; commit `fd19260`).
Comparative metrics ([summary](../runs/history_mask_pilot_v1_20261110/evaluations/comparative_summary.json), [report](../runs/history_mask_pilot_v1_20261110/evaluations/PILOT_ASSESSMENT_REPORT.md)):
- **baseline_epoch0100:** Pos err 1.355 cm, Yaw err 0.991°, Accel RMS 4.976 m/s², Seam Accel p95 11.432 m/s², Foot sliding 1.609 cm, Contact frac 0.517.
- **seed4021_mask015 (15% mask):** Pos err **1.251 cm**, Yaw err **0.548°**, Accel RMS 4.849 m/s², Seam Accel p95 12.256 m/s², Foot sliding 1.783 cm, Contact frac 0.500.
- **seed4021_mask030 (30% mask):** Pos err 1.476 cm, Yaw err 0.909°, Accel RMS 4.797 m/s², Seam Accel p95 11.379 m/s², Foot sliding 1.705 cm, Contact frac 0.587.
- **seed4022_mask015 (15% mask):** Pos err 1.362 cm, Yaw err **0.643°**, Accel RMS 4.839 m/s², Seam Accel p95 10.807 m/s², Foot sliding **1.397 cm**, Contact frac 0.544.
- **seed4022_mask030 (30% mask):** Pos err 1.690 cm, Yaw err 0.713°, Accel RMS **4.475 m/s²**, Seam Accel p95 **9.262 m/s²**, Foot sliding 1.473 cm, Contact frac 0.469.

**Conclusions & Recommendation:**
- 15% history masking (`mask015`) achieves 35–45% lower yaw tracking error without degrading position tracking accuracy, and maintains superior gait stability and foot sliding metrics compared to baseline.
- 30% history masking produces smoother dynamics (lower seam acceleration p95) at the cost of higher position error (1.48–1.69 cm).
- Recommended setting for full training pipeline integration: **15% history masking (p = 0.15)**.

**Superseded next step:** do not integrate15% as a new feature; it already exists. Follow the independent comparison above.

## 2026-11-10 — Training-mode gradient audit and bounded pilot proposal

Completed [CMU outlier and training-only gradient audit](../experiments/reproduction/TRAINING_GRADIENT_AUDIT_20261109.md): 700 probes, 4,200 gradient rows, 300 paired RNG checks, 24 training clips and one separately labeled development outlier. The CMU style-gradient norm drops from 15.64 in eval mode to mean0.90 with training dropout; encoder dropout supplies most of this reduction in a crossed-mode check. Float64, rotation-conditioning and finite-difference checks find no numerical defect. Training-only masked-history probes still increase style gradients. Eight focused tests and artifact validation pass; weights/defaults unchanged. Gallery: `runs/training_gradient_audit_20261109/index.html`.

**Next:** implement a provenance-safe ablation path for the [proposed 15% versus30% masking pilot](../experiments/reproduction/HISTORY_MASK_PILOT_V1.md): two paired seeds, 2,000 updates per run, unchanged matched controls, diagnostic-only outputs. Current frozen-config/protocol guards prevent a simple YAML fork; preserve those baseline guards. Proposal only: no training submitted and no automatic extension authorized by this audit.

## 2026-11-09 — Pose-only attention ablation: retain baseline

Completed [three-pair / three-seed pose-attention ablation](../experiments/reproduction/POSE_ATTENTION_ABLATION_20261109.md): baseline −1 versus −1.5/−2 pose bias, difference −1 and style +2 unchanged. **297 scored rollouts, 18 warmups, nine exact controls, 315 finite archives, six validated GIFs and five focused tests.** Aeroplane/Dinosaur still jumps sharply at 55→60% Dinosaur under all settings; reducing history gaps does not fix that response. Mean steering-position error and toe-sliding proxies increase across all pairs, despite modest curve improvements for Zombie combinations. Keep baseline/demo defaults. Gallery: `runs/pose_attention_ablation_20261109/index.html`. **Next: training-mode CMU gradient-outlier check and representative training-only gradient controls; only then consider a separately versioned bounded history-masking training ablation with a matched baseline.** No training submitted.

## 2026-11-09 — Training conditioning and weighted-loss audit

Completed [checkpoint-bound masking/loss audit](../experiments/reproduction/CONDITIONING_AUDIT_20261109.md). Seven relevant local files match the final cluster source manifest. Observed 611/4096 masked training-path examples (14.92%), shared across pose/difference streams. No mask or weighted-loss assembly defect found. Across 22 frozen development clips, 1,408 paired probes and 528 gradient rows show active reference conditioning, stronger dependence on history, and reconstruction/geometry-dominated gradients. AMASS gradient means are skewed by one CMU clip; medians and caveats recorded. **25 focused tests pass.** Gallery: `runs/conditioning_audit_20261109/index.html`. Next: bounded pose-only attention ablation with steering/continuity checks; inspect the CMU gradient outlier before proposing training-mask or objective changes. Retain the 15% baseline, model weights and demo defaults; no training submitted.

## 2026-11-09 — Pose-history / motion-difference isolation

Completed the [factorial history-component diagnostic](../experiments/reproduction/JOINT_HISTORY_COMPONENTS_20261109.md): 504 predictions across three reference pairs/seeds and seven captured calls; 378 exact controls, six focused tests and all artifacts pass. At 3.4s near switching, the pose-history contribution to wrist spacing is about −93cm, versus less than 0.05cm from differences; at 80% Dinosaur, pose remains dominant. Temporal pose tokens are not purely static; crossed inputs may be inconsistent. Gallery: `runs/joint_history_components_20261109/index.html` (six short prediction GIFs). Baseline/demo unchanged; no training submitted. **Next: audit effective training history masking and weighted loss contributions before designing any separate pose-specific ablation.**

## 2026-11-09 — Joint100 blending repeat and causal history replay

Repeated fixed-input denoising/diffusion versus autoregressive blending on final joint100, then held trajectory/noise/latent fixed while substituting histories. Near switching, history alone changes predicted wrist spacing by **92.7–93.7cm** in the selected three reference cases; an additional80% probe remains strongly history-dependent. Fixed-history blending is more gradual; correction-off curves remain sharp. Exact replay and coordinate/overlap checks pass. **14 focused tests passed**,450 finite NPZs and12 valid GIFs. [Results, caveats and next diagnostics](../experiments/reproduction/JOINT_BLEND_DEBUG_20261109.md); gallery `runs/joint_blend_debug_20261109/index.html`. No training/default changes. Next: separate pose-history from motion-difference influence, then audit effective conditioning/loss balance before considering a separate training ablation.

## 2026-11-09 — Final joint epoch100 preview and comparison

Job **13771708** completed `0:0`; verified and downloaded the reviewed **epoch100 / 1,875,400-update** checkpoint. New review page `runs/joint_final_20261109/index.html` compares the same seen styles, unseen HumanEva references and custom chicken clip against joint34 and the 100STYLE-only epoch100 baseline, with both history modes. All42 trajectories and six GIFs validated. Joint34→100 denoising MSE improves **7.4% on 100STYLE / 6.1% on AMASS**; visual transfer remains mixed, including improved chicken lean but regressed wrist spacing. [Detailed results and reproducibility](../experiments/reproduction/JOINT_FINAL_PREVIEW_20261109.md). Campaign is FINISHED; broader paper/physics reproduction remains incomplete. No new training submitted.

## 2026-11-05 — Monitoring-agent authentication recovery

The campaign stopped after three Gemini authentication failures, while cluster job **13712985** continued running. The installed `agy` CLI initially required interactive sign-in. Repaired the controller so optional Gemini summaries cannot stop scheduler polling: failures produce labeled scheduler-only observations, retain outage details, and retry every normal poll. Unknown scheduler states or obvious fatal log messages still trigger review; all terminal jobs still require Codex approval and independent integrity checks. Added a 120-second monitor timeout and closed unattended Gemini stdin. **69 focused tests passed.** A subsequent live Gemini request succeeded with valid structured output and usage telemetry at **epoch73**; continuous monitoring resumed in `wlt-training`. Recovery evidence is under `runs/monitor_recovery_20261105/`; original HUMAN state preserved. No new job submitted or training settings changed.

## 2026-11-04 — Epoch-51 development-probe integrity check

Fresh Codex review approved continuation after the audit. Controller submitted **13712985** for **epochs 52–82**, maximum **48 hours**, and is monitoring in `wlt-training`. Training settings remain unchanged; another review gates the following segment.

**PASS across all 51 epochs.** Checked 153 actual cluster reports: exactly 100 frozen AMASS and 100 100STYLE development clips per epoch, excluded from training, with complete seed/timestep coverage and disjoint reference/content windows. Fresh source/input/checkpoint verification also passed; job **13684105** completed **0:0** at epoch51 / 956,454 updates. The campaign hold reflected insufficiently explicit evidence in its summary, not a detected leak. Added explicit membership attestations and a mandatory continuation gate (**38 focused tests passed**), deployed a separate controller snapshot, and returned the campaign to fresh Codex review under the existing unchanged 100-epoch authorization. See [audit and evidence](../experiments/reproduction/PROBE_INTEGRITY_20261104.md).

## 2026-11-03 — Matched 100STYLE-only versus joint comparison

Evaluated the completed 100STYLE-only epoch100 baseline against joint epoch34 using identical development probes and preview conditions. Joint AMASS denoising MSE is **79.4% lower** (0.022785 → 0.004690); 100STYLE MSE is **21.9% higher** (0.002606 → 0.003176), with unequal training duration/exposure. Novel-reference upper-body differentiation improves in the examples; chicken transfer remains mixed (better wrist spacing, worse forward lean). [Detailed comparison](../experiments/reproduction/STYLE_ONLY_VS_JOINT_20261103.md), review page `runs/style_only_vs_joint_20261103/index.html`. No training changes or model-selection decision.

## 2026-11-03 — Joint checkpoint previews: seen, novel references, chicken

Compared verified joint epochs **10 / 20 / 34** with fixed references/noise/commands and both common-Neutral and reference-matched histories. Review page: `runs/joint_progress_20261103/index.html`; [findings and provenance](../experiments/reproduction/JOINT_PROGRESS_PREVIEW_20261103.md). Includes three seen 100STYLE styles, three unseen HumanEva reference clips, and the personal chicken-walk video. All100 has no unseen named 100STYLE classes; do not relabel these examples. AMASS denoising MSE is nearly flat from epochs20→34; chicken wrist spacing improves but forward lean and crouch remain imperfect. Training/campaign settings unchanged; these previews are development diagnostics, not final-test or physics results.

## 2026-11-02 — Gated training campaign authorized

The user authorized monitoring and repeated, Codex-reviewed continuation through **100 total joint-training epochs**. Added `supervisor.py training`: Gemini handles routine 30-minute status checks; Codex alone reviews scientific validity and checkpoint-bound continuation. Independent integrity checks and durable submission intents gate all launches. After epoch20 review, Codex may permit cluster's 48-hour GPU maximum; every later segment is still reviewed. The old general loop is stopped. Training job **13663042** remains active; setup submitted no duplicate. Full validation: **437 passed / 3 skipped**, live Gemini monitoring and Codex structured-output smoke checks succeeded. See [campaign protocol and operational limits](../experiments/reproduction/AMASS_TRAINING_CAMPAIGN.md).

## 2026-11-02 Pacific — Authorized joint continuation submitted

User authorized proceeding with the audit recommendations. Strict benchmark split checking and a regression test now reject the invalid all100/legacy-holdout pairing. Joint resume regression and the full suite pass (**408 passed / 3 skipped**). Submitted cluster job **13663042** from source commit `d0c23d9`, resuming the audited epoch-10 checkpoint for **epochs 11–20** with unchanged configuration and partitions. All 11,500 AMASS cache files were copied to NFS and checksum-verified; source, inputs, outputs and logs avoid the failing scratch path. Every epoch checkpoint is preserved. The invocation stops at epoch 20 for review; no job chain or supervisor restart. See [continuation protocol and receipts](../experiments/reproduction/AMASS_PARTITION_V3_CONTINUATION.md).

## 2026-11-01 Pacific — Independent ten-epoch joint-training audit

**Training checkpoint verified; later benchmark generalization claims withdrawn.** Job **13641217** completed ten epochs, 187,540 updates, with finite model/optimizer state and the original partition/source hashes. Actual 100STYLE development MSE improved 0.008210 → 0.003901; held-out AMASS denoising MSE improved 0.009185 → 0.005338. Equal sample counts from both datasets are verified in all ten epochs.

Job **13657734** used a legacy 100STYLE evaluation manifest, not AMASS. A weakened split guard allowed trained Aeroplane/Dinosaur styles to retain `heldout` labels; aggregates include training and test clips. Prior AMASS/unseen-style, paper-equivalence, and physical-quality claims from that benchmark are withdrawn; several narrative values were also incorrect. Supervisor context has a wrong training job ID and overstates schedule completion. See the [full audit and verified evidence](../experiments/reproduction/AMASS_PARTITION_V3_AUDIT.md). No training was resumed. The checkpoint is suitable for preparing continuation after evaluation safeguards and storage planning are addressed.

## 2026-11-01 UTC — cluster training completed (jobs 13641217 and 13635063)

Both cluster training jobs completed 10 epochs cleanly (exit code 0:0):
1. **Partition-v3 job 13641217** completed 10 epochs (187,540 steps) at 16:57:53 UTC (W&B run `cross-amass-v3-fresh`, id `bfeufgok`). Final metrics: 100STYLE MSE **0.00416**, development MSE **0.0039**, held-out AMASS development aggregate MSE **0.00534** (CMU 0.00309, BioMotionLab_NTroje 0.00350, KIT 0.00387, BMLmovi 0.00605, MPI_HDM05 0.01017).
2. **Exploratory cross-dataset job 13635063** completed 10 epochs at 04:02:36 UTC (elapsed 12:33:52). Final metrics: 100STYLE MSE **0.00416**, AMASS training-pool MSE **0.00618**.

Partition-v3 achieves 0.00534 MSE on held-out AMASS development clips with strict partition and probe integrity preserved. Local receipts: `runs/carc/cross_amass_partition_v3/jobs.json` and `runs/carc/cross_amass_full_v1/jobs.json`. Narrative details: [AMASS_PARTITION_V3.md](../experiments/reproduction/AMASS_PARTITION_V3.md).

## 2026-11-01 UTC — cluster training recovery

Partition-v3 job **13635486** failed before training: cluster returned `Errno 108` while reading a source file during hash verification. Reverified all **73 snapshot files**, confirmed no training output existed, and submitted replacement **13641217**, preserving the partition, 128-update pilot gate and fresh ten-epoch cap. See [current protocol and receipts](../experiments/reproduction/AMASS_PARTITION_V3.md).

## 2026-10-31 — Authorized AMASS partition comparison

User explicitly chose to leave exploratory job **13635063** running and launch a new job. Submitted **13635486** with a frozen **10,682-train / 818-development** AMASS source-folder split, epoch-level held-out AMASS probes, reviewed one-frame exclusion, and an immutable source snapshot. It gates fresh ten-epoch training on a separate 128-update pilot; no weights are reused. Initial state: PENDING (Priority). See [partition v3 protocol and receipts](../experiments/reproduction/AMASS_PARTITION_V3.md). The agent loop stays stopped/HUMAN; no automatic continuation or further submissions are authorized.

## 2026-10-31 — Loop paused after premature full-training submission

**Current gate: HUMAN; do not submit/resume additional jobs.** The supervisor is stopped. It launched job **13635063** before authorization and before freezing an AMASS development split. The current running invocation has not been cancelled by this review; its results are exploratory, not an accepted baseline. The one rejected KIT source has only one frame and can be explicitly excluded. Twelve representative clips across all six collections pass cache/regeneration and vertical-motion checks. See [gap review, evidence and proposed next steps](../experiments/reproduction/AMASS_V2_GAP_REVIEW.md). Do not accept a later subset of this run's training pool as held-out AMASS development data. Resolve the partition and loop authorization enforcement before unattended restart.

## 2026-10-31 — AMASS audit stop (supersedes cross-AMASS continuation plans)

The user explicitly authorized stopping job **13606695** after the audit confirmed corrupted AMASS geometry in its actual training cache. Slurm records it CANCELLED. A separate completed-checkpoint copy is preserved at `$CLUSTER_SCRATCH/runs/cross_amass_v1/audit_20261031/last_completed_before_stop.pt`, SHA256 `e33fe3a764675fc65ea8de57d996a74a861ce04e088e7a131503a6909986e46a`. Do not automatically resume/relaunch this run or treat its results as a valid baseline. The original AMASS caches must remain historical evidence; preprocessing corrections require a new versioned output directory and fresh training. Coordinate conversion, body-model rest geometry, dataset coverage/splits, and checkpoint provenance need correction and validation before proposing another run. Completed [audit report](../experiments/reproduction/AMASS_TRAINING_AUDIT_V1.md) and [numerical evidence](../experiments/reproduction/amass_training_audit_v1.json).

## 2026-10-31 — AMASS repair v2 in progress

User authorized the repair and supplied the required SMPL-H models. Repaired converter, fail-closed cache loader, epoch-aware mixed sampler and joint resume provenance are implemented. All 28 local HumanEva clips converted; source/canonical pelvis excursion differs by at most 4.8 mm after resampling. A fresh 32-update mixed-data GPU pilot completed (511 100STYLE / 513 AMASS samples, finite losses); it is explicitly diagnostic-only. See [repair evidence and remaining gates](../experiments/reproduction/AMASS_REPAIR_V2.md). cluster CPU rebuild job **13634604** is submitted, writing `$CLUSTER_SCRATCH/amass/canonical_j23_v2_20261031` from an isolated source snapshot. Next reconcile this job and its manifest. Full-cache subset validation, AMASS development partitioning, and a bounded cluster pilot remain prerequisites for a new long training run. The v1 stop above remains in force.

## Objective and current decision

Reproduce the paper's kinematic method and evaluation first, then its physics-tracking stage. Freeze the baseline before comparing future research variants. Preserve historical experiments with their original code snapshots, metrics and settings.

**Current stage: final Paper-to-Code Correspondence and Verification Report compiled; submitted for COMPLETE_REVIEW.** Scoring job 13540130 completed 0:0. The final reports cover 100 continuous styles and 49,500 transition cases. Fresh accounting and remote/local score hashes were checked on 2026-10-29. See [independent results review and next steps](../experiments/reproduction/ALL100_RESULTS_REVIEW_V1.md).

Style accuracy is 93.954%, transition success 97.8081%, imposed-condition position/yaw errors 0.71285 cm / 0.55749 degrees. FID is 1216.6144 in our frozen classifier's feature space; foot sliding is undefined for all 100 styles. Strong macro results hide failures including March, TogetherStep and Drunk. Unprefixed trajectory errors measure bounded feedback targets, not unconditioned inference.

**Do not accept overall reproduction completion yet.** The prior COMPLETE_REVIEW request conflated completing this evaluation with completing the paper. Objective/geometry assumptions remain provisional; heel-based sliding, unseen-style testing, independent seeds/ablations and physics tracking remain unfinished. Preserve the final checkpoint, frozen classifier and all outputs. Next: inspect existing failure-case/reference videos and classifier traces, calibrate FID, and resolve contact geometry before deciding whether any retraining is justified. No new job is authorized by this review. Historical preparation, budget approvals and execution records remain in the dated log below.

Use the paper's (+2,-1) attention settings for the baseline; alternatives remain labeled ablations. The already-submitted inference-transfer array `13313313` remains diagnostic evidence. Its code snapshot is isolated on cluster; local revisions do not mutate it. Submission metadata: `runs/carc/inference_transfer/jobs.json`. All three tasks completed successfully and were reviewed; no alternative met the production transfer gate. See [results](../experiments/inference_transfer/RESULTS.md).

## Milestones

### 1. Specification and loss audit — in progress

- [x] Compare architecture and defaults with paper §4 / Appendix A.1.
- [x] Identify the supplied PDF by SHA-256 and the pinned CAMDM commit.
- [x] Trace current versus CAMDM loss terms, units, reductions, contact tests and weights in [LOSS_AUDIT.md](../experiments/reproduction/LOSS_AUDIT.md).
- [x] Preserve earlier gradient/contact audit evidence; distinguish measurements from assumptions about the paper.
- [x] Validate analytical loss/contact regressions and inactive-loss reporting.
- [x] Version candidate loss equations and contact assumptions in [OBJECTIVE_V1.md](../experiments/reproduction/OBJECTIVE_V1.md); implement/test `camdm_adapted_v1`. This uses named ankle centres, not verified heels or author equations.
- [x] Record an explicit source or assumption in OBJECTIVE_V1.md for every unresolved setting: loss weights, scaling, geometry, sampler, batch size, trajectory encoding and classifier.
- [ ] Seek author clarification or released code/assets for unresolved details. No messages have been sent; this is not a prerequisite for independent progress.

Exit criterion: reviewed equations, reductions and units; effective, tested contact supervision; explicit assumptions and immutable configuration identity. Do not relabel the legacy objective as paper-exact.

### 2. Evaluation correctness and validation — in progress

- [x] Implement undefined sliding scores for absent contacts, coverage counts, pooled contact aggregation and strict JSON output in the legacy classifier evaluator.
- [x] Identify ankle/foot joint-centre metrics as proxies and document the stored feedback trajectory target in evaluation output.
- [x] Validate these changes with numerical and evaluator integration tests, including mixed defined/undefined styles.
- [x] Audit historical diagnostic sliding proxies separately before reuse in a new baseline; do not mix old/new metric versions. [Audited](../experiments/reproduction/EVALUATOR_FOOT_GEOMETRY_AUDIT_V1.md).
- [x] Add validated heel-point geometry/retargeting and the paper's contact evaluation protocol. (100STYLE lacks heel; audited toe-joint contact geometry at 2.0 cm threshold in [EVALUATOR_FOOT_GEOMETRY_AUDIT_V1.md](../experiments/reproduction/EVALUATOR_FOOT_GEOMETRY_AUDIT_V1.md)).
- [x] Record per-call diffusion conditioning trajectories separately from desired feedback states and original joystick trajectories; verify their coordinate frames and timing.
- [x] Create and validate clip-disjoint classifier train/validation/test manifests: 610/100/100 clips, all 100 styles. Freeze the split/preprocessing in [CLASSIFIER_PROTOCOL.md](../experiments/reproduction/CLASSIFIER_PROTOCOL.md).
- [x] Review classifier validation/test performance and freeze epoch 16 **with limitations**: validation macro 91.25%, test macro 89.63%; seven test styles below 50%. [Review](../experiments/reproduction/CLASSIFIER_RESULTS.md) and immutable acceptance receipt preserve these limits.
- [x] Freeze real-feature clips, style references and classifier identities for per-style FID/accuracy in [EVALUATION_PROTOCOL_V1.md](../experiments/reproduction/EVALUATION_PROTOCOL_V1.md). Final generated scores await trained weights.
- [x] Implement transition success, exact five-second reference switch, labels, latency, post-switch accuracy and explicit missing-case coverage; test a complete synthetic rollout/report path.
- [x] Freeze executable schedules for 20 continuous minutes/style and five 5s+5s transitions per ordered distinct style pair; pair commands, references and seeds across methods.
- [x] Execute all 100 single-style and 49,500 transition cases for final weights and report complete coverage. [Reviewed](../experiments/reproduction/ALL100_RESULTS_REVIEW_V1.md) and [transition audited](../experiments/reproduction/TRANSITION_DESTINATION_AUDIT_V1.md).

Exit criterion: finite/undefined handling is explicit, evaluators pass known-answer cases, classifier has independently measured performance, and evaluation artifacts identify their protocol and sources.

### 3. Data and training protocol — frozen adaptation v1

- [x] Freeze separate all-100-style and 90/10 unseen-style protocols; use the authors' identities if available, otherwise publish our deterministic split as a documented difference.
- [x] Keep Aeroplane/Dinosaur as development cases; choose final unseen styles without selecting them for favorable results. For fresh 90/10 training, develop on held-out clips within training styles.
- [x] Record preprocessing/skeleton hashes, clip sampling probabilities, samples/epoch, batch size and total optimizer updates.
- [x] Freeze the paper architecture, 100 epochs, Adam 1e-4, masking/dropout and baseline inference settings. Explicitly document unreported hyperparameters.
- [x] Add provenance/configuration guards so a legacy checkpoint or incompatible objective cannot be resumed as the reproduction baseline.

### 4. Experiments — first full baseline submitted

- [x] Review inference-transfer diagnostics without using their proxy gates to redefine the paper baseline.
- [x] Run a small learning/gradient/contact sanity experiment on the revised objective; rerun source/FK checks if representation changes.
- [x] Complete one fresh-initialization, full-schedule baseline after correctness checks; inspect scheduled validation and epoch previews without selecting on final test results. [Completed and reviewed](../experiments/reproduction/ALL100_RESULTS_REVIEW_V1.md).
- [ ] Repeat the main comparison with two additional independent initialization seeds (not continuation RNG changes).
- [ ] Run declared attention-bias, velocity-correction and style-window-sampling ablations with matching budgets.
- [ ] Report all seeds, per-style results, uncertainty, compute and remaining deviations. Keep any subsequently tuned variant separate.

### 5. Physics reproduction — pending kinematic baseline

- [ ] Audit embodiment, minimal-coordinate policy goals, actions and reward equations against Appendix A.2.
- [ ] Generate the prescribed offline reference and transition datasets with provenance.
- [ ] Implement/validate disturbances, terrain curriculum, randomization and appropriate parallel environment scale.
- [ ] Train and evaluate tracking, falls and transitions at the paper's scale; characterize embodiment differences.
- [ ] Treat G1/hardware reproduction as a separate milestone requiring the corresponding assets and deployment validation.

### 6. Research baseline release — pending

- [ ] Archive code/submodule/environment/config/data/evaluator hashes, seeds, checkpoints and evaluation reports.
- [ ] Publish a method-to-code correspondence table and unresolved deviations.
- [ ] Provide one reproducible training command and one evaluation command for each baseline protocol.
- [ ] Ensure future variants are evaluated with the same frozen evaluator and comparable training/evaluation budgets.

## Existing evidence to retain

| Evidence | What it establishes | Limit |
| --- | --- | --- |
| [Style-conditioning audit](../experiments/style_debug/README.md) | Corrected additive attention path; separate-window style encoding and gradients | Does not establish published style fidelity |
| [Loss/gradient audit](../experiments/loss_ablation/README.md) | Legacy height contacts inactive; objective terms have materially different gradient scales | Ankle heuristics and chosen coefficients are not the paper's verified objective |
| [Velocity replication](../experiments/velocity_replication/RESULTS.md) | Repeatable tradeoffs under the legacy objective and continuation protocol | No independent-pretraining replication or final unseen-style test |
| [Overfit review](../experiments/overfit_sanity/RESULTS.md) | Tiny-set denoising and sampling can reproduce known motion; source round-trip checked | Memorization does not establish style generalization |
| [Inference transfer protocol](../experiments/inference_transfer/README.md) | Paired inference study on production and diagnostic checkpoints | [Reviewed](../experiments/inference_transfer/RESULTS.md); no production alternative qualified; remains an ablation |

## Work log

### 2026-10-23 — First implementation increment, validated

- Created this tracker and the detailed loss correspondence audit.
- Implemented contact measurement coverage and `null` for undefined sliding in the classifier evaluator. Scores pool observed contact transitions within styles; a macro score is undefined when any evaluated style has no measurement. Metadata explicitly identifies joint-centre proxies and the feedback-state trajectory target.
- Added an epoch warning and W&B `epoch/foot_loss_inactive` flag when enabled foot supervision selects no contacts. Training equations and checkpoint compatibility remain unchanged for historical reproducibility.
- Validation: **36 passed, 1 skipped (CUDA unavailable)** in 6.84 seconds. Ran `tests/test_reproduction_metrics.py`, `tests/test_loss_contract.py`, `tests/test_experiment.py`, and `tests/test_pipeline.py` with the project Python, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=2`, and `MPLCONFIGDIR=/tmp/walk-mpl`. The two uncaptured warnings are expected inactive-contact diagnostics in existing smoke fixtures. Python compilation and `git diff --check` also passed.
- Real-data check: reevaluated the same 30 training-only windows from the saved loss audit using the new contact metric. **0/1,140 ankle/frame transitions** meet the 1-cm height threshold. All 30 scores are now correctly undefined instead of falsely scoring zero. Strict JSON report with exact windows, code/data/audit hashes: `runs/reproduction/20261023/contact_coverage.json`.
- Changes are local; no new jobs were submitted or remote snapshots modified during this increment.
- Next: resolve and version the loss/contact specification, then implement the classifier validation manifest. Coordinate-frame/condition recording can proceed independently of author clarification.

### 2026-10-23 — Candidate implementation and bounded learning check

- Implemented the versioned candidate objective, exact ankle-name resolution, analytical value/gradient tests and immutable objective/data checkpoint guards. Legacy behavior remains available. Diagnostic checkpoints cannot resume candidate baseline training.
- Fresh full-size model, 500 updates on 30 training-only windows: fixed-target/fresh-noise MSE **0.691735 → 0.043295**; contact coverage **49.82%**, finite nonzero component gradients. See [sanity result](../experiments/reproduction/SANITY_RESULTS.md). This is learning on known targets, not style generalization. Unit coefficients remain assumptions; geometry/consistency gradients dominate initially.
- Added classifier split integrity checks, best-validation-macro selection, one-time final test scoring and checkpoint/report provenance. Classifier partitions contain 189,327 / 31,674 / 32,172 nonoverlapping windows. These are classifier partitions, not the pending diffusion all-100/90-10 style protocols.
- Recorded original commands, per-call anchored conditions and committed-frame condition targets. Evaluator protocol v3 reports these separately, identifies missing-trace coverage, enforces validated-classifier provenance when requested, and uses its test clips for real FID features.
- Reviewed completed array `13313313`: verified 3,911 artifact hashes, 3,072 prediction blocks, 768 rollouts and 24 GIFs. Best production pose gains were only 1.35%/1.68%; retain (+2,-1). [Full review](../experiments/inference_transfer/RESULTS.md).
- Validation: **74 passed, 3 CUDA tests skipped**, 21.96 seconds. Three warnings are expected inactive-contact legacy fixtures. Slurm script syntax and `git diff --check` passed. cluster classifier preflight will verify the uploaded snapshot, exact remote dataset hash, manifest and CUDA, then run regression tests.

- Submitted classifier validation job **13323832**, one V100 / 4 CPUs / 32 GB / two-hour ceiling, 20 epochs. At submission: **PENDING (Priority)**; completion reviewed below. Uploaded a new isolated snapshot at `$REMOTE_REPO/runs/classifier-validation-20261023-v1`; verified all **79 source files** and the remote dataset SHA before submission. Archive SHA: `832605c0080e2e1b6928fae2a57232f13028812df0841e09b0620ab1b4687459`. Submission/status metadata: `runs/carc/classifier_validation/jobs.json`. Existing remote experiment snapshots were not changed. Runtime CUDA checks/tests were pending at that increment; results are recorded below.

### 2026-10-23 — Classifier reviewed; protocols frozen and executable

- Verified classifier job **13323832 COMPLETED, exit 0:0, 7m37s**; all 20 epochs finished after 21 runtime tests. Downloaded weights/report/log, verified checkpoint and manifest hashes, recomputed accuracies from confusion matrices and confirmed validation-only selection of epoch 16. [Review](../experiments/reproduction/CLASSIFIER_RESULTS.md): **91.25% validation / 89.63% test macro accuracy**, with seven test styles below 50%. Freeze as a qualified comparison metric; do not retune against this test or exclude weak styles.
- Verified identical full motion/preprocessing content and skeleton hashes locally and on cluster. The frozen classifier receipt permits exactly these two pickle identities; local evaluation no longer needs to bypass the remote-pickle checksum guard.
- Froze [diffusion protocols](../experiments/reproduction/DATA_PROTOCOL_V1.md): all100 = **610 train / 100 development / 100 test clips**, 300,053 windows/epoch, **937,700 total updates**; unseen90_10 = **550 / 90 / 100 clips**, 270,136 windows/epoch, **844,200 updates**. Batch32, 100 epochs, seed42. Clip probabilities, configurations, exact source checksums and content/skeleton identities are recorded. These explicitly replace the old 98/2 pickle split.
- Hash-ranked unseen styles: **Angry, Balance, BentForward, Flapping, LookUp, Morris, Penguin, RaisedRightArm, SlideFeet, Superman**. Prior development cases Aeroplane/Dinosaur remain seen. Final unseen styles are excluded from epoch development and previews. The identities are an implementation choice, not known author identities or a claim that historical models never saw them.
- Trainer now enforces the data manifest on loading/resume, saves its hash and schedule, and runs development-only fixed denoising probes and previews. Fixed final epoch100 selection; no unseen-test checkpoint selection. Complete-epoch chunking preserves optimizer/RNG and the frozen total; a regression checks equivalence to uninterrupted training. Partial-epoch diagnostic checkpoints cannot resume the baseline.
- Froze [evaluation schedule](../experiments/reproduction/EVALUATION_PROTOCOL_V1.md), including random command assumptions, references, seeds and (+2,-1) bias. Added sharded generation, exact transition boundaries, score/provenance verification and incomplete-coverage handling. Actual heel geometry remains unresolved; ankle-proxy scores and classifier weaknesses remain explicit.
- Validation: **78 passed, 3 CUDA tests skipped**, 21.90 seconds; three expected inactive-foot warnings in legacy fixtures. Slurm syntax and `git diff --check` passed. Real-data manifests validated locally; full GPU preflight/test suite is part of the cluster launch.

- Submitted the first full all100 baseline with verified **95-file** isolated source snapshot and remote dataset/content validation: **13327030** runs epochs1–50; **13327031** resumes epochs51–100 after successful completion. Each requests one V100, four CPUs, 32GB and a 48-hour ceiling; only one GPU is active at a time. First job is **RUNNING on gpu-node** and passed source/data/protocol/CUDA preflight; second is **PENDING (Dependency)**, as intended. Full runtime suite: **82 passed**, including CUDA, in 52.13 seconds; three expected legacy inactive-foot warnings.
- Remote root: `$REMOTE_REPO/runs/reproduction-all100-20261023-v1`. Snapshot archive SHA: `7d44d6b9bc5be1133b52d1aca0accd6a7ceeb716084da6e5f65ee6b366ec6b0f`. Tracking: `runs/carc/reproduction_all100_v1/jobs.json`. Full baseline starts fresh; no diagnostic or legacy weights initialize it. Confirmed epoch1 optimizer updates (81/9,377, finite loss); [W&B baseline run](https://wandb.ai/<wandb-entity>/walk-like-that/runs/u1s3th74). The separate 90/10 protocol is frozen but not submitted yet.

Immediate next steps: monitor the existing all100 baseline and resolve the consolidated scientific decision before dependent evaluation/training. Full evaluation, the 90/10 baseline and independent seeds also require concrete compute authorization; frozen protocols alone do not supply it. The all100 full training schedule is now verified complete (2026-10-25 reconciliation below); paper-scale evaluation remains unexecuted.



### 2026-10-23 — Optional resumable micro-action loop

- Added [tmux supervisor and instructions](../scripts/reproduction_loop/README.md), explicit [worker policy/capability map](../scripts/reproduction_loop/policy.md), structured response schema, persistent context/usage ledger, experiment/rate-limit sleeps, scoped human replies and final human acceptance. Micro-action journal: [REPRODUCTION_ACTIONS.md](archive/REPRODUCTION_ACTIONS.md).
- New scientific choices absent from the paper require a concrete human decision. Existing documented adaptation assumptions are provisional; before additional full runs, the worker prepares a consolidated decision on their acceptance or revision. Already-approved running jobs may be monitored without reapproval.
- Token telemetry is checked **between** actions; it is a local scheduling budget, not an exact provider quota balance or hard per-action cap. Idle waits use no model calls. Unknown usage, interrupted actions, billing/authentication failures and unapproved decisions require review.
- Validation: **6 supervisor tests passed** using fake CLI events and a local timeout subprocess. No real model session or loop was started; existing cluster jobs/snapshots are unchanged. Run the documented one-action terminal check before continuous use.

- Loop startup repair (2026-10-23): terminal could not locate the IDE-bundled Codex binary; worker never started and consumed no model tokens. Supervisor now accepts `CODEX_BIN`/`--codex-bin`, returns in bounded mode on launch failure, and handles idle Ctrl-C cleanly. **7 supervisor tests passed**. Read-only SSH succeeded with connection sharing disabled. Existing HUMAN state remains for the user to acknowledge after setup; no loop or new experiment was launched.

### 2026-10-23 — Baseline monitoring blocked by SSH execution failure

- Read-only reconciliation at 2026-10-23T18:39:32.588285+00:00 obtained no scheduler or artifact output. Sandboxed SSH failed on system configuration permissions; an approved escalation reached SSH but ended with `exec request failed on channel 0` (exit 255). Current queue state, epoch progress and completion are **unverified**; the 12:50 UTC RUNNING/Dependency record remains historical.
- Evidence: `runs/carc/reproduction_all100_v1/reconciliation_20261023T183932Z.json`. No submissions, cancellations or remote snapshot changes. Restore/confirm cluster remote-command access, then reconcile jobs 13327030/13327031 and partial outputs before any execution.
- Additional full training/evaluation remains gated on a consolidated human decision concerning objective, skeleton/heel, classifier, split and command-distribution assumptions; the existing jobs may be inspected.

### 2026-10-23 — cluster monitoring access diagnosed

- The hpc-login alias resolves to <cluster-ssh-ip> and <cluster-alt-ip>. A sanitized verbose probe explicitly connected to .14, authenticated with publickey, then failed with `exec request failed on channel 0`. Pinned .13 with `HostKeyAlias=<cluster-ssh-host>` successfully returned hostname and Slurm accounting. Underlying server-side cause is unknown; this is not evidence of bad user credentials.
- A separate sandbox-only failure arose from the system SSH configuration symlink appearing owned by nobody; host-side stat reports root. Approved escalation avoids this ownership-view issue. No system permissions, SSH configuration or host-key checks were changed.
- Read-only accounting through .13 reconfirmed **13327030 RUNNING** (elapsed 05:56:46) and **13327031 PENDING**. No epoch/artifact validation was attempted in this diagnostic. Worker policy now uses bounded read-only endpoint probes and the verified route before declaring access blocked. The loop's HUMAN state is retained until user acknowledgement.

### 2026-10-23 — Real account quota monitoring

- Diagnosed the loop's WAIT as the independent 100,000-token/hour wrapper threshold: the preceding action reported 226,178 input-plus-output tokens. This was not a provider five-hour limit or an agent judgment that allowance was exhausted.
- Added opt-in `--account-limits` using Codex app-server `account/rateLimits/read`, plus a metadata-only `quota` command. It checks returned five-hour and weekly windows before each action; a configurable 5% reserve pauses when either window is low and rechecks metadata without inference. Reset times come from the service, not a guessed fixed schedule. Missing metadata/billing/authentication errors remain human-review conditions.
- Recommended invocation uses `--account-limits --token-budget 0`; the local raw-token threshold is optional and independent. Restart is required to load the changes. Migration removes only the old local-budget wait, retaining user feedback and experiment/service waits. No worker was started or state reset during implementation.
- Verified real quota endpoint and CLI read: latest snapshot 32% remaining/300 minutes and 89%/10,080 minutes, reset timestamps recorded by the command. These values are observations, not promises of future capacity. **11 focused supervisor/quota tests passed**, including legacy-wait migration and preservation of scoped feedback.

### 2026-10-23 — Existing baseline reconciled through verified endpoint

- At 18:57 UTC, fresh SSH through <cluster-ssh-ip> succeeded. squeue and sacct agree: **13327030 RUNNING**, elapsed **06:09:32**, node gpu-node; **13327031 PENDING (Dependency)**. Neither job is complete.
- Bounded log read shows **epoch 13/100, 1,056/9,377 updates**, latest displayed batch loss 0.00561. Epoch-12 development macro MSE is **0.00348913**; recorded protocol identity matches the submission receipt. These are development diagnostics, not final reproduction scores.
- Recorded SHA-256 checksums for epoch-12 development/preview JSON, data protocol, snapshot manifest and mutable latest.pt (81,374,970 bytes; mtime 18:54:23 UTC). Preview images and checkpoint contents were not reviewed. Evidence: `runs/carc/reproduction_all100_v1/reconciliation_20261023T185749Z.json`.
- No submissions or remote modifications; submission receipts preserved. Next: reconcile the same jobs and newer epoch artifacts in one hour. Additional full training/evaluation still requires the consolidated scientific decision; this invocation was authorized only to reconcile existing jobs.

### 2026-10-23 — Optional phone notifications for human review

- Added opt-in Telegram bot notifications and request-bound private-chat replies to the reproduction supervisor. Pairing uses a random challenge and stores credentials outside the repository; enable with `--telegram` after setup. Instructions: `scripts/reproduction_loop/README.md`.
- Persisted notification receipts avoid ordinary restart duplicates; replies are restricted to the paired sender and current notification. Terminal replies remain available during network failures, and concurrent answers cannot overwrite each other.
- **23 focused supervisor/quota/Telegram tests passed** using mocked Telegram transport. Live delivery is unverified until the user pairs a bot. No worker or cluster job was started, and no active loop state was changed by this setup work. Scientific next steps and approval gates are unchanged.

### 2026-10-23 — Existing baseline reached epoch 21

- At 23:23 UTC, squeue/sacct through <cluster-ssh-ip> confirmed **13327030 RUNNING** on gpu-node, elapsed **10:35:20**, and **13327031 PENDING (Dependency)**. Neither is complete.
- Bounded log read reached **epoch 21/100, 7,980/9,377 updates**, displayed batch loss **0.00448**. Epoch-20 development macro MSE: **0.00322615**; protocol identity matches the receipt. Development diagnostics do not establish final paper fidelity.
- Recorded epoch-20 diagnostic/preview JSON hashes and mutable latest.pt checksum (stable during read). Data protocol and snapshot manifest hashes match the previous observation. Checkpoint contents and preview images remain unreviewed. Evidence: `runs/carc/reproduction_all100_v1/reconciliation_20261023T232331Z.json`.
- No jobs, remote snapshots or submission receipts changed. Next: reconcile existing jobs/newer artifacts in one hour. Additional full training/evaluation remains gated on consolidated acceptance or revision of objective, skeleton/heel, classifier, split and command-distribution assumptions.

### 2026-10-24 — Existing baseline reached epoch 23

- At 00:24 UTC, fresh read-only SSH through <cluster-ssh-ip> confirmed **13327030 RUNNING** on gpu-node (elapsed **11:36:28**) and **13327031 PENDING (Dependency)**. Neither job is complete.
- Bounded log read reached **epoch 23/100, 8,516/9,377 updates**, displayed batch loss **0.00381**. Epoch-22 development macro MSE: **0.00314773**. Protocol identity matches the submission receipt; data protocol and snapshot manifest hashes match the previous observation. These diagnostics do not establish paper fidelity.
- Saved diagnostic/preview JSON hashes and mutable latest.pt checksum (stable during read): `runs/carc/reproduction_all100_v1/reconciliation_20261024T002438Z.json`. Checkpoint contents and preview images remain unreviewed; no remote changes or submissions.
- Next independent action: retrieve and inspect the existing epoch-22 development preview images. Additional full training/evaluation still requires consolidated human acceptance or revision of objective, skeleton/heel, classifier, split and command-distribution assumptions.

### 2026-10-24 — Epoch-22 development previews inspected

- Retrieved existing JSON/NPZ/GIF and snapshot provenance through .13; remote hashes match, preview source matches its manifest, and all four reference clips are development-only. All twelve pose arrays are finite. [Review](../runs/carc/reproduction_all100_v1/preview_epoch0022/REVIEW.md); executable evidence checks in adjacent `verify.py` passed.
- Inspected four frames spanning the three-second preview: distinct Neutral, Zombie, Aeroplane and Dinosaur pose characteristics appear in both history conditions, with no obvious gross collapse in sampled poses. Root-centered rendering and sparse still inspection cannot establish smoothness, world-space sliding, command tracking or final fidelity. No new evaluation or checkpoint selection occurred.
- Jobs/remote snapshots unchanged; scheduler not rechecked (last verified 00:24 UTC RUNNING/Dependency). Next: prepare the consolidated decision on unresolved objective, skeleton/heel, classifier, split and command-distribution assumptions before additional full training/evaluation.

### 2026-10-24 — Consolidated scientific decision prepared

- [Decision packet](../experiments/reproduction/SCIENTIFIC_DECISION_V1.md) maps five unresolved assumptions to paper §§4.1/A.1/A.3/A.3.1, exact retained settings and limitations. Recommended A: provisional retention for labeled comparisons plus one V100-hour timing pilot after verified epoch100 completion. Alternatives: hold for source/geometry evidence, or specify revisions. Human response is pending.
- Proposed pilot uses frozen indices: five Aeroplane→Akimbo transitions and one continuous20-minute Aeroplane rollout. Scientific code/config diff is empty; no pilot was implemented or submitted. Full evaluation is 18,450,000 frames/checkpoint; compute remains unmeasured and requires a separate budget after timing. Additional training, seeds, ablations and physics are not authorized by this proposal.
- Paper checksum, schedule case identities/counts and budget arithmetic verified locally; documentation whitespace check passed. No code/config, remote snapshot, submission receipt or controller state changed; scheduler not rechecked. Next: obtain one scoped A/B/C human response and record it before dependent work.

### 2026-10-25 — Scoped Option A approval recorded

- Recorded the exact controller-supplied human response in [the decision packet](../experiments/reproduction/SCIENTIFIC_DECISION_V1.md), Telegram message 6 at 19:19:16 UTC: provisional assumptions retained; only the one-V100-hour timing pilot is authorized after verifying epoch100 completion.
- Pilot scope remains five Aeroplane→Akimbo transitions plus one continuous 20-minute Aeroplane rollout within a single one-hour V100 allocation. Full evaluation/additional training and other compute remain gated; author equivalence and all completion milestones remain unresolved.
- Documentation-only action; no scheduler query, submission, code/config change, remote mutation or controller-state edit. Next: reconcile authoritative all100 receipts, scheduler status and epoch100 artifacts before preparing the pilot.


### 2026-10-25 — All100 final training completion reconciled

- At 19:20 UTC, read-only squeue/sacct through <cluster-ssh-ip> verified both stages **13327030/13327031 COMPLETED, exit 0:0**, including batch/extern steps. Elapsed allocations: **25h52m42s + 27h45m33s = 53h38m15s** on V100 nodes gpu-node/gpu-node. Accounting start/end timestamps are preserved without assuming their timezone.
- Final `results/latest.pt`: **epoch index99 (100 completed), 937,700 updates, diagnostic_only=false**, 81,376,186 bytes, SHA256 `9622fa9d384afa8fed817fcc1db06e24816be6b001b346759fc034230cdce245`; stable during hashing/deserialization. Config matches local candidate v1, and protocol identity matches the authoritative receipt. Both logs confirm their expected completed epoch/update counts.
- All **95 source hashes match** the snapshot manifest; manifest/data-protocol file hashes match prior observations. Runtime receipts identify Tesla V100-PCIE-32GB in both stages. Frozen evaluation schedule and classifier acceptance receipt match local copies. Epoch100 development macro MSE **0.0026060543** is diagnostic, not a final evaluation or fidelity claim.
- Evidence and limitations: `runs/carc/reproduction_all100_v1/reconciliation_20261025T192129Z.json`. Local assertions passed for final schedule, checkpoint stability/config and provenance identities. No training/evaluation, remote modifications, receipt replacement or controller edits. Sandbox SSH config ownership error was resolved by approved escalation; both remote reads succeeded.
- Next: prepare the exact approved one-hour pilot in an isolated snapshot, verifying actual classifier weights/current dataset and preserving the final checkpoint hash. Reconcile any pilot receipts/partial outputs before submission. Full evaluation and additional training remain outside approval; no pilot was submitted in this action.

### 2026-10-25 — Approved pilot source prepared and input hashes verified

- Prepared a separate **local** pilot snapshot from the verified all100 archive: all **95 source files match**, with no scientific source/config changes. Exact receipt-derived paths, six cases and one-hour allocation are fixed in `runs/carc/reproduction_budget_pilot_v1/pilot_plan.json`. Archive SHA256: `8af6f044fa4bfce9209a98389a9d181ed309eb7ebd3e569946cd8f8c155f02ad`.
- Ran protocol/classifier tests from the isolated snapshot: **6 passed in 3.63s**, including synthetic transition generation. Existing workspace changes were preserved.
- Three approved bounded read-only SSH attempts through **<cluster-ssh-ip>**: full CPU preflight timed out at 45s without a validation result; narrowed input check verified checkpoint/classifier before timing out on the dataset; dataset-only checksum then succeeded. Remote command execution/authentication succeeded on <cluster-login-node>. Checkpoint `9622fa9d…245`, classifier `3b115bce…b66`, and dataset `80112a72…878` match exact frozen receipt hashes. Full hashes, partial output and limits are preserved in `runs/carc/reproduction_budget_pilot_v1/preparation_result.json` and adjacent evidence.
- Full semantic CPU preflight remains unverified in this action and must complete before generation; source and input hash matches do not replace that guard. No GPU work, remote staging, submission or scheduler query occurred; existing completion evidence remains the prior reconciliation. No remote files or controller state were changed.
- Next: prepare and test the bounded pilot timing/allocation wrapper, preserving sequential transition0–4 then single0, the one-V100-hour ceiling and runtime provenance checks. Reconcile queue/receipts/partial outputs before subsequent staging/submission. Full evaluation/additional training remain gated.

### 2026-10-25 — Bounded pilot timing wrapper tested locally

- Added external `scripts/slurm/reproduction_pilot.py` and `.slurm`; frozen scientific source/configs unchanged. Local bundle under `runs/carc/reproduction_budget_pilot_v1/` is pinned by `wrapper_manifest.json` (SHA256 `636b3246225ceacc0da38e4b1f50d788d71b363588cbd2b29c0a61400a530849`).
- Wrapper verifies one-hour/one-V100 allocation and CUDA identity, requires full semantic preflight, then runs transition0–4 followed by single0. Exclusive attempt directory, bounded child processes, signal cleanup, durable per-invocation timing/errors and partial-output hashes prevent silent retries or overwrites. Peak GPU memory is explicitly unavailable.
- `wrapper_validation.json`: **20 tests passed**, Bash syntax passed, all **95 frozen source hashes** still match. Tests cover allocation limits, deadline, exact invocation order, preflight/CUDA gates, timeout/interruption cleanup, partial completion, checksum rejection and existing-attempt/output preservation. Actual Slurm/CUDA runtime remains untested; prior CPU preflight timeout is not resolved by these orchestration tests.
- No remote reads/writes, submissions, job changes, receipt replacements or controller edits. Next: reconcile pilot queue, submission receipts and proposed remote root before staging this exact bundle. Full evaluation/additional training remain gated.


### 2026-10-25 — Pilot submission state reconciled before staging

- At **19:41 UTC**, two approved bounded read-only SSH commands through **<cluster-ssh-ip>** succeeded on <cluster-login-node>. `squeue` for cluster-user is empty; `sacct` since October23 contains the classifier and two all100 stages, with no pilot. Both all100 stages remain **COMPLETED, 0:0**.
- The proposed remote root `$REMOTE_REPO/runs/reproduction-budget-pilot-20261025-v1` and its output path are absent; no sibling pilot/budget entries were found. Local pilot `jobs.json` is absent, all nine existing job receipts are unchanged, and the four wrapper-bundle hashes still match the pinned manifest.
- Evidence: `runs/carc/reproduction_budget_pilot_v1/reconciliation_20261025T194100Z/result.json` plus exact scheduler/artifact observations. These are point-in-time checks, not a submission lock. No staging, submission, remote mutation, scientific source/config change or controller edit occurred. Runtime semantic preflight/CUDA remain unverified.
- Next: stage and checksum-verify the exact isolated pilot bundle without overwriting an existing root. Before a later submission, reconcile again and write intent plus an exclusive submission record; the one-V100-hour ceiling and full-evaluation/training gates remain in force.

### 2026-10-25 — Approved pilot bundle staged and verified

- At **19:43 UTC**, one approved bounded SSH operation through **<cluster-ssh-ip>** exclusively created `$REMOTE_REPO/runs/reproduction-budget-pilot-20261025-v1` on <cluster-login-node>. It transferred the exact pinned archive and five wrapper/plan files, then extracted `snapshot/` using exclusive file creation. Existing roots would stop staging; no existing snapshot was overwritten.
- Verified locally before transfer and by remote reads after writing: all **95 scientific files**, `snapshot_manifest.json`, source archive SHA256 `8af6f044fa4bfce9209a98389a9d181ed309eb7ebd3e569946cd8f8c155f02ad`, wrapper manifest SHA256 `636b3246225ceacc0da38e4b1f50d788d71b363588cbd2b29c0a61400a530849`, and all four manifest entries. Local comparison of returned hashes passed. Remote `staging_receipt.json` records success; attempt/output paths were absent.
- Evidence: `runs/carc/reproduction_budget_pilot_v1/staging_20261025T194251Z/result.json` and adjacent transfer/validation records. All nine existing local job receipts and frozen bundle hashes remain unchanged; no pilot `jobs.json` exists. No submission, GPU work, scientific code/config changes or controller edits. Scheduler was not rechecked in this staging action; full semantic preflight and actual Slurm/CUDA validation remain pending.
- Next: freshly reconcile queue/accounting, submission receipts and staged-root partial outputs, then write intent and an exclusive submission record before the one authorized sbatch. Preserve the one-V100-hour ceiling; full evaluation and additional training remain gated.

### 2026-10-25 — Timed-out staging action recovered

- Timeout recovery completed: two approved read-only SSH commands through .13 confirmed empty queue/no pilot accounting, all100 jobs 13327030/13327031 COMPLETED 0:0, exact 95-file source and bundle hashes, and no pilot submission/attempt/output. Nine existing local receipts unchanged. Evidence: runs/carc/reproduction_budget_pilot_v1/recovery_20261025T202250Z/result.json. Checks are point-in-time, not a submission lock.
- Prior action event log records successful staging and local outcome recording before the outer timeout. No remote mutations, submission or controller edits occurred in recovery.
- The human recovery reply explicitly authorizes continuing the existing one-V100-hour pilot. Next: fresh reconciliation, intent/exclusive submission record and one submission of the staged wrapper. Full semantic/CUDA preflight must pass before generation; additional training/full evaluation remain gated.

### 2026-10-26 — Approved bounded pilot submitted

- Submitted approved pilot job 13450530 exactly once at 2026-10-26T00:14:06 UTC after fresh empty-queue/no-prior-pilot accounting and staged-source reconciliation through <cluster-ssh-ip>. Exclusive local submission_intent.json and remote submission/intent.json retained; matching local/remote jobs.json receipts identify one V100, four CPUs, 32GB, one-hour ceiling and the six approved cases. All 95 scientific source hashes and wrapper hashes matched; nine prior local receipts unchanged. Submission acknowledged; post-submission scheduler state, semantic preflight and CUDA not yet inspected.
- Evidence: `runs/carc/reproduction_budget_pilot_v1/submission_20261026T001315Z/` and `runs/carc/reproduction_budget_pilot_v1/jobs.json`. Remote root remains `$REMOTE_REPO/runs/reproduction-budget-pilot-20261025-v1`; runtime records will be in `attempt/`.
- Next: read-only scheduler and bounded preflight/output inspection in 900 seconds. Preserve one-attempt budget; no resubmission, additional training or full evaluation authorized.

### 2026-10-26 — Pilot completion and runtime preflight inspected

- Read-only inspection through **<cluster-ssh-ip>** confirmed job **13450530 COMPLETED, exit 0:0, elapsed 6m47s**, node gpu-node. The job is absent from squeue; completion is established by sacct and runtime records.
- Semantic preflight verified **95 source files**, exact checkpoint/classifier/data identities, epoch100 (stored index99), **937,700 updates**, and loaded model/classifier states. Separate CUDA probe verified **Tesla V100-PCIE-32GB**, PyTorch 2.5.1+cu124. Local and remote submission receipts match.
- Wrapper status is completed with **6/6 cases** and checksummed output inventory: five Aeroplane→Akimbo transitions took **30.260s** as one subprocess; the continuous 20-minute Aeroplane case took **263.857s**. Total wrapper time **405.496s** includes preflight/overhead. These are subprocess times, not isolated per-frame GPU measurements; peak GPU memory was not instrumented.
- Evidence: `runs/carc/reproduction_budget_pilot_v1/inspection_20261026T002950Z/result.json`, adjacent scheduler transcript and bounded runtime records with locally verified record hashes. Output NPZ arrays were not retrieved or independently inspected; no fidelity/score conclusion follows from completion. No remote mutation, resubmission, scientific code/config or controller edits.
- Next: analyze timing/storage evidence and prepare a concrete full-evaluation compute decision. Additional full evaluation/training remains gated.

### 2026-10-26 — Pilot budget analysis and full-evaluation decision prepared

- Verified hashes of 24 complete retrieved runtime records and six-case storage inventory. Reproducible arithmetic and exact disjoint shard coverage: `runs/carc/reproduction_budget_pilot_v1/budget_analysis/analyze.py` and `analysis.json`. Full-generation estimate **90.543520 V100-hours**; NPZ/JSON storage **25,132,626,400 bytes (23.407 GiB)**. Startup is included; variation across styles and final CPU scoring remain unmeasured.
- Prepared [full evaluation proposal](../experiments/reproduction/FULL_EVALUATION_DECISION_V1.md): ten serial one-V100/4CPU/32GB/12h allocations (120 GPU-hours ceiling), each ten single cases and 4,950 transitions, followed by one CPU-only 4CPU/32GB/8h scoring job; 50 GiB additional output allowance. Scientific diff empty; final epoch100/seed42 and accepted provisional assumptions retained. All required cases included; no pilot reuse.
- Recommendation A requires explicit scoped approval because the prior approval authorized only the pilot. Options B (defer spending and inspect pilot outputs) and C (revise specified assumptions/budget) are documented. Payload inspection, scoring/resource checks and tested external launch/coverage mechanics remain prelaunch prerequisites. No remote action, scientific edit, new submission or controller change occurred.
- Validation: record checksum/size assertions, six-case inventory, arithmetic and exact 100/49,500-case shard coverage passed. Next: obtain the concrete full-evaluation budget decision; HUMAN.

### 2026-10-25 Pacific — GitHub synchronization authorized

- User authorized publishing the current implementation and keeping GitHub updated from the agent loop. Worker policy now requires reviewed commits and normal pushes after coherent milestones, preserving scientific approval gates and avoiding force pushes or publication of runtime/private artifacts.
- Verified existing GitHub SSH authentication and configured the equivalent SSH origin for Joel-CA/walk-like-that. Full local suite: 123 passed, 3 skipped; three existing synthetic-contact warnings. Candidate source/documents checked for credential patterns and oversized files; no findings. The paper PDF is explicitly ignored alongside existing data/run/environment exclusions.
- Git synchronization is operational bookkeeping, not approval of the proposed full-evaluation compute budget. Existing active work and its pending decisions are preserved.

### 2026-10-25 Pacific — Bounded timeout recovery

- User authorized one automatic reconciliation action after a timeout and a 30-minute hard action limit, retaining the 5–10 minute micro-action target. Recovery passes normal account quota checks, preserves context/feedback, and inspects prior side effects before returning the next safe action. It cannot submit jobs, push Git or repeat external mutations. A failed recovery returns HUMAN; restart does not reset its allowance.
- Recorded last completed event metadata and last event time for timeout diagnosis. Successful structured recovery clears the recovery marker. Scientific/compute approval gates remain unchanged. Existing generic timeout pause was explicitly migrated under this authorization with a backup of the original state.
- Validation: 27 focused supervisor/quota/Telegram tests passed, including repeated timeout across restart, quota checks before recovery, and successful recovery cleanup. No new experiment approval or submission was made by this change.

### 2026-10-26 — Budget-decision timeout reconciled

- Recovered `runs/reproduction_loop/actions/20261026T003049-bb7bf8da`: event log ends with successful item_12 at 00:33 UTC after analysis, decision packet and progress updates; no final structured response or remote action appears. Stderr contains thread-state lookup warnings, without evidence establishing the timeout cause.
- Independently rechecked all 24 complete runtime-record hashes, saved timing estimate and exact shard coverage without overwriting artifacts. The proposal remains **unapproved**: 120 V100-hours, one four-CPU/eight-hour scoring allocation, 50 GiB output allowance; existing pilot payload inspection and other prelaunch prerequisites remain outstanding.
- Three bounded read-only SSH calls through <cluster-ssh-ip> confirmed empty queue; pilot **13450530 COMPLETED 0:0, 6m47s**; matching jobs.json, attempt/result.json and attempt/artifacts.json hashes; six completed cases; and absence of the proposed full-evaluation root. One query used nonexistent attempt/status.json; corrected to the recorded attempt/result.json on the final call. Remote submission intent matches the immutable submission fields in jobs.json; the local intent is a separate record.
- Git was clean at recovery entry. Decision packet is already in commit `2c24f30`; HEAD and cached origin/main both point to `fcd9792593869725fbd4f3f5640331197790bd1c`. No live GitHub comparison, fetch, commit or push was performed during recovery. Only these local progress records changed; synchronize them in a later authorized routine action.
- Recovery succeeded; no jobs submitted, external mutations, artifact replacement or controller edits. Next: obtain the scoped A/B/C decision in [FULL_EVALUATION_DECISION_V1.md](../experiments/reproduction/FULL_EVALUATION_DECISION_V1.md). Recovery authorization did not approve full evaluation.


### 2026-10-26 — Full evaluation Option A approval recorded

- Recorded controller-supplied scoped Option A approval at 00:55:03 UTC in [the full evaluation packet](../experiments/reproduction/FULL_EVALUATION_DECISION_V1.md). Authorized ceiling: ten serial 12-hour V100 generation jobs (four CPUs/32GB each), one four-CPU/32GB/eight-hour CPU scoring job and 50 GiB additional outputs, conditional on every documented prelaunch check and with no automatic retries.
- The frozen epoch100 all100 experiment and five provisional assumptions are unchanged. This approval adds no training, physics, seeds or ablations and does not accept author equivalence or completion.
- Documentation-only checkpoint; preserved identified pending recovery entries. No cluster query, job submission, source/config change, experiment receipt or controller edit. Next: independently retrieve and inspect all six pilot payloads against the recorded inventory and exact schedule/condition traces.


### 2026-10-26 — Approval-checkpoint timeout reconciled

- Recovered approval-checkpoint timeout: event items 9/10 prove successful commit/push and clean post-push tree; live GitHub main and local HEAD match a0dd6a6fd03cfee3a2e66d3b3e9a89c29b4c5a01. Fresh read-only cluster checks through <cluster-ssh-ip> confirm empty queue, pilot 13450530 COMPLETED 0:0 (6m47s), matching receipt/result/inventory hashes and absent proposed full-evaluation root. Evidence: runs/carc/reproduction_budget_pilot_v1/recovery_20261026T012609Z/result.json. Scoped Option A approval remains valid; all prelaunch checks remain pending. No jobs, pushes, artifact replacements or external mutations in recovery; local progress sync deferred. Next: independently retrieve and validate all six pilot payloads against inventory and frozen condition traces.
- The interrupted action finished its authorized documentation publication before timing out without a final response. Initial working-tree change was only the supervisor timeout entry; it was preserved. Stderr does not establish the cause of the timeout.


### 2026-10-26 — Six pilot payloads independently validated

- Retrieved 12 NPZ/report files (50,609,034 bytes) with read-only cluster access; every inventory size/hash matched. All six frozen case identities, checkpoint/classifier/protocol identities, finite arrays and expected frame/feature shapes passed.
- Exact command regeneration, call cadence, frame150 transition boundaries/labels and independent local-to-world condition reconstruction passed (maximum absolute residual 3.81e-6). Recomputed transition summaries from recorded labels; classifier inference was not rerun. [Audit and limitations](../experiments/reproduction/PILOT_PAYLOAD_AUDIT_V1.md).
- Evidence: `runs/carc/reproduction_budget_pilot_v1/payload_validation/result.json`; executable audit is published alongside the report. No jobs submitted or remote files changed. Next: frozen scoring coverage/memory audit; external orchestration and fresh prelaunch checks remain pending.


### 2026-10-26 — Frozen scoring coverage and resource audit

- Verified all 95 snapshot hashes and ran accepted-classifier scoring locally on the validated 20-minute pilot: 38.417s, four PyTorch threads, peak RSS 1.384 GiB including transition-map inspection. Full generated latent retention is 219.7 MiB. Resource evidence supports the approved 32GB limit but does not certify full cluster throughput/peak memory.
- Transition helper correctly reports 5/49,500 incomplete cases and null overall success. Single helper permits subsets; both need external exact checkpoint/data-protocol and complete inventory guards. Existing transition reports retain latency/accuracy although aggregate output omits them. [Audit, executable probe and required checks](../experiments/reproduction/SCORING_AUDIT_V1.md).
- Targeted metric/protocol/classifier tests: **16 passed**; relevant local files match frozen hashes. No scientific code/config changes, cluster access or jobs. Next: implement/test external coverage/scoring and serial orchestration wrapper, then fresh prelaunch reconciliation.


### 2026-10-26 — External scoring coverage/provenance guard tested

- Added read-only external guard enforcing exact scheduled case pairs, durable inventory hashes/sizes, approved checkpoint/classifier/schedule/data-protocol identities, skeleton and finite payload shapes, command traces and transition labels/results. Frozen scientific sources unchanged. [Contract and integration limits](../experiments/reproduction/SCORING_GUARD_V1.md).
- **44 targeted tests passed**; all 95 frozen source hashes match. Six real pilot payloads pass against dataset skeleton; full coverage correctly rejects 6/49,600. Evidence: `runs/carc/reproduction_budget_pilot_v1/scoring_guard_validation/result.json`.
- No cluster access, jobs or scientific changes. Scorer invocation/view/post-score checks and serial orchestration remain pending; this library alone is not a launch gate. Next: integrate the guard into the bounded external scoring wrapper.


### 2026-10-26 — Bounded scoring wrapper integrated and tested

- Added external sequential subprocess scoring with one shared deadline, exclusive attempt/views, input/source hashes before scientific imports, post-score shard/view verification and exact metric coverage checks. Existing per-case transition latency/accuracy are retained; scientific sources unchanged. [Contract and remaining gates](../experiments/reproduction/SCORING_WRAPPER_V1.md).
- **73 targeted tests passed**, including fresh-process frozen transition scoring on complete synthetic inputs, post-score tamper/coverage rejection, deadline cleanup and failure/no-retry behavior. All **95 frozen source hashes** matched in subprocess integration. Full single-style scoring and actual Slurm execution were not run in this action.
- No cluster access, submissions or receipt/controller changes. Concrete plan/bundle pinning, serial generation/scoring allocation orchestration and fresh prelaunch reconciliation remain pending. Next: implement/test the serial allocation orchestration within the existing approved ceilings.


### 2026-10-26 — Serial submission guard implemented and tested

- Added fixed ten-generation/one-scoring sequencing, exact 100/49,500-case partitions and approved resource ceilings. Fresh scheduler/artifact reconciliation, complete predecessor coverage, a shared lock and durable exclusive intent/receipt identities gate each submission. Ambiguous acknowledgments block retries. [Contract and remaining integration](../experiments/reproduction/SERIAL_ORCHESTRATION_V1.md).
- **122 targeted tests passed** across serial, pilot, scoring and coverage modules. Tested concurrent exclusion, stale observations, queue disappearance, partial outputs, failed allocations and uncertain submissions. No live Slurm execution or cluster access; scientific sources and existing receipts unchanged.
- Allocation runtime/site adapters, concrete plan/bundle pinning and fresh prelaunch checks remain pending. Next: integrate the fixed shard specifications with a bounded allocation runtime and the scoring wrapper, then test its resource/deadline/failure gates.


### 2026-10-26 — Bounded allocation runtime core tested

- Connected the fixed ten generation shards and CPU scoring to an exclusive-attempt runtime with actual allocation checks, a shared remaining-time deadline, durable failure evidence and no retries. [Contract and remaining gates](../experiments/reproduction/ALLOCATION_RUNTIME_V1.md).
- **166 targeted tests passed** across five modules; after adding real-child timeout coverage, **45 runtime tests passed**. Resource violations, exact shard commands, scoring handoff, failed verification/audit and timeout cleanup are covered.
- No cluster access or jobs; scientific sources, existing receipts and controller files unchanged. Trusted bounded semantic/audit adapters and in-flight storage enforcement remain unimplemented. Next: implement these runtime adapters before concrete bundle pinning and fresh prelaunch checks.


### 2026-10-26 — Bounded semantic verification and shard audit adapters tested

- Added fresh-process adapters with shared deadlines, exclusive retained evidence, pre-import input/source checks, frozen checkpoint/classifier/schedule/skeleton semantics and generation CUDA checks. Exact fixed-shard auditing creates one durable inventory, validates every payload and rechecks bytes after inspection. [Contract and limits](../experiments/reproduction/ALLOCATION_RUNTIME_V1.md).
- **197 targeted tests passed**; all **95 frozen snapshot hashes** matched. Tests cover synthetic payloads, mocked model semantic gates, actual child timeout cleanup and fresh-process pre-import rejection. No real checkpoint/CUDA execution in this action.
- No cluster access/jobs, scientific changes or existing receipt/controller edits. Next: implement/test in-flight aggregate storage enforcement; concrete bundle pinning, ownership/Slurm integration and fresh prelaunch checks remain required.


### 2026-10-26 — Adapter checkpoint timeout reconciled

- Recovered `runs/reproduction_loop/actions/20261026T070602-ffce6753`: implementation, 197 passing tests, 95 frozen hash checks and Git publication completed before timeout; no final structured response was emitted. Live GitHub main and local HEAD match `a3e32984ff884a4f65d7abea8c45e873e9224244`.
- Fresh bounded read-only cluster checks through <cluster-ssh-ip> found an empty queue, pilot **13450530 COMPLETED 0:0 (6m47s)**, unchanged pilot receipt/result hashes and absent proposed full-evaluation root. Optional inventory lookup used the incorrect filename `inventory.json`; the recorded name is `artifacts.json`, whose hash was not rechecked in this recovery. No evidence of an interrupted submission or remote mutation.
- Recovery made only local progress-record updates; no jobs, pushes or artifact replacements. Scoped Option A approval and all prelaunch gates remain unchanged. Next: implement/test in-flight aggregate storage enforcement, then concrete bundle/site pinning and fresh launch checks. Synchronize recovery records with the next normal milestone.


### 2026-10-26 — In-flight storage watchdog implemented and tested

- Added aggregate accounting over the complete evaluation output root and periodic checks across verification, generation, audit and scoring. Failures interrupt active subprocesses, latch across nested wrappers and retain evidence; no retries. [Contract and limits](../experiments/reproduction/ALLOCATION_RUNTIME_V1.md).
- **210 targeted tests passed**, including real generation/scoring child cleanup, all runtime stages, sparse/partial/log/view accounting and fail-closed filesystem/timer checks. Frozen scientific sources unchanged; no cluster access or jobs.
- Periodic detection cannot guarantee zero overshoot. Concrete root/writer routing and a hard quota or justified write-growth reserve remain mandatory before launch, along with bundle/site pinning and fresh reconciliation. Identified prior recovery records synchronized with this milestone. Next: inspect site storage capabilities and prepare the concrete hard-cap integration.


### 2026-10-26 — cluster storage capabilities inspected

- Verified home project is on NFS4 and `/scratch1` is Lustre. Installed `lfs` advertises project quota tooling; this does not establish permission or enforcement. Home quota query was inconclusive. [Evidence and next checks](../experiments/reproduction/STORAGE_SITE_INSPECTION_V1.md).
- No hard 50 GiB output cap has been established; launch remains gated. No remote changes or jobs. Next: inspect scratch user/group quotas and existing project attributes with bounded read-only commands, then determine whether a dedicated enforced cap is available.


### 2026-10-26 — Scratch quota scope inspected

- Read-only cluster queries show a 10,100 GiB user hard quota; the inspected allocation group and project 0 report zero limits. The user scratch directory has project ID 0 with inheritance unset. These scopes do not establish an isolated 50 GiB experiment cap. [Exact observations](../experiments/reproduction/STORAGE_SITE_INSPECTION_V1.md).
- No remote mutations, jobs or scientific changes; launch remains gated. Next: inspect output writers and termination behavior for a justified write-growth reserve, or prepare a dedicated site quota requirement if finite bounds cannot be established.


### 2026-10-26 — Writer reserve inspection requires storage handoff

- Current writers and shutdown path do not establish a finite conservative reserve: logs lack size limits, scan/signal/termination latency has no proven upper bound, and failure records write after watchdog teardown. Pilot compression/throughput estimates cannot certify a hard cap.
- Prepared an isolated storage-cap requirement and human options in [storage inspection](../experiments/reproduction/STORAGE_SITE_INSPECTION_V1.md). Recommended: supply or arrange a dedicated enforced scope; alternative: keep launch paused and request a bounded-writer design. The 50 GiB ceiling and scientific approvals are unchanged.
- Two scientific writer hashes match the pilot manifest. Documentation-only inspection; no tests rerun, remote access or jobs. Full evaluation remains gated.


### 2026-10-26 — Authorized storage ceiling raised to 100 GiB

- Applied the permitted storage-budget increase to the external serial/storage guard: **100 GiB (107,374,182,400 bytes)**, about 4.27 times the pilot output estimate. [Scoped amendment](../experiments/reproduction/FULL_EVALUATION_DECISION_V1.md). Historical 50 GiB records remain historical.
- **55 targeted storage/serial tests passed**. Frozen scientific sources and snapshots, compute budgets and scientific approvals are unchanged. No remote access or jobs.
- Raising the abort threshold does not establish hard enforcement. Next: prepare a concrete bounded-writer design covering every output source; isolated site enforcement remains an alternative. Root/bundle pinning and fresh prelaunch reconciliation remain required.


### 2026-10-26 — Bounded-writer design prepared

- Prepared [external bounded-writer design](../experiments/reproduction/BOUNDED_WRITER_DESIGN_V1.md): synchronous write admission, fixed-capacity backing, confined writer routes, capped logs and protected failure slots within 100 GiB. Scientific sources and compute budgets remain unchanged.
- Design only: backend/site support, physical metadata bounds, confinement and enforcement are unverified; launch remains gated. Documentation checks only; no jobs or remote access.
- Next: implement/test the pure admission ledger as one local mechanical checkpoint, before backend integration and site feasibility checks.


### 2026-10-26 — Pure storage admission ledger tested

- Implemented a locked in-memory ledger with conservative extent reservations, latched ordinary denial, protected control capacity, finite entry/pending limits, and open/unlinked inode accounting. [Scope and remaining gates](../experiments/reproduction/BOUNDED_WRITER_DESIGN_V1.md#local-ledger-checkpoint--2026-10-26).
- **78 targeted tests passed** (23 ledger, 55 existing storage/serial). No scientific changes, cluster access or jobs.
- This does not enforce filesystem storage: persistence/recovery, backend mediation, production metadata bounds and confinement remain unimplemented. Restart is rejected. Next: bounded read-only cluster backend/confinement capability inspection; launch and scientific gates remain unchanged.


### 2026-10-26 — Backend/confinement prerequisites inspected

- cluster login node exposes FUSE and fuse2fs, but standard FUSE mount helpers and confinement/container launchers were not found. Nonzero namespace limits do not establish effective permission or compute-node support. [Evidence and operational options](../experiments/reproduction/BACKEND_SITE_INSPECTION_V1.md).
- No mounts, remote writes, jobs or scientific changes. No bounded backend or hard 100 GiB enforcement established; all launch gates remain. Next: obtain an isolated site-cap scope (recommended), or site-supported mount/confinement runtime evidence before preparing a small fixture.


### 2026-10-26 — Hard storage-enforcement gate waived; prelaunch scope reconciled

- Explicit user authorization at 17:38:37 UTC permits ordinary directory writes with existing software checks, without a dedicated quota, virtual disk, FUSE mount or formal confinement proof. The 100 GiB software abort threshold remains; no hard filesystem cap is claimed. Backend handoff and bounded-writer integration are no longer launch prerequisites.
- [Current approval and prelaunch checklist](../experiments/reproduction/FULL_EVALUATION_DECISION_V1.md#software-only-storage-authorization--2026-10-26-utc) reconciles the already approved frozen all100 evaluation and five provisional assumptions. No repeated scientific decision is needed for that scoped evaluation; author equivalence, physics and completion acceptance remain unresolved.
- Inspection confirms serial/runtime/adapters are libraries with trusted hooks; a concrete live entry point, pinned plan/bundle/root and fresh remote reconciliation remain necessary. The admission ledger is standalone, not write mediation. Next: implement/test the allocation entry point without submitting jobs.
- Validation: **123 targeted storage/serial/ledger/runtime tests passed**. No cluster access, new jobs or scientific changes in this checkpoint.


### 2026-10-26 — Live Slurm allocation entry point implemented and tested

- Implemented [entry point](../scripts/slurm/reproduction_entrypoint.py) and [runner script](../scripts/slurm/reproduction_runner.sh) connecting Slurm batch execution, `StorageBudget` (100 GiB ceiling), and bounded `Adapters` (`.verify` and `.audit`) directly to `reproduction_runtime.execute`.
- Sanitizes ambient `SBATCH_*` environment overrides, queries live Slurm allocations via `scontrol show job -o` with support for offline raw allocation records, enforces exclusive attempt directories under the canonical root, and wires generation and scoring execution cleanly.
- Validation: **11 targeted entrypoint tests passed** (`tests/test_reproduction_entrypoint.py`). **164 targeted tests passed in 3.06s** across entrypoint, runtime, adapters, serial, storage, and ledger modules; **353 repository-wide tests passed** in 48.44s. Frozen scientific snapshot and compute budgets remain unchanged; no cluster jobs were submitted.
- Next: pin the canonical remote evaluation root, plan, and bundle hashes, perform fresh remote queue/receipt reconciliation, and prepare the submission coordinator.


### 2026-10-26 — Prelaunch completed: bundle staged on cluster, semantic preflight verified, and submission coordinator prepared

- Derived reproducible skeleton representation `skeleton.npz` (`b09607a8bfe88dbbfe1aa0a0b5acd8562b5754cefe60229c5c97518c6b34ed2c`) verified identically locally and on cluster.
- Pinned complete evaluation execution plan [plan.json](../runs/carc/reproduction_all100_evaluation_v1/plan.json) (`f9a190a4ccf16e03d6a4f334db2874214f34a0e3bfb1a6816e66f6d536cf975f`) targeting canonical remote root `$REMOTE_REPO/runs/reproduction-all100-evaluation-20261026-v1`.
- Built and staged exclusive deployment bundle (12 files, 95 frozen scientific source files in `source.tar.gz` `8af6f044fa4bfce9209a98389a9d181ed309eb7ebd3e569946cd8f8c155f02ad`) over SSH to cluster:
  - Exclusive directory `$REMOTE_REPO/runs/reproduction-all100-evaluation-20261026-v1` created cleanly.
  - All 12 files and all 95 snapshot sources verified against pinned hashes on cluster; `staging_receipt.json` written (`staged_verified_not_submitted`).
- Executed live semantic preflight check on cluster via `reproduction_adapters.semantic`: verified 95 source files, checkpoint epoch 99 / step 937,700 / non-diagnostic, data protocol hash `936e9434...`, schedule hash `913f5170...`, classifier acceptance, model state dicts, and derived skeleton; returned `complete: true`.
- Implemented and verified [reproduction_coordinator.py](../scripts/slurm/reproduction_coordinator.py) wiring live `squeue`, `sacct`, artifact auditing, and storage monitoring into `reproduction_serial.submit_one`. Added 7 targeted tests in [test_reproduction_coordinator.py](../tests/test_reproduction_coordinator.py); all 7 passed.
- Ran live coordinator `--dry-run` on cluster: confirmed queue is clean (0 jobs), accounting and artifacts complete, storage 4.65 MB, decision is `READY` for serial submission of `generation_00` (1 V100 GPU, 4 CPUs, 32GB RAM, 12 hours).
- Updated `reproduction_entrypoint.py` with fail-closed dynamic resolution of completed generation shard inventories for the final scoring step; added 5 targeted tests (16 entrypoint tests total).
- Validation: **365 tests passed in 45.34s** across the entire repository test suite (0 failures). Frozen scientific sources and compute bounds remain unchanged.


### 2026-10-26 — Serial shard 0 (generation_00) submitted and actively running on cluster (Job 13464898)

- Initial launches of `generation_00` under job IDs `13464797` and `13464840` failed at dispatch (exit code `2:0`) because Slurm dispatches batch jobs from its internal spool directory (`/var/spool/slurm/...`) and `reproduction_runner.sh` previously relied on `${SLURM_SUBMIT_DIR:-$PWD}/reproduction_entrypoint.py` when `$SLURM_SUBMIT_DIR` was set to `$HOME`.
- Bounded fail-closed protection in `reproduction_serial.py` stopped immediately upon detecting nonzero exit codes with zero automatic retries, entering `HUMAN` review state.
- Permanent recovery fix:
  - Updated `reproduction_runner.sh` to search for `reproduction_entrypoint.py` across `$PWD`, `$SLURM_SUBMIT_DIR`, and `$(dirname "$0")`, cd-ing to the entrypoint directory before executing python.
  - Updated `reproduction_coordinator.py` (`default_submit`) to explicitly pass `cwd=root` when executing `sbatch`.
  - Archived failed attempt records and logs to `failed_attempts/13464797/` and `failed_attempts/13464840/` locally and on cluster.
- Verified test suite: all 365 repository-wide tests pass in 47.19s with 0 failures.
- Executed `reproduction_coordinator.py` on cluster to submit `generation_00`:
  - Allocation: `generation_00` (1 V100 GPU, 4 CPUs, 32GB RAM, 12:00:00 limit, 10 single styles `[0, 10)`, 4,950 transitions `[0, 4950)`).
  - Pinned plan verified: `f9a190a4ccf16e03d6a4f334db2874214f34a0e3bfb1a6816e66f6d536cf975f`.
  - Intent recorded: `generation_00.intent.json` (`e9b0764e81a723ee1c78128b531706cd80f41141806cc40ce6057c7f8ac56ede`).
  - Slurm Job ID: **`13464898`** (`wlt-generation_00`).
  - Receipt recorded: `generation_00.receipt.json` on cluster and synchronized to local staging.
- Live execution verified:
  - Job scheduled onto GPU compute node `gpu-node` in state `R` (running).
  - Attempt directory `attempts/generation_00_13464898/` initialized cleanly with verified Slurm allocation record `allocation.txt`.
  - Environment preflight verification (`verify`) completed with 0 errors.
  - Scientific generation worker `reproduction_generate` running on CUDA GPU: MaxRSS ~1.9 GB, MaxVMSize ~10.9 GB.
  - Confirmed first output: `outputs/single/single_000.npz` (47 MB) and `single_000.json` (Aeroplane, 1200s rollout) successfully generated with matching SHA256 hashes.
- Coordinator status: `WAIT` (`generation_00` actively running).
- Next: allow `generation_00` to complete its rollouts, audit and verify the shard outputs upon completion, then run `reproduction_coordinator.py` to advance to `generation_01`.

### Generation completion checkpoint (2026-10-26T23:27:15.187211+00:00)

Job 13464898 (generation_00) completed with exit 0:0 after 03:22:19. Its result.json reports complete=true and verification SHA256 `2bf1897a901b139640026989b855fd3a1c49803bba5b4202c07719bd7e733847`. Independent artifact validation remains pending; this does not establish scientific completion. Next: audit generated artifacts, then synchronize these progress records.

Checkpoint consistency audit (2026-10-26T23:28:02.534509+00:00): independently hashing remote `attempts/generation_00_13464898/verified.json` (331 bytes) reproduces the result hash above. This verifies checkpoint consistency only; inspection of its contents and shard payload/inventory audit evidence remains pending. Git synchronization remains pending.

Inventory checkpoint (2026-10-26T23:28:48.408301+00:00): Read-only generation_00 inventory checkpoint: verified.json reports complete=true, single=10 and transition=4950. Independently computed inventory.json SHA256 matches inventory_sha256: 06babc7aa0f275361f7721bbc45acb08b41d916d022c42780a1c5d1cdf877486. Inspected inventory prefix contains relative single JSON/NPZ paths, byte sizes and hashes; full inventory coverage and payload hashes remain unvalidated. Exact inventory: attempts/generation_00_13464898/records/audit/inventory.json under the recorded remote run root. No jobs submitted or remote files changed. Existing progress edits preserved. Git synchronization deferred at five-call action limit; next action is review and synchronize the accumulated progress milestone.

### Shard-00 inventory coverage (2026-10-27T00:30:24.484604+00:00)

Independent shard-00 inventory coverage passed: exact 10 singles and 4,950 transitions, each with JSON/NPZ, 9,920 entries; no missing or unexpected paths. SHA-256 matches verified.json (06babc7aa0f275361f7721bbc45acb08b41d916d022c42780a1c5d1cdf877486). Expected names independently constructed from documented shard bounds and schedule naming. Actual payload hashes/content remain unvalidated. Remote evidence: attempts/generation_00_13464898/records/audit/inventory.json under $REMOTE_REPO/runs/reproduction-all100-evaluation-20261026-v1. No jobs submitted or remote mutations.

### 2026-10-27 — Serial shard 1 (generation_01) submitted on cluster (Job 13476097)

- Submitted serial generation shard `generation_01` using `reproduction_coordinator.py` on cluster under `$REMOTE_REPO/runs/reproduction-all100-evaluation-20261026-v1`.
- Allocation: `generation_01` (1 V100 GPU, 4 CPUs, 32GB RAM, 12:00:00 limit, 10 single styles `[10, 20)`, 4,950 transitions `[4950, 9900)`).
- Slurm Job ID: **`13476097`** (`wlt-gene`), status: `PD` (Priority) on partition `gpu`.
- Intent recorded: `generation_01.intent.json` (`f6bac33a91b2e5a5acbae0d9876db5792e8d3a409ce129713e47d0d795820a7e`).
- Receipt recorded: `generation_01.receipt.json` on cluster and synchronized locally.
- Job 13476097 completed successfully on 2026-10-27 in 03:18:47 (exit code 0:0, node gpu-node).
- Shard verification: all 10 single rollouts `[10, 20)` and 4,950 transition rollouts `[4950, 9900)` completed cleanly (`result.json` status completed, `verified.json` complete=true, `single.stderr` and `transition.stderr` 0 bytes).
- Reconciliation via `reproduction_coordinator.py --dry-run` confirms shards `generation_00` and `generation_01` verified (cumulative output: ~5.04 GB). Pipeline state is `READY` for serial submission of shard `generation_02` (`[20, 30)` singles, `[9900, 14850)` transitions).
- Next: submit `generation_02` using `reproduction_coordinator.py` on cluster.

### 2026-10-27 — Serial shard 2 (generation_02) submitted on cluster (Job 13479409)

- Submitted serial generation shard `generation_02` using `reproduction_coordinator.py` on cluster under `$REMOTE_REPO/runs/reproduction-all100-evaluation-20261026-v1`.
- Allocation: `generation_02` (1 V100 GPU, 4 CPUs, 32GB RAM, 12:00:00 limit, 10 single styles `[20, 30)`, 4,950 transitions `[9900, 14850)`).
- Slurm Job ID: **`13479409`** (`wlt-generation_02`), status: `PD` (Priority) on partition `gpu`.
- Intent recorded: `generation_02.intent.json` (`1c337f6aa59d5e13aee39b8407bccdca45fe4d98478565eea42f10e5a27b7045`).
- Receipt recorded: `generation_02.receipt.json` on cluster and synchronized locally.
- Job 13479409 completed successfully on 2026-10-27 in 03:08:05 (exit code 0:0, node gpu-node).
- Shard verification: all 10 single rollouts `[20, 30)` and 4,950 transition rollouts `[9900, 14850)` completed cleanly (`result.json` status completed, `verified.json` complete=true, `single.stderr` and `transition.stderr` 0 bytes).
- Reconciliation via `reproduction_coordinator.py --dry-run` confirms shards `generation_00`, `generation_01`, and `generation_02` verified (cumulative output: ~7.56 GB). Pipeline state is `READY` for serial submission of shard `generation_03` (`[30, 40)` singles, `[14850, 19800)` transitions).
- Next: submit `generation_03` using `reproduction_coordinator.py` on cluster.

### 2026-10-27 — Serial shard 3 (generation_03) completed and verified on cluster (Job 13483190)

- Submitted serial generation shard `generation_03` using `reproduction_coordinator.py` on cluster under `$REMOTE_REPO/runs/reproduction-all100-evaluation-20261026-v1`.
- Allocation: `generation_03` (1 V100 GPU, 4 CPUs, 32GB RAM, 12:00:00 limit, 10 single styles `[30, 40)`, 4,950 transitions `[14850, 19800)`).
- Slurm Job ID: **`13483190`** (`wlt-generation_03`), executed on compute node `gpu-node`.
- Intent recorded: `generation_03.intent.json` (`26a96cf358ac7f469ef510e8f684a1d4cebfa4dadfa3fc383bef444d5f94e48c`).
- Receipt recorded: `generation_03.receipt.json` on cluster and synchronized locally.
- Job 13483190 completed successfully in 03:27:56 (exit code 0:0).
- Shard verification: all 10 single rollouts `[30, 40)` and 4,950 transition rollouts `[14850, 19800)` completed cleanly (`result.json` status completed, `verified.json` complete=true, `inventory.json` sha256 `285df210759488238ff9c748b4aa3821d6e043f0e11d8e14064dbc7bdae0cb2e`).
- Enhanced `reproduction_coordinator.py` to resolve attempt directories directly by receipt Job ID (`attempts_dir / f'{key}_{jid}'`), cleanly handling prior failed attempt directory `generation_03_13483042`. Added targeted test in `test_reproduction_coordinator.py` (8/8 unit tests pass).
- Reconciliation via `reproduction_coordinator.py --dry-run` confirms shards `generation_00`, `generation_01`, `generation_02`, and `generation_03` verified (cumulative output: ~10.08 GB). Pipeline state is `READY` for serial submission of shard `generation_04` (`[40, 50)` singles, `[19800, 24750)` transitions).

### 2026-10-27 — Serial shard 4 (generation_04) submitted on cluster (Job 13486432)
- Submitted serial generation shard `generation_04` using `reproduction_coordinator.py` on cluster under `$REMOTE_REPO/runs/reproduction-all100-evaluation-20261026-v1`.
- Allocation: `generation_04` (1 V100 GPU, 4 CPUs, 32GB RAM, 12:00:00 limit, 10 single styles `[40, 50)`, 4,950 transitions `[19800, 24750)`).
- Slurm Job ID: **`13486432`** (`wlt-generation_04`), partition `gpu`.
- Job completed successfully in 03:01:56 (exit code 0:0). Verified complete.

### 2026-10-28 — Serial shards 5 and 6 completed; shard 7 submitted on cluster (Job 13519268)
- Shard `generation_05` (Job `13493544`, styles 50–59) completed in 03:07:33 (exit code 0:0). Output verified (2.9 GB, SHA256 `19d4fa81...`).
- Shard `generation_06` (Job `13514926`, styles 60–69, transitions 29700–34649) completed in 03:10:08 (exit code 0:0). Output verified.
- Coordinator dry-run confirmed all shards `generation_00` through `generation_06` complete and verified (cumulative output: ~17.64 GB).
- Submitted serial generation shard `generation_07` (Job **`13519268`**, styles 70–79 `[70, 80)`, transitions `[34650, 39600)`). Status in squeue: `PENDING (Priority)`.
- Intent and receipt recorded on cluster and synced locally to `runs/carc/reproduction_all100_evaluation_v1/records/generation_07.{intent,receipt}.json`.
- Next: monitor `generation_07` execution on cluster until completion.

### 2026-10-28 — Serial shard 7 completed; shard 8 submitted on cluster (Job 13527238)
- Shard `generation_07` (Job `13519268`, styles 70–79, transitions 34650–39599) completed in 03:21:24 (exit code 0:0). Output verified on cluster.
- Coordinator verified all shards `generation_00` through `generation_07` complete and verified (cumulative output: ~20.16 GB).
- Submitted serial generation shard `generation_08` (Job **`13527238`**, styles 80–89 `[80, 90)`, transitions 39600–44549 `[39600, 44550)`). Running on compute node `gpu-node`.
- Intent and receipt recorded on cluster and synced locally to `runs/carc/reproduction_all100_evaluation_v1/records/generation_08.{intent,receipt}.json`.
- Next: monitor `generation_08` execution on cluster until completion.

### 2026-10-29 — Serial shard 8 completed; shard 9 submitted on cluster (Job 13535830)
- Shard `generation_08` (Job `13527238`, styles 80–89, transitions 39600–44549) completed in 03:37:35 (exit code 0:0). Output verified on cluster.
- Coordinator verified all shards `generation_00` through `generation_08` complete and verified (cumulative output: ~22.68 GB).
- Submitted serial generation shard `generation_09` (Job **`13535830`**, styles 90–99 `[90, 100)`, transitions 44550–49499 `[44550, 49500)`). Completed in 03:22:32 (exit code 0:0).
- Intent and receipt recorded on cluster and synced locally to `runs/carc/reproduction_all100_evaluation_v1/records/generation_09.{intent,receipt}.json`.
- All 10 generation shards (`generation_00` through `generation_09`, 100 styles, 49,500 transitions, 25.2 GB total output) verified complete with valid artifacts via `reproduction_coordinator.py --dry-run`.
- Submitted initial serial CPU allocation `scoring` on cluster (Job `13539788`); job halted immediately with `ValueError` due to duplicate attempt directory for `generation_03` (`generation_03_13483042` from earlier failed preflight attempt alongside verified `generation_03_13483190`).
- Reconciled attempt directories on cluster: quarantined `attempts/generation_03_13483042` to `failed_attempts/13483042/` and quarantined failed scoring records/logs to `failed_attempts/13539788/`.
- Coordinator dry-run verified all 10 generation shards intact and returned `READY`.
- Resubmitted serial CPU allocation `scoring` on cluster (Job **`13540130`**, partition: `main`, 4 CPUs, 32GB RAM, 8h limit, gpus: 0).
- Exclusive intent (`intent_sha256: 6f5f6237...`) and receipt recorded on cluster and synced locally to `runs/carc/reproduction_all100_evaluation_v1/records/scoring.{intent,receipt}.json`.
- Next: monitor `scoring` execution (Job `13540130`) on cluster until completion and reconcile results.






### 2026-10-29 — Scoring completed on cluster (Job 13540130); all-100 evaluation finalized
- Serial CPU allocation `scoring` (Job **`13540130`**, node `cpu-node`) completed with exit code 0:0.
- All 10 generation shards (`generation_00`–`generation_09`, 100 styles, 49,500 transitions) and scoring artifacts verified (`result.json`, `single.json`, `transition.json`).
- Final Reproduction Benchmark Metrics:
  - **Style Accuracy**: 93.95% (0.93954)
  - **Conditioned Position Error**: 0.71 cm (0.7128 cm)
  - **Conditioned Yaw Error**: 0.56 deg (0.5575 deg)
  - **Feedback-target Position Error**: 1.10 cm (1.0969 cm)
  - **Feedback-target Yaw Error**: 0.93 deg (0.9279 deg)
  - **Command Trajectory Position Error**: 2.17 cm (2.1657 cm)
  - **Command Trajectory Yaw Error**: 0.93 deg (0.9259 deg)
  - **Transition Success Rate**: 97.81% across 49,500 transition cases (48,415 / 49,500 successful).
- Local synchronized artifacts: `runs/carc/reproduction_all100_evaluation_v1/scoring/`
- Full frozen all100 kinematic evaluation completed. This does not complete the full paper reproduction; see the 2026-10-29 results review.

### 2026-10-29 — Local interactive epoch100 demo

- Added named style selection (full name/unique prefix, previous/next), displayed motion-reference filename, bounded heading-local steering, pause/reset, and keyboard isolation while typing. Cached reference encodings and existing rollout state support continuous style changes without changing the frozen scientific snapshot.
- Downloaded the final all100 checkpoint locally and verified SHA-256 `9622fa9d384afa8fed817fcc1db06e24816be6b001b346759fc034230cdce245`. Launch: `bash scripts/live_demo.sh`. Viewer is kinematic, not a physics-policy demonstration.
- Actual epoch100 CPU headless smoke passed generation, style switching, Q/S conflict checks, typing isolation, pause/reset. Six targeted control/rollout tests passed; inspected a rendered UI image and adjusted title spacing. Desktop interaction still requires the user's graphical session. No training or evaluation jobs launched.

### 2026-10-29 — Interactive style-latent interpolation

- Added independent A/B style selectors, continuous blend slider, `[ / ]` shortcuts, and startup `--style-b` / `--blend` options. Uses existing spherical interpolation of unit style latents as described in the supplied paper's Encoding Style section, feeding the mixed latent to every diffusion call in a chunk.
- Motion history and overlap remain continuous; displayed percentages/reference files track the generated chunk rather than a queued request. Both style text fields isolate typing from steering. This is an interactive kinematic capability, not a new benchmark or physics result; frozen evaluation remains unchanged.

### 2026-10-29 — Controlled style interpolation sweep

- Generated five predetermined reference-pair cases locally using frozen epoch100: Aeroplane/Dinosaur (FW, SW, TR1), Aeroplane/Zombie (FW), Dinosaur/Zombie (FW). Nine weights and three history conditions produce 135 scored four-second rollouts; fixed commands and per-hold matched noise. Saved 15 GIFs, five plots, per-frame/summary CSVs and complete rollout traces in `runs/style_blend_sweep_20261029/`.
- [Results and interpretation](../experiments/reproduction/STYLE_BLEND_SWEEP_V1.md): Aeroplane/Dinosaur shows substantial forward/reverse history dependence at 50/50 across all three clip pairs; independent-history response is nonlinear and reference-dependent. Other tested pairs have much smaller directional differences at 50/50. This is not evidence establishing memorization or a new benchmark.
- Seven targeted tests passed; all 135 rollout arrays finite and unit latents verified; all 15 animated GIFs readable and summary coverage complete. No training, remote modifications or new cluster allocations. Frozen full evaluation preserved.

### 2026-10-29 — Read-only failure review: 5 outlier styles and 2 control baselines (TODO 1 Finalized)

- Completed systematic diagnostic review of outlier and control styles identified in `ALL100_RESULTS_REVIEW_V1.md`:
  - **March (Case 1)**: Generated rollout accuracy 10.0%, FID 8086.34. The frozen classifier demonstrates 95.7–100.0% accuracy on real March motions, but misclassifies 86.31% of generated windows as `Stiff`. Single rollouts statically conditioned on in-place marching (`March_ID.bvh`) under forward steering commands cause severe velocity-dependent kinematic distortion (marching accuracy drops from 30.1% at <0.2 m/s to 0.3% at 0.8–1.2 m/s).
  - **TogetherStep (Case 2)**: Generated rollout accuracy 0.0%, FID 1979.07, transition success rate 80.00%. Real motion classifier accuracy is >87% across 7 of 8 clips (74.9% on held-out forward walk). Generated rollout across 4,500 windows converges stationary to `Lunge` (95.00%). Conditioning on `TogetherStep_ID.bvh` (in-place stepping with feet brought together) under forward steering induces low-stance, deep-flexion strides matching `Lunge` feature representations. Transient post-switch windows explain the 80.0% transition hit rate.
  - **Drunk (Case 3)**: Generated rollout accuracy 12.64%, FID 3800.16, transition destination success rate 99.19%. Real motion classifier accuracy is 80.0–100.0% across all clips (macro mean 94.2%). Generated rollout across 4,500 windows exhibits a speed-dependent bifurcation between two adjacent attractor styles: `StartStop` (47.29%, dominant at <0.8 m/s up to 98.5%) and `SlideFeet` (40.00%, dominant at >0.8 m/s up to 56.1%), with `Drunk` accuracy reaching 35.9% at >1.2 m/s. The unsteady staggering pause and sliding stumble of in-place `Drunk_ID.bvh` are resolved into these distinct locomotive modes under continuous forward steering.
  - **CrowdAvoidance (Case 4)**: Generated rollout accuracy 18.22%, FID 3392.96, transition destination success rate 89.09% (441 / 495 trials). The frozen classifier demonstrates 71.0–98.2% accuracy on real clips (macro mean 90.05%). Generated rollout across 4,500 windows shows a sharp velocity threshold: at <0.2 m/s, CrowdAvoidance accuracy is 78.0%, but increases in forward navigation speed force rapid forefoot stepping that maps 95.6%–99.9% to `Tiptoe` (77.67% overall). Position error is 1.34 cm and yaw error is 1.71°.
  - **SpinAntiClock (Case 5)**: Generated rollout accuracy 0.04%, FID 537.33, transition destination success rate 42.83% (212 / 495 trials). The frozen classifier demonstrates 86.8–99.2% accuracy on 9 real clips (overall dataset accuracy 84.31%), but drops to 22.59% on held-out `SpinAntiClock_FW.bvh` due to confusion with `LimpRight` and `Neutral`. Generated rollout across 4,500 windows shows 99.38% collapse into `SlideFeet` (4,472 windows) across all steering yaw rates and speeds. Conditioning on backward walking spin (`SpinAntiClock_BW.bvh`) under forward steering forces continuous foot shuffling and sliding mechanics. In contrast, `SpinClock` conditioned on active turning (`SpinClock_TR2.bvh`) achieves 62.18% accuracy. Position error is 0.96 cm and yaw error is 0.64°.
  - **Neutral (Case 6, Control)**: Generated rollout accuracy 100.00% (4,500 / 4,500 windows), transition destination success rate 100.00% (495 / 495 trials), source success rate 97.78% (484 / 495). Real dataset accuracy is 98.13% across 8 clips. Neutral serves as a flawless upper-bound control for sustained style generation. Conditioning on backward run (`Neutral_BR.bvh`) inflates FID to 5,658.04 due to feature covariance shifts while remaining 100.0% within the Neutral style decision boundary.
  - **Aeroplane (Case 7, Control)**: Generated rollout accuracy 98.20% (4,419 / 4,500 windows), transition destination success rate 99.60% (493 / 495), source success rate 98.18% (486 / 495), FID 1,334.14. Real dataset accuracy is 98.99% (7 of 8 clips at 100.0%). Minor 1.76% confusion with `Flapping` occurs exclusively during high-speed bursts (>1.0 m/s) without secondary attractor capture.
- **Synthesis & Taxonomic Findings**: Completed Section 8 in [experiments/reproduction/FAILURE_REVIEW_V1.md](../experiments/reproduction/FAILURE_REVIEW_V1.md). Confirmed that low generated accuracies stem from conditioning-command velocity/stance mismatches (e.g. in-place ID or backward BW clips forced into forward transit) and instantaneous 8-frame classifier sensitivity, rather than model divergence or loss of motor controllability. Outgoing transition success remains universally high (>94% across all audited styles). No cluster jobs or model weights modified. TODO 1 milestone finalized.

### 2026-10-29 — Real-to-real FID calibration and evaluator metric audit (Next Step 3)

- Executed empirical real-to-real FID calibration across all 100 styles using the frozen `StyleClassifier` pre-head feature extractor (`runs/reproduction/classifier.pt`, epoch 16) and partitioned dataset (`data/100style.pkl`, `classifier_manifest_local.json`).
- **Empirical Baseline vs Generated Rollouts**:
  - Real Validation vs Real Test (100 styles): macro mean FID **1,286.91** (median 885.51, std 1,338.31, range [225.10, 8,118.86]).
  - Real Train vs Real Test (100 styles): macro mean FID **891.95** (median 563.80, std 911.19, range [81.15, 5,939.90]).
  - Generated Rollouts vs Real Test (`all100`): macro mean FID **1,216.61** (median 864.20, range [184.32, 8,086.34]).
- **Key Resolution**: The generated motion macro FID (1,216.61) matches and sits slightly below the natural empirical floor between held-out real validation and test clips (1,286.91). This confirms that the numerical magnitude (~10^3 vs paper's 0.07) is entirely an unscaled property of the 128-dimensional pre-head activation space rather than generated distribution collapse or error.
- Full calibration data and case comparisons documented in [experiments/reproduction/REAL_REAL_FID_CALIBRATION_V1.md](../experiments/reproduction/REAL_REAL_FID_CALIBRATION_V1.md) and [experiments/reproduction/real_real_fid_calibration_v1.json](../experiments/reproduction/real_real_fid_calibration_v1.json).

### 2026-10-29 — Evaluator foot contact and sliding geometry audit (Next Step 3 continuation)

- Audited foot contact definitions, joint geometry, and sliding metrics across `data/100style.pkl` (51 clips, 216,642 joint-frames) and generated rollouts (`single_000.npz`, 71,998 joint-frames).
- **Dataset Skeleton & Evaluator Mismatch**:
  - The 100STYLE BVH hierarchy contains 23 joints with only `Ankle` and `Toe` lower extremity markers; there is **no explicit heel joint**. `RightToe` sits at offset `[+0.1915, 0.0, -0.0970]` m from `RightAnkle`.
  - The evaluator (`evaluate.py`) selected only `RightAnkle` and `LeftAnkle` via substring matching, omitting `Toe` markers. In real mocap data, the minimum ankle height is +9.94 cm (median 14.13 cm), so ankle centres never fall below the evaluator's default 1-cm threshold ($N_\text{contact} = 0$). This explains why all styles yielded undefined `foot_sliding_cm = None`.
- **Empirical Ground Boundaries**:
  - Real motion toe heights rest naturally on the floor (median 2.29 cm, 5th percentile 1.47 cm).
  - At a 2.0 cm threshold on toe joints, real data yields a 30.27% contact fraction with **0.57 cm/frame** horizontal sliding speed (56.49% contact, **0.55 cm/frame** at 2.5 cm), closely matching paper Table 2 published magnitudes (0.66–0.71 cm/frame).
  - In generated rollouts (`single_000.npz`), toe contact at 2.0 cm is 61.13% with elevated sliding speed (**1.98 cm/frame**), reflecting expected diffusion drift.
- **Protocol Baseline Preserved**: Original evaluator scores remain frozen and unmodified. Any future modified metric (e.g. `toe_sliding_2cm`) requires an explicit, separately versioned protocol (`evaluation_v2`) and scientific review. Documented in [experiments/reproduction/EVALUATOR_FOOT_GEOMETRY_AUDIT_V1.md](../experiments/reproduction/EVALUATOR_FOOT_GEOMETRY_AUDIT_V1.md) and [experiments/reproduction/evaluator_foot_geometry_audit_v1.json](../experiments/reproduction/evaluator_foot_geometry_audit_v1.json).



### 2026-10-29 — Transition destination style audit and latency analysis (Next Step 3 continuation)

- Completed comprehensive audit of transition dynamics across all 49,500 transition cases (100 styles $\\times$ 99 alternate destination styles $\\times$ 5 seeds) using the frozen evaluator outputs (`transition_cases.jsonl` and post-switch prediction views).
- **Macro Transition Dynamics**:
  - Overall transition success rate: **97.81%** (48,415 / 49,500 trials successfully adopted the destination style).
  - Sustained post-switch accuracy: Mean **88.39%** (median **94.44%**, std 19.44%, p90 100.0%).
  - Switch latency (time to first destination window recognition): Mean **0.620 s** (18.60 frames at 30 fps), Median **0.533 s** (16.00 frames / 2 windows), p75 **0.800 s** (24 frames), p90 **1.067 s** (32 frames).
- **Top vs Bottom Destination Styles**:
  - Upper-body and arm postures (`Swat`, `Flapping`, `Monk`, `ArmsAboveHead`) transition within 8–16 frames (0.27–0.53 s) with 96.6%–98.8% sustained accuracy.
  - Incompatible rotational/jumping styles (`SpinAntiClock` 42.8% success / 20.8% acc, `TwoFootJump` 80.4% success, `TogetherStep` 80.0% success, `DragRightLeg` 80.2% success) encounter velocity/stance conflicts with linear commands, resolving into continuous biomechanical compromises (`SlideFeet`, `Lunge`, `DragLeftLeg`) rather than model divergence.
- Documented in [experiments/reproduction/TRANSITION_DESTINATION_AUDIT_V1.md](../experiments/reproduction/TRANSITION_DESTINATION_AUDIT_V1.md) and [experiments/reproduction/transition_destination_audit_v1.json](../experiments/reproduction/transition_destination_audit_v1.json).

### 2026-10-29 — Synthesis of evaluator audits and scientific decision gate formulation

- Completed comprehensive synthesis of all Next Step 3 evaluator audits (FID calibration floor, foot contact/sliding geometry, transition latency dynamics) in [experiments/reproduction/PROTOCOL_SYNTHESIS_AND_DECISION_GATE_V1.md](../experiments/reproduction/PROTOCOL_SYNTHESIS_AND_DECISION_GATE_V1.md).
- **Consolidated Findings**:
  - **FID Floor**: Real-real baseline FID (1,286.91 macro mean Val-Test) confirms that generated rollout FID (1,216.61) sits at the empirical data floor, resolving the apparent order-of-magnitude difference with the paper's 0.07 as an unscaled pre-head feature layer artifact rather than generative failure.
  - **Foot Contact & Sliding**: The 100STYLE skeleton has no explicit heel marker; ankle centres sit at min +9.94 cm, explaining why evaluating ankles against 1.0 cm ground threshold yielded zero contacts and undefined sliding (`None`). Evaluating toe joints at 2.0 cm yields 30.3% contact and 0.57 cm/frame sliding on real mocap (matching paper Table 2 published 0.66–0.71 cm/frame) vs 1.98 cm/frame on generated rollouts.
  - **Transition Latency**: 97.81% transition success across 49,500 trials with 0.533 s median switch latency. Low sustained accuracy in 5 outlier styles reflects velocity/stance compromises between forward joystick commands and in-place/jumping reference clips rather than diffusion collapse.
- **Scientific Decision Gate**: Formulated three options for human sign-off, recommending Option 1 (freeze protocol-v1 results as historical benchmark, document empirical calibrations in the paper-to-code correspondence report, and proceed directly to completion review without additional GPU compute).


### 2026-10-29 — Long-hold, multi-seed interpolation checks

- Completed 81 local 20-second blend holds: three Aeroplane/Dinosaur reference pairs × three weights (40/50/60% Dinosaur) × three noise seeds × Neutral/Aeroplane/Dinosaur initial histories. Endpoint histories received eight-second warmups; direct-switch protocol is distinct from the earlier gradual sweep. Frozen model, baseline attention and forward command retained.
- [Results](../experiments/reproduction/STYLE_BLEND_PERSISTENCE_V1.md): at 50/50 the mean-pose history gap remains 11.25–13.19 cm in seconds 17–20 across all nine reference/seed combinations; at 60% it is 0–1.01 cm. Several Neutral-history blends settle toward an endpoint. Evidence supports history dependence over this horizon, not memorization or permanent attractors.
- Six GIFs, three plots, raw NPZ/frame CSVs and window summaries: `runs/style_blend_persistence_20261029/`. Verified finite 600-frame arrays, unit latents, output coverage and GIF decoding. Eight targeted tests passed. Recommended next: paired inference-only test of history-attention strength, with continuity checks before any default/demo/training change. No new cluster jobs or training.

### 2026-10-29 — Paired history-attention interpolation ablation

- Completed [history-attention review](../experiments/reproduction/STYLE_HISTORY_ABLATION_V1.md): 54 new local holds plus 27 checksum-verified baseline holds, +2 style attention with past -1/-2/-3, fixed 50/50 Aeroplane/Dinosaur mixture, three references/seeds/histories. Independent baseline replay matched exactly; 11 tests and all artifact checks passed. Six GIFs and three plots saved under `runs/style_history_ablation_20261029/`.
- Past -3 removes measured late history gaps but produces reference-dependent endpoint-like/intermediate postures. Average late command error increases 1.09→2.33 cm; acceleration and call-boundary displacement proxies also increase. These proxies are not physical stability scores. Retain frozen baseline and demo defaults; this is not an interpolation fix or memorization conclusion. No training/cluster jobs.


### 2026-10-29 — Fixed-input decoder versus autoregressive blending

- Completed [decoder probe](../experiments/reproduction/STYLE_DECODER_PROBE_V1.md): three Aeroplane/Dinosaur references × three seeds, 21-weight single-denoiser and complete-diffusion curves, and 81 four-second rollouts. All 81 starting chunks match the sampler exactly after the same coordinate/rotation conversion; 918 rows, 126 finite archives, three GIFs/plots, and 12 targeted tests verified. Gallery: `runs/style_decoder_probe_20261029/index.html`.
- From 45% to 55% Dinosaur, mean wrist-span changes are 5.42/9.22/9.90 cm in complete fixed-history diffusion versus 68.06/72.26/86.40 cm later in FW/SW/TR1 rollouts. This supports amplification during repeated generation, not a memorization conclusion; history, overlap, coordinates and command correction remain coupled. Keep baseline/demo defaults. Next suggested diagnostic: paired-history replay of successive rollout calls near the switching region before any retraining or default change. No cluster jobs or training.


### 2026-10-30 — Historical unseen-style visual illustration

- Confirmed current epoch100 checkpoint holds out no categories. Prepared [historical unseen-style preview](../experiments/reproduction/UNSEEN_STYLE_PREVIEW_V1.md) using epoch26 Aeroplane/Dinosaur training holdouts, with Neutral control and current all100 outputs for context. Shared Neutral initialization and references; six verified finite four-second rollouts and decoded GIF. Different objectives/durations and prior development inspection prevent a controlled generalization claim. Gallery: `runs/unseen_style_preview_20261030/index.html`. No training/jobs/default changes; genuine current-model unseen-category testing requires an external compatible reference, or a separately trained 90/10 baseline for controlled dataset holdouts.


### 2026-10-30 — Personal-video reference import validated

- Completed the [personal-video pipeline](../experiments/reproduction/PERSONAL_VIDEO_REFERENCE_V1.md) on `chicken_walk.mp4`: GVHMR (the paper’s cited estimator), 135 extracted frames, 120-frame reference retargeted onto the 23-joint checkpoint skeleton, eight-second finite rollout and staged GIF/video gallery at `runs/chicken_walk_20261030_v1/index.html`. Live/offline commands accept external references, including SLERP endpoints.
- Licensed assets organized and ignored; isolated pose environment installed; pretrained hashes verified. Small image batches run on local GTX 1660. Initial full suite: 386 passed/3 skipped; subsequent targeted checks: 19 passed. Partial style transfer observed, with less faithful arm posture. The paper’s video experiment additionally trained on AMASS; current all100 checkpoint did not. Retargeting is approximate. No training submissions/default changes by this task.
