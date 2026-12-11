# 100STYLE + AMASS training audit — 2026-10-31

**Verdict: the current joint-training run is not a valid research baseline. Its tensor format is compatible with the model, but AMASS geometry is semantically wrong, the 100STYLE split differs from the frozen baseline, and data/sampling provenance is insufficient.** This is backed by local real-motion probes, actual cluster cache inspection, matching local/remote source hashes, W&B configuration and a complete training-manifest inventory—not inferred from loss curves.

With the user's explicit approval, job **13606695** was cancelled after 30:05:38 elapsed. A separate copy of its last completed checkpoint preserves **epoch 25 / 614,000 optimizer steps**:

`$CLUSTER_SCRATCH/runs/cross_amass_v1/audit_20261031/last_completed_before_stop.pt`

SHA256: `e33fe3a764675fc65ea8de57d996a74a861ce04e088e7a131503a6909986e46a`. The original run directory and logs remain. Slurm subsequently showed no queued/running instance of this job. Do not automatically resume or relaunch this invalid protocol; retain its weights for diagnostic comparison only.

## Findings, in priority order

### P0 — AMASS world gravity is mapped to the wrong axis

[`preprocess_amass.py`](../../walk_like_that/data/preprocess_amass.py), lines 144–148 and 277–283, feeds raw AMASS poses/translations into the GVHMR-style y-up conversion. AMASS uses a z-up world convention, whereas GVHMR exports the gravity-aligned y-up motion consumed by our video adapter. These source conventions cannot be interchanged.

This is directly supported by the pinned GVHMR implementation: `hmr4d/dataset/pure_motion/amass.py:107` explicitly converts `az->ay`; `hmr4d/utils/geo/hmr_global.py:35` defines that transform as -90° about x. The conversion must act on world orientations/positions while preserving the body-local rotation conventions and correct pelvis pivot.

Observed on **actual cluster training cache** `BioMotionLab_NTroje/rub001/0000_treadmill_norm_poses.npz`: pelvis height is only **0.1097–0.1491 m**; median head height relative to pelvis is **-0.0040 m**. The current preprocessor's SHA matches cluster's exactly.

Independent real HumanEva walking probes:

| Clip | Current pelvis height range | Axis-only corrected range | Current / corrected median head above pelvis |
| --- | ---: | ---: | ---: |
| S1/Walking_3 | 0.226–2.054 m | 0.960–1.019 m | -0.004 / 0.633 m |
| S2/Walking_1 | 0.189–1.529 m | 0.952–0.984 m | -0.009 / 0.635 m |
| S2/Walking_3 | 0.185–1.545 m | 0.952–0.987 m | 0.001 / 0.635 m |

S1's original vertical translation range is just 0.061 m. The faulty conversion treats horizontal displacement as height, producing a 1.83 m height excursion and sideways walking poses. [Local animated comparison](../../runs/amass_audit_20261031/index.html). The right column corrects **only** the missing world-axis transform and still uses the synthetic rest skeleton; it is a diagnostic, not a completed fix. Grounding toes at zero and finite/FK checks cannot detect a coherent but wrongly oriented skeleton.

### P1 — Synthetic rest joints replace the actual AMASS body model

`preprocess_amass.py:72–96,277–282` uses a hand-written T-pose with pelvis `[0,1,0]` for every subject. It never reads `betas` or `gender` and never loads a fitted SMPL-H rest skeleton. Both bone-axis calibration and root-translation scaling depend on this invented geometry. The reference array matches the synthetic anatomy used in the external-reference tests; it is not a production SMPL-H body model.

AMASS's official tooling uses SMPL+H with subject shape parameters (16 betas in its original release). See [AMASS author documentation](https://github.com/nghorbani/amass). Our real GVHMR exporter, by contrast, obtains rest joints from the actual body model and checks pelvis semantics against a body-model forward pass.

Repair with the correct source-model family/version, shape and pelvis offset—or explicitly validate and document any neutral-shape approximation. An SMPL-X file is not automatically an exact substitute for SMPL-H. Hands/soft-tissue details that the 23-joint target cannot represent should be documented as omissions, not invented as joint measurements. Target bone lengths can still be fixed to the 100STYLE skeleton.

### P1 — The launched run bypasses the frozen 100STYLE split

[`train_cross_amass.slurm`](../../scripts/slurm/train_cross_amass.slurm):39–58 omits `--data-manifest`. Actual remote pickle and W&B configuration confirm:

- **98 training styles, 794 clips**, with Aeroplane and Dinosaur held out.
- `data_protocol_sha256 = null`.
- 392,947 100STYLE windows, versus the frozen all100 protocol's 300,053 windows / 610 training clips.

Thus it is not the frozen all100 model plus AMASS. It uses the older split and bypasses the frozen development/test clip partition. Existing all100 comparisons cannot silently treat these exposures as equivalent. It also previews Aeroplane/Dinosaur despite excluding them from training; those remain historical development cases, not untouched final unseen-style tests.

The paper does not specify the precise joint-training partition or AMASS mixture. Our all100 and unseen90_10 protocols are already explicit research choices; the launcher should select one and freeze its joint-data extension rather than falling back to historical pickle defaults.

### P1 — AMASS identity and sampling protocol are absent from checkpoint validation

[`train_diffusion.py`](../../walk_like_that/train_diffusion.py):74–89,95–108,139–143,200–208 checks/stores the 100STYLE pickle hash and optional 100STYLE protocol hash, but no AMASS file manifest, preprocessing identity, source hashes, stride, mixture policy or mixture RNG state. The preserved checkpoint confirms these omissions. W&B records the AMASS path/count/ratio, which is not a content-addressed resume contract.

Changing, removing or replacing AMASS while keeping the same 100STYLE/config passes the existing dataset checks. Such a resume can silently change the scientific experiment. Save and validate a joint manifest and sampling specification before allowing resume; corrected preprocessing should start a fresh run, not continue the corrupted checkpoint.

### P2 — Mixture sampling has deterministic coverage/weighting defects

[`dataset.py`](../../walk_like_that/data/dataset.py):283–313 fixes balanced length to twice the 100STYLE window count and maps AMASS indices through modulo arithmetic.

For **this actual run**, W&B and the manifest inventory agree on **346,393 AMASS windows** versus **392,947 100STYLE windows**. All usable AMASS windows are reached, but the **same first 46,554 windows are repeated every epoch**. The manifest starts with BioMotionLab_NTroje, so that subset receives 133,237 draws instead of its 86,683 unique windows. DataLoader shuffling changes order, not this weighting. The initial suspicion that most AMASS was never reached does **not** apply to this run.

The larger-dataset case is also broken: when AMASS has more windows than 100STYLE, the remaining AMASS suffix is permanently unreachable. A small executable probe with 10 style / 40 AMASS windows reaches only AMASS 0–9 in balanced mode. The 50% ratio mode instead visits only odd style indices and even AMASS indices in that probe. These are selection defects, not random sampling variance.

Use an explicitly specified, epoch-aware sampler that covers or uniformly samples the full source population, with a reproducible state. If preserving one visit per 100STYLE window per epoch, pair that pass with randomized AMASS draws/cycles and then shuffle the combined schedule. A 50/50 mixture is an implementation choice, not a reported paper parameter.

### P2 — Duplicate AMASS motions receive duplicate weight

The manifest contains both `Transitions` and `Transitions_mocap`. All **110 matching relative paths** were checked remotely: local quaternions and root positions are identical in every pair. Each copy contributes 2,449 windows, so 2,449 unique motion windows are duplicated before mixture sampling.

The inventory contains 11,610 cache files across seven directory names; 11,560 have usable windows. Deduplicate by canonical source identity/content before freezing the dataset. Path names alone are not sufficient for train/validation separation.

### P2 — Compatibility and preprocessing-cache validation are too permissive

`dataset.py:162–189` reads AMASS quaternions/root positions but ignores stored FPS and does not validate source skeleton metadata, offsets, finite values, quaternion norms or cache version. A probe deliberately storing `fps=20` is accepted by a 30-fps model. That would change perceived motion speed by 1.5×. This probe shows a missing guard; it does not establish that the active run's caches had incorrect FPS (their staging requested 30).

`CrossMotionDataset` does not assert that the two datasets have identical joint names/order, topology and target offsets. Both happen to use the intended 23-joint target in the audited setup, but an incompatible cache can otherwise silently enter training. The stored AMASS `features` array is ignored; validation must cover the quaternions/root arrays actually consumed.

`preprocess_amass.py:313–314` skips any existing output solely because the path exists. Cache files omit source/preprocessor/body-model/skeleton hashes. Consequently fixing the converter and rerunning staging in the same directory leaves the bad data untouched. Batch preprocessing also reports per-file errors without making the CLI fail. Require versioned manifests, atomic writes, strict schema checks and a nonzero exit on processing errors; produce corrected caches in a new directory.

### P2 — Training duration and development checks are not adequately planned

The script requests 100 epochs but caps the single invocation at 50, with a 48-hour allocation and no dependent continuation in the script. At the observed 24,560 updates/epoch and roughly 5.3 iterations/sec, 50 epochs require about 64 GPU-hours, before previews. The job had reached epoch 26 after about 30 hours. A full validated schedule needs measured chunk sizes and an explicit resume plan after the data protocol is repaired.

With no data manifest or evaluation manifest, the trainer runs no reserved development evaluation for this job; previews are drawn from the old pickle. Current losses are aggregate mixed-data losses, so a decreasing loss can simply mean fitting malformed AMASS motion. Add per-source development diagnostics and periodic reference/target visualizations before another long run.

## What is implemented correctly

- Motion tensors use the same 23-joint / 348-feature schema and the same `encode_motion`, heading anchoring and trajectory construction as 100STYLE. Compatibility at the tensor/API level is real; it does not establish correct geometry.
- Reading the first 66 SMPL-H pose values as root plus 21 body joints is appropriate for the body-only target. Axis-angle-to-matrix composition, parent hierarchy, quaternion ordering and interpolation to 30 fps are structurally sensible.
- The AMASS loader re-encodes content from consistent stored rotations/root positions and selects another 30–150-frame reference from the **same sequence**, matching the paper's §4.1 sampling concept. It does not require discrete AMASS style labels. The `label=-1` / `is_styled=False` fields do not disable reference conditioning in the training forward pass.
- The candidate model's 10 past / 20 future frames, 30 fps, 8 diffusion steps, Adam learning rate and 0.15 past-mask probability match the documented baseline configuration. The paper's video-generalization experiment does explicitly use 100STYLE plus AMASS (§5.1).
- The paper does **not** disclose enough detail to certify this exact AMASS subset, retargeting map, mixture ratio or split as author-equivalent. Those need transparent specifications and sensitivity checks rather than claims of exact reproduction.

## Why the existing tests passed

The audited AMASS/cross-dataset tests all passed: **12 passed**. The preprocessing test models walking along source z and yaw about source y, thereby encoding the same wrong world-frame assumption. Its optional real-data test checks dimensions/finiteness, not upright geometry or agreement with the fitted body model. The file-loader tests deliberately write 20-fps arrays and never demand rejection by the 30-fps configuration. Sampler tests check lengths and dataset IDs, not full multi-epoch source coverage or empirical weighting.

Required regression coverage: real known walking clips from multiple AMASS subsets; source-model FK correspondence; subject-shape/pelvis correctness; z-up world-rotation invariance; left/right handedness; known-speed timing; mismatched FPS/skeleton/version rejection; full-population sampling and multi-epoch weights; duplicate detection; joint-manifest resume rejection; and a small actual mixed training smoke test with per-source visualization. Plausibility gates should use appropriate known-motion fixtures, not reject all low/sideways poses indiscriminately—AMASS legitimately contains floor motion and non-walking actions.

## Recommended repair sequence

1. **Completed:** preserve epoch 25 and cancel the invalid run. Keep current caches and logs as historical artifacts. Do not resume its weights for a clean baseline.
2. Implement and validate a shared retargeting primitive with explicit **source-specific** world conventions and actual SMPL-H rest geometry. Keep GVHMR and AMASS input semantics separate; test both against source body-model FK.
3. Build a new, deduplicated AMASS cache/manifest. Freeze source subsets, source/model hashes, geometry, timing and the intended all100 or unseen90_10 split. Make the loaders enforce these identities.
4. Repair mixture sampling and checkpoint provenance. Compare small batches of both sources visually and numerically; run a short mixed-data pilot with per-source diagnostics and timing.
5. Only after those checks pass, propose a fresh joint-training run and measured allocation schedule. Retain the current all100 checkpoint as the comparison baseline; compare video generalization on fixed personal references without tuning on final holdout results.

No preprocessing/training code was changed during this audit, and no replacement job was submitted. The cancellation and preservation were separately approved by the user. The reproduction record now explicitly blocks automatic continuation of the invalid run.

## Evidence

Tracked numerical record: [amass_training_audit_v1.json](amass_training_audit_v1.json). Local raw probes/receipts and animation: `runs/amass_audit_20261031/`. Run configuration: [W&B v0j4ub7z](https://wandb.ai/<wandb-entity>/walk-like-that/runs/v0j4ub7z). The initial job 13605949 failed because its input path did not exist; this audit concerns the replacement 13606695 that actually trained. Current local and remote preprocessing, dataset and trainer source hashes match and are recorded in the numerical report.
