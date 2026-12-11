# Loss and contact correspondence audit

Reviewed 2026-10-23. Status: **source audit complete; reproduction objective unresolved**. Progress and dependencies: [REPRODUCTION.md](../../REPRODUCTION.md).

## Sources and precedence

1. User-supplied `Walk_Like_This_Corl.pdf`, SHA-256 `f942c640e63ada7adfac018dae58c3e546e528618a393848a16785a31d30d499`. §4.1 names reconstruction, velocity, joint consistency and foot sliding losses adopted from CAMDM, without giving complete equations/weights. Appendix A.1 specifies representation and model/training defaults. Appendix A.3's heel-height threshold describes **evaluation**, not an explicit training-contact rule.
2. Pinned [CAMDM training code](../../external/CAMDM/PyTorch/network/training.py), commit `f4419ea01d7c8e844948ef6df92f265ef5012aa9`; `MotionTrainingPortal.diffuse`, lines 220–267. Reduction: [GaussianDiffusion.masked_l2](../../external/CAMDM/PyTorch/diffusion/gaussian_diffusion.py:229). This is evidence for the cited predecessor, not the authors' Walk Like This code.
3. Current [motion_loss](../../walk_like_that/models/losses.py:7) and [configuration](../../walk_like_that/config/default.py). These define the objective actually used by our checkpoints.

The paper's explicit choices take precedence. CAMDM uses a different representation/retargeted skeleton, so copying its terms or joint indices wholesale would not establish a faithful Walk Like This implementation. Unresolved adaptations must be named and versioned.

## Actual term differences

Let `x` denote the full predicted feature vector, `X` explicit predicted link positions, and `FK(x)` the positions/orientations reconstructed from predicted root and local rotations. `Delta` is a consecutive-frame difference; `f` is FPS. Current losses operate on physical SI positions and reconstructed rotation matrices where indicated. The model scale buffer is currently 1.

| Term | Current implementation | Pinned CAMDM | Consequence / outstanding decision |
| --- | --- | --- | --- |
| Reconstruction | Mean squared error over all batch/frame/348 feature entries, including explicit link positions and orientations | Masked feature MSE on its rotation/root representation | Different feature groups and counts change effective weighting. Verify Walk Like This's grouping/normalization. |
| Velocity | `mean((f * Delta X_pred - f * Delta X_target)^2)` on explicit link positions only | Differences of rotation-feature channels (excluding appended root entry), plus FK-position differences when geometry and velocity terms are enabled; no FPS multiplication in these expressions | We omit feature-rotation velocity and use a different position path. At fixed position errors, multiplying displacement by 30 scales its squared term by 900; this is not a claim of a 900x total gradient difference across the two representations. |
| Geometry / consistency | `MSE(FK_position(pred), X_pred) + MSE(FK_rotation(pred), R_pred)`; rotation error uses 3x3 matrices | FK-derived predicted versus target positions | Ours enforces agreement between redundant predicted fields. CAMDM directly supervises FK positions. These are different objectives; Walk Like This's richer representation requires clarification. |
| Contact selection | Default target ankle/foot centre height <1 cm; optional target point displacement <=1 cm/frame | Target FK foot displacement <=1 cm/frame, hard-coded retargeted foot indices | Our default imported an evaluation-style threshold onto unsuitable marker geometry. CAMDM indices cannot be used on raw 100STYLE. Velocity contact is a proxy, including stationary airborne points. |
| Contact penalty | Squared horizontal predicted explicit-position speed (m/s), summed across x/y, divided by selected contacts across the batch | Squared xyz predicted FK displacement/frame, zeroed outside contacts, reduced over all valid foot-coordinate-frame entries, then batch-averaged | Coordinate dimensions, FPS factor, FK path and denominator all differ. Changing only the coefficient does not reproduce the upstream expression. |
| Combination | Reconstruction + 0.1 velocity + 0.1 consistency + 0.1 foot by legacy default | Enabled data, feature-velocity, FK-position, FK-velocity and contact terms summed with unit coefficients in this code path | Our 0.1/0.03/0.01/0.05 weights are reproduction/ablation choices, not verified paper values. Unit coefficients cannot be transferred without reconciling definitions. |

CAMDM `masked_l2` divides each example by the number of unmasked time steps times joint-coordinate count. Its contact loss zeros noncontact residuals but retains those entries in this denominator; our denominator counts selected contacts. Therefore the discrepancy depends on contact occupancy as well as units. The current full loss also has no explicit derivative across the last-past/first-future boundary.

## Measured evidence

The existing training-only audit used 30 windows across 15 styles from the epoch-26 checkpoint, all eight diffusion timesteps across its examples, fixed RNG seed 6241, and gradients before clipping. Its local report is `runs/carc/inference_review/loss_audit/audit.json`; [protocol and summary](../loss_ablation/README.md).

- Legacy height test selected zero contacts; velocity contact selected about 49.8%.
- Weighted component gradient norms: reconstruction 0.02022, velocity (0.1) 0.03329, consistency (0.1) 0.00522, legacy foot 0, velocity-contact foot (0.01) 0.02325.
- Contact-selected ankle centres averaged about 12.3 cm above the floor. This explains why a 1-cm heel-height threshold does not work on those points.

These observations justify correcting contact supervision and auditing loss definitions. They do not identify the authors' loss coefficients or establish that velocity-contact alone is correct. Component gradient norms are not additive.

## Changes in the first increment

- Evaluation returns `None` / JSON `null` for unobserved contacts; planted contacts can still correctly score zero. Reports include contact coverage, counts, undefined clips/styles and metric-version metadata.
- Evaluation still uses ankle/foot centres and explicitly says so. This fixes false zero scores but is not a heel-geometry reproduction.
- The trainer reports inactive enabled foot supervision at epoch end. It does not silently change historical weights, contact masks or checkpoint behavior.
- Analytical regression tests document the current velocity scaling, contact masking and gradients, and distinguish stationary contact, sliding contact and no contact. They validate the audited implementation, not equivalence to author code. Together with evaluator/trainer integration and existing pipeline tests: **36 passed, 1 CUDA test skipped**.
- The new metric was exercised on the original audit's 30 training-only target windows: **0/1,140 ankle/frame transitions selected**, yielding 30 undefined scores rather than 30 zeros. The dataset checksum matches the original audit. Artifact with exact cases and hashes: `runs/reproduction/20261023/contact_coverage.json`.

## Decisions required before training the reproduction

1. Obtain or document the choice of skeleton/retargeting and actual foot/heel points. No guessed offsets should be presented as measured heel geometry.
2. Resolve the richer representation's velocity and FK-consistency terms using author details where available; otherwise document explicit equations as assumptions.
3. Select the contact rule separately for training and evaluation. A good classifier or low sliding score cannot validate a contact detector by itself.
4. Record units, all reduction axes, reference-contact masks, coefficient sources and treatment of empty masks. For training, an empty mask may legitimately contribute zero on an airborne window, but dataset/epoch-wide inactivity must be diagnosed. For evaluation, absence of contacts means sliding is unmeasured.
5. Version the resulting objective and checkpoint provenance; perform known-answer value/gradient tests, a real-data contact-coverage audit and a bounded learning sanity run before fresh full training.

The final reproduction recipe remains open. A versioned candidate is now implemented in [OBJECTIVE_V1.md](OBJECTIVE_V1.md), with explicit equations, named ankle centres, velocity contacts, coefficient assumptions and checkpoint guards. Its [bounded fresh-model learning check](SANITY_RESULTS.md) passed. Actual heel geometry and the author objective remain unverified; the next dependencies are classifier validation and frozen diffusion data/evaluation protocols, not another search over legacy loss weights.
