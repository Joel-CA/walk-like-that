# Personal video reference pipeline — 2026-10-30

Implemented and exercised the complete local path on the supplied `experiments/chicken_walk.mp4`: GVHMR pose extraction → explicit SMPL-X/100STYLE retargeting → existing style encoder → offline generation and live reference selection/blending. Gallery: `runs/chicken_walk_20261030_v1/index.html`. Raw personal video, body-model assets and generated artifacts remain ignored by Git.

## Paper correspondence and limits

The paper's §5.1 style-encoder experiment cites GVHMR [48], extracts 120 frames and trains on **100STYLE plus AMASS** for video generalization. It says no additional postprocessing was needed for its encoder. Our current epoch100 checkpoint was trained on 100STYLE alone and expects its 23-joint representation, so our rest-pose calibration/rotation-retargeting adapter is an explicit approximation, not recovered author code. This pipeline enables custom inputs without retraining; it does not demonstrate matching generalization quality. Fast SAM 3D Body is not yet integrated and this is an offline video workflow.

## Implemented interface

- Pinned `external/GVHMR` submodule (`ee960bb6e2ea2d381aa97f08e9b71ef320b624b1`) and isolated `.envs/gvhmr` environment. Setup recipe, package constraints and commands: `scripts/video_reference/README.md`.
- Source video normalized to 30 fps before upstream processing. Default SimpleVO camera compensation retained. Image-model batch size one allows the pretrained models to run on the local GTX 1660 (6 GB). Flip testing and temporal inference remain intact; mesh rendering is skipped. No submodule source edits.
- Exporter requires world-space SMPL-X parameters, a fixed median body shape, full body rotations and true pelvis trajectory. Retargeting changes basis without mirroring, resamples with SLERP, calibrates bone directions, preserves checkpoint bone lengths, scales translation by leg-length ratio and applies a constant toe-floor shift.
- `walk-like-that import-reference` produces a validated NPZ, JSON report and GIF. Both `generate` and `interactive` accept `--external-reference`; the live demo supports external references at both blend endpoints. A selected external starting style initializes from Neutral history rather than leaking the demonstrated pose into history.
- Licensed models organized under `data/body_models/`; original package paths retained as compatibility symlinks. Original license files are preserved in `source_packages`. Added ignore rules for root downloads/symlinks and personal experiment videos. Source-asset hashes and downloaded-weight hashes are recorded under `runs/video_reference_setup/`.

## Real clip result

The source is approximately 4.51 seconds at roughly 29.92 fps. Normalization yields 135 frames; the first 120 (four seconds) become the reference. All four network checkpoint downloads were SHA-256 verified. SMPL-X pelvis semantics were checked against a real body-model forward pass. The imported reference passes finite/proper-rotation/FK/skeleton validation. Scale ratio is 1.09516 and the constant floor adjustment is 6.53 cm.

An eight-second rollout uses the frozen epoch100 checkpoint (SHA256 `9622fa9d384afa8fed817fcc1db06e24816be6b001b346759fc034230cdce245`), seed 42, Neutral initial history and command (0.8, 0, 0). All 240 generated frames are finite. The gallery separates original video, source skeleton, retargeted skeleton and early/late generated motion. Three 60-frame GIFs decode successfully. Two-dimensional detector heatmap scores average 0.898, but these are not calibrated 3D reconstruction accuracy.

| Pose measurement | Imported reference | Generated seconds 4–8 |
| --- | ---: | ---: |
| Mean forward torso lean | 27.16° | 27.21° |
| Mean knee flexion | 55.11° | 41.65° |
| Mean wrist separation | 0.573 m | 0.340 m |

The sampled visual review and measurements indicate partial transfer: forward lean and knee bend appear, but arm posture differs. These aggregate features do not establish perceptual style fidelity, a new semantic category, or physical stability. The generated gait obeys a separate steering command and is not a framewise reconstruction target. No classifier accuracy is assigned to this personal style.

## Verification and next steps

The initial full suite passed (386 passed, 3 skipped); a subsequent targeted run after integration refinements passed 19 tests. The background reproduction worker independently changed other training code during this work; no claims are made here about its new training results. Synthetic import was also exercised with the real checkpoint, 60 offline frames and 20 live frames with a 50/50 external/Aeroplane blend. The real video now passes extraction, import and generation. Pose environment `pip check` passed; its installed versions are saved locally.

Review the real-clip gallery and live demo first. Additional personal clips should be assessed at each stage before interpreting generation failures as style-encoder failures. Retargeting topology/twist choices and occasional pose-estimation errors remain important limitations. No training job was submitted by this video-import task and no frozen checkpoint/demo defaults changed.
