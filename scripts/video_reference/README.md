# Personal-video style references

The paper's style-encoder experiment uses **GVHMR** (reference [48], *World-Grounded Human Motion Recovery via Gravity-View Coordinates*), not SAM. It says no further processing is needed after pose estimation for its encoder. That experiment uses 120 frames and a model trained on **100STYLE plus AMASS**; our existing checkpoint uses 100STYLE alone, so this input support does not establish equivalent generalization. Our 100STYLE skeleton differs from the extractor's SMPL-X body, so our adapter is an explicit implementation difference, not recovered author code.

Sources: [paper](https://arxiv.org/abs/2610.18147), [GVHMR](https://github.com/zju3dv/GVHMR), [installation/assets](https://github.com/zju3dv/GVHMR/blob/main/docs/INSTALL.md), [Fast SAM 3D Body](https://github.com/yangtiming/Fast-SAM-3D-Body).

## Implemented path

Video → GVHMR world-space SMPL-X parameters → `smpl_world_v1` NPZ → calibrated 23-joint checkpoint skeleton → `wlt_reference_v1` NPZ → existing style encoder and live/offline generation. No locomotion retraining is needed to load a reference. Whether an unfamiliar style transfers well still needs testing.

GVHMR is pinned as `external/GVHMR`. Pose extraction runs in its own environment; the locomotion environment is unchanged. GVHMR's optional DPVO submodule is not needed for its default SimpleVO path. This setup targets Linux/CUDA, Python 3.10 and the upstream torch 2.3/cu121/PyTorch3D wheel. It is not a CPU or cross-platform extractor installation.

## One-time setup (from repository root)

```bash
git submodule update --init external/GVHMR
bash scripts/video_reference/setup.sh
```

Obtain upstream checkpoints following the linked installation guide. SMPL/SMPL-X downloads require their own registration/license acceptance. Place the files below in `external/GVHMR/inputs/checkpoints/` (a symlink to existing assets is also fine):

```text
body_models/smplx/SMPLX_NEUTRAL.npz
body_models/smpl/SMPL_NEUTRAL.pkl
gvhmr/gvhmr_siga24_release.ckpt
hmr2/epoch=10-step=25000.ckpt
vitpose/vitpose-h-multi-coco.pth
yolo/yolov8x.pt
```

Do not commit videos, weights or licensed body-model assets. Our runner skips mesh rendering and uses image batches of one by default (`WLT_POSE_BATCH_SIZE`), preserving upstream temporal inference and flip testing. Only SMPL-X is required by this runner; the optional SMPL file supports upstream mesh rendering. Do not download full training datasets for inference.

## Video to reference

Use one person, a continuous full-body shot, visible feet and no cuts. Review the upstream tracking overlay to confirm the correct person; the current wrapper does not offer person selection. The source may be longer than five seconds; choose the conditioning window using `--start` and `--seconds`. The importer accepts 30–150 frames at 30 fps.

```bash
# Use the actual absolute interpreter path printed by this command:
conda run -n walk-like-that-gvhmr python -c 'import sys; print(sys.executable)'

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg \
  .envs/walk-like-that/bin/python scripts/video_reference/from_video.py \
  --video /absolute/path/my_walk.mp4 \
  --pose-python /absolute/path/to/envs/walk-like-that-gvhmr/bin/python \
  --output-dir runs/my_video_style --start 0 --seconds 4
```

Add `--static-camera` only for a stationary camera. The wrapper resamples video to 30 fps first: upstream otherwise copies original frames into a 30-fps video without preserving a non-30-fps source's duration. Outputs must be new directories to avoid stale inference caches.

Inspect `runs/my_video_style/custom.gif` before generating locomotion: check left/right, facing direction, crouch height, arm angles and foot motion. This is the **imported reference**, not a claim that retargeting preserved every style cue. Tracking errors and occlusions are not automatically repaired. The importer does not smooth motion or enforce foot contacts; its one clip-wide floor shift can be sensitive to an outlier toe estimate.

```bash
# Live steering; external references also work at endpoint B and in SLERP blends.
bash scripts/live_demo.sh \
  --external-reference runs/my_video_style/custom.npz --style custom

# Multiple imports: use different filename stems; names must not collide with dataset styles.
bash scripts/live_demo.sh \
  --external-reference runs/my_video_style/custom.npz \
  --style Aeroplane --style-b custom --blend 0.5

# Offline generation (initial history comes from Neutral, not the external example).
.envs/walk-like-that/bin/walk-like-that generate \
  --checkpoint checkpoints/epoch_0100.pt \
  --data data/100style.pkl --external-reference runs/my_video_style/custom.npz \
  --seconds 10 --command 0.8 0 0 --output runs/my_video_style/generated.npz --preview
```

`--reference-file` still selects an existing dataset clip; `--external-reference` loads the new format. The live demo displays the external file as the conditioning source. Its `--list-styles` currently lists dataset styles only; external labels are filename stems.

## Interchange and retargeting details

`export_gvhmr.py` runs in the pose environment and reads **trusted local** `hmr4d_results.pt` files. It requires `smpl_params_global`; camera-relative poses are not silently substituted. It computes the first 22 SMPL-X body global rotations from the parent hierarchy, fixes body shape to median sequence betas, and exports the rest skeleton and world pelvis trajectory in meters. The raw interchange NPZ contains:

- `format`: `smpl_world_v1`; `coordinates`: `x-left_y-up_z-forward_meters`.
- `fps`: actual positive source sampling rate.
- `global_rotations`: `[T,22,3,3]` proper rotations in standard SMPL body-joint order.
- `rest_joints`: `[22,3]` zero-pose joint positions; `root_positions`: `[T,3]` world pelvis positions, not the SMPL transl parameter alone.

The locomotion importer changes basis to x-forward/y-left/z-up with a proper rotation (no mirroring), resamples translations linearly and rotations using SLERP, maps the spine via a spine2/spine3 midpoint, calibrates target bone axes against source rest directions, and transfers global rotations. Single-child joints use minimum-angle rest alignment; multi-child joints use normalized-direction Procrustes alignment; terminal joints inherit the parent's basis calibration. Target local rotations are recovered from global orientations. Bone lengths always come from the checkpoint. Root translation is scaled by the target/source leg-length ratio; one constant vertical shift places the lowest estimated target toe at ground level. Features are then encoded with the existing heading-frame/FK code.

This preserves rotation information (including estimated twist) rather than inventing joint angles from 3D keypoints alone. It remains approximate: different spine/collar topology, rest geometry, monocular depth ambiguity and source-model errors can alter the apparent style. It does not perform IK fitting, contact optimization or guarantee physical tracking.

The final reference stores features, FPS, joint names, parents and offsets. Loading rejects incompatible skeleton geometry, timing, nonfinite features, malformed rotations and FK inconsistency. A JSON sidecar records source/checkpoint hashes, time selection, scale and floor shift. `import-reference` always generates a reference GIF.

## Fast SAM 3D Body

It is a reasonable future real-time frontend: upstream provides fast human reconstruction and MHR-to-SMPL conversion. Its reported ~65 ms/frame is on an RTX 5090, not a guaranteed rate on this machine. It is **not yet integrated** here. A backend must export the same world-motion contract with a consistent tracked person, rest skeleton, root motion, true timestamps and explicit coordinates. Raw SAM/MHR keypoints or camera-relative poses cannot simply be renamed to our skeleton. A camera-motion/grounding strategy is required before comparing its output against GVHMR. The existing importer and demo can be reused once that exporter is validated.

## Validation status

The adapter has synthetic tests for axes/handedness, timing, fixed bone lengths, FK consistency, rejection of bad rotations and mismatched references. A synthetic motion was imported using the real epoch100 skeleton and passed through its generator. These are plumbing checks, not evidence of real-video style transfer. Full video extraction and retarget quality require a real user-clip validation, separately from these synthetic checks. No unseen-style benchmark scores or baseline defaults were changed.


## Synchronized extraction review

Use the pose environment to render the normalized video and exported 22-joint world skeleton into one synchronized MP4. This is before target-skeleton retargeting and locomotion generation. Input video and motion must have the same FPS and frame count; the viewer follows the pelvis and fixes a rotated 3D viewpoint. It is not a camera-image projection.

```bash
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg .envs/gvhmr/bin/python scripts/video_reference/visualize.py \
  --video runs/chicken_walk_20261030_v1/input_30fps.mp4 \
  --motion runs/chicken_walk_20261030_v1/smpl_world.npz \
  --output runs/chicken_walk_20261030_v1/video_and_extracted_pose.mp4
```

Use a new output path. Local example page: `runs/chicken_walk_20261030_v1/pose_review.html`; it also links the separate 2D detection overlay.
