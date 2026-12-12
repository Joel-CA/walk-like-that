# Modal Serverless GPU Studio Backend

This directory powers the live `.mp4` reference upload + steering endpoint used by [docs/index.html](../docs/index.html).

## Architecture & Asset Privacy

- **Private Volume (`walk-like-that-assets`)**: Stores `checkpoints/epoch_0100.pt`, the compact `neutral_seed.pt`, `chicken_reference.npz`, and the GVHMR/SMPL-X checkpoints under `gvhmr_checkpoints/` outside git and outside the container image.
- **Two-Stage Inference**:
  1. `POST /api/extract-and-rollout` validates (`<= 25 MB`, valid MP4), trims the user-chosen `[start_seconds, start_seconds + window_seconds]` segment (`1.0-5.0s` @ `30 fps`), extracts 3D poses with GVHMR on an NVIDIA L4 GPU, caches the validated `wlt_reference_v1` NPZ under `/assets/ref_cache/<hash>.npz`, and generates an 8s `epoch_0100.pt` rollout.
  2. `POST /api/steer` re-generates motion with updated path/CFG settings directly from the cached `reference_id` (including `chicken_default`) without re-running GVHMR.
- The public CPU endpoint serves health checks and validates requests. Both inference routes share a limit of six GPU runs per public IPv4 address or IPv6 /64 and 30 runs across the studio per UTC day. The gateway reserves slots in a named Modal Dict before calling the private L4 worker. Failed GPU jobs count toward both limits. The worker runs one container, with a 240-second timeout and a 10-second idle window. Replaying the bundled example uses zero slots.
- The quota limits GPU calls. CPU requests, storage and network usage can still incur charges. A workspace usage budget caps total monthly usage before credits. [Modal budget settings](https://modal.com/docs/guide/budgets)

## First-Time Deployment Steps

1. Stage the minimal local asset bundle (uses hardlinks where possible so no duplicate 5.7 GB copy is written):

```bash
python -m modal_backend.build_assets
```

2. Authenticate Modal once and upload the private asset bundle to the Modal Volume:

```bash
modal setup
modal volume create walk-like-that-assets
modal volume put walk-like-that-assets modal_backend/.staged_assets/. / --force
```

3. Deploy the ASGI endpoint:

```bash
modal deploy modal_backend/modal_app.py
```

Modal prints the public CPU gateway URL. When deploying to a different workspace, set `DEFAULT_API_URL` in the studio page and extract the example once on that deployment to populate its reference cache. The website needs only the gateway address. Keep all Modal tokens outside the repository and browser.
