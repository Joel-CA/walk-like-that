"""Modal serverless GPU deployment (NVIDIA L4) for Walk Like That Studio."""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = Path("/assets")
REMOTE_REPO = Path("/app")

assets_volume = modal.Volume.from_name("walk-like-that-assets", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "build-essential", "libgl1", "libglib2.0-0")
    .pip_install(
        "pip==24.2",
        "setuptools==69.5.1",
        "wheel",
        "cython<3",
        "numpy==1.23.5",
        "scipy==1.10.1",
    )
    .pip_install(
        "torch==2.3.0+cu121",
        "torchvision==0.18.0+cu121",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "https://github.com/MiroPsota/torch_packages_builder/releases/download/pytorch3d-0.7.6/pytorch3d-0.7.6%2Bpt2.3.0cu121-cp311-cp311-linux_x86_64.whl",
        "chumpy==0.70",
        "cython_bbox==0.1.5",
        extra_options="--no-build-isolation",
    )
    .run_commands(
        "python -c \"import site, pathlib; pathlib.Path(site.getsitepackages()[0], 'sitecustomize.py').write_text('import inspect\\nif not hasattr(inspect, \\\"getargspec\\\"): inspect.getargspec = inspect.getfullargspec\\n')\""
    )
    .pip_install(
        "timm==0.9.12",
        "lightning==2.3.0",
        "hydra-core==1.3",
        "hydra-zen",
        "hydra_colorlog",
        "rich",
        "matplotlib",
        "opencv-python-headless",
        "ffmpeg-python",
        "scikit-image",
        "termcolor",
        "einops",
        "imageio==2.34.1",
        "av==13.0.0",
        "joblib",
        "trimesh",
        "smplx==0.1.28",
        "pycolmap==4.2.1",
        "wis3d",
        "ultralytics==8.2.42",
        "lapx",
        "tqdm",
        "fastapi>=0.115",
        "python-multipart>=0.0.9",
    )
    .apt_install("tk-dev")
    .add_local_dir(
        REPO_ROOT / "external/GVHMR",
        remote_path=str(REMOTE_REPO / "external/GVHMR"),
        copy=True,
        ignore=["inputs/checkpoints", "inputs/checkpoints/**", ".git", "**/__pycache__"],
    )
    .add_local_dir(
        REPO_ROOT / "walk_like_that",
        remote_path=str(REMOTE_REPO / "walk_like_that"),
        copy=True,
        ignore=["**/__pycache__"],
    )
    .add_local_dir(
        REPO_ROOT / "scripts/video_reference",
        remote_path=str(REMOTE_REPO / "scripts/video_reference"),
        copy=True,
        ignore=["**/__pycache__"],
    )
    .add_local_dir(
        REPO_ROOT / "modal_backend",
        remote_path=str(REMOTE_REPO / "modal_backend"),
        copy=True,
        ignore=[".staged_assets", ".staged_assets/**", "**/__pycache__"],
    )
    .run_commands("pip install --no-deps -e /app/external/GVHMR")
    .env({"PYTHONPATH": "/app", "MPLBACKEND": "Agg", "WLT_POSE_BATCH_SIZE": "4"})
)

app = modal.App("walk-like-that-studio")


def _resolve_assets_root(volume_mount: Path) -> Path:
    """Support uploads at either / or /.staged_assets inside the Modal Volume."""
    staged = volume_mount / ".staged_assets"
    if (staged / "checkpoints").is_dir():
        return staged
    return volume_mount


def _symlink_gvhmr_assets(assets_root: Path, gvhmr_root: Path) -> None:
    """Link private GVHMR checkpoints and SMPL/SMPL-X files from the Volume at startup."""
    src_root = assets_root / "gvhmr_checkpoints"
    dst_root = gvhmr_root / "inputs/checkpoints"
    dst_root.mkdir(parents=True, exist_ok=True)
    for sub in ("body_models", "gvhmr", "hmr2", "vitpose", "yolo"):
        src = src_root / sub
        dst = dst_root / sub
        if not src.exists():
            continue
        if dst.is_symlink():
            dst.unlink()
        elif dst.is_dir() and not any(dst.iterdir()):
            dst.rmdir()
        if not dst.exists():
            os.symlink(src, dst)


@app.cls(
    image=image, gpu="L4", max_containers=1, scaledown_window=10,
    timeout=240, retries=0, volumes={str(ASSETS_DIR): assets_volume},
)
class StudioWorker:
    @modal.enter()
    def load(self):
        import inspect
        import sys

        if not hasattr(inspect, "getargspec"):
            inspect.getargspec = inspect.getfullargspec

        from modal_backend.pipeline import MotionInferenceService

        assets_root = _resolve_assets_root(ASSETS_DIR)
        _symlink_gvhmr_assets(assets_root, REMOTE_REPO / "external/GVHMR")
        cache_dir = assets_root / "ref_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.service = MotionInferenceService(
            checkpoint_path=assets_root / "checkpoints/epoch_0100.pt",
            neutral_seed_path=assets_root / "neutral_seed.pt",
            chicken_ref_path=assets_root / "chicken_reference.npz",
            cache_dir=cache_dir,
            repo_root=REMOTE_REPO,
            gvhmr_root=REMOTE_REPO / "external/GVHMR",
            pose_python=sys.executable,
        )

    @modal.method()
    def steer(self, reference_id, steering):
        return self.service.steer(reference_id, steering)

    @modal.method()
    def extract(self, **kwargs):
        result = self.service.extract_and_rollout(**kwargs)
        if not result["cached"]:
            assets_volume.commit()
        return result


daily_slots = modal.Dict.from_name("walk-like-that-studio-daily-slots", create_if_missing=True)
DAILY_GPU_JOBS_PER_VISITOR = 6
DAILY_GPU_JOBS = 30


@app.function(image=image, max_containers=1, scaledown_window=10, timeout=300)
@modal.asgi_app(label="studio-api")
def studio_api():
    from fastapi import HTTPException
    from modal_backend.app_http import create_app

    worker = StudioWorker()
    exhausted_day = None

    def reserve_job(visitor: str):
        nonlocal exhausted_day
        day = datetime.now(timezone.utc).date().isoformat()
        site_limit = "The studio has reached its daily GPU limit. Try again after midnight UTC."
        if exhausted_day == day:
            raise HTTPException(429, site_limit)
        for slot in range(DAILY_GPU_JOBS_PER_VISITOR):
            if daily_slots.put((day, visitor, slot), True, skip_if_exists=True):
                break
        else:
            raise HTTPException(429, "Your network has used its six runs for today. Try again after midnight UTC.")

        for slot in range(DAILY_GPU_JOBS):
            if daily_slots.put((day, slot), True, skip_if_exists=True):
                return
        exhausted_day = day
        raise HTTPException(429, site_limit)

    class Gateway:
        def metadata(self):
            return {"status": "ok", "device": "L4", "epoch": 100, "fps": 30, "joints": 23}

        def steer(self, reference_id, steering):
            return worker.steer.remote(reference_id, steering)

        def extract_and_rollout(self, **kwargs):
            return worker.extract.remote(**kwargs)

    return create_app(Gateway(), reserve_job=reserve_job)
