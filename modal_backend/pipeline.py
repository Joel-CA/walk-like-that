"""Core video preprocessing, GVHMR reference caching, and rollout inference service."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable

import numpy as np
import torch

from walk_like_that.data.external_reference import load_reference, retarget
from walk_like_that.data.motion_repr import MotionLayout
from walk_like_that.inference.rollout import rollout
from walk_like_that.train_diffusion import load_checkpoint

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
DEFAULT_FPS = 30
MIN_WINDOW_SECONDS = 1.0
MAX_WINDOW_SECONDS = 5.0
DEFAULT_WINDOW_SECONDS = 4.0
DEFAULT_ROLLOUT_SECONDS = 8.0
MAX_ROLLOUT_SECONDS = 12.0
CHICKEN_REFERENCE_ID = "chicken_default"
REF_ID_PATTERN = re.compile(r"^[a-f0-9]{16,32}$")

ALLOWED_CORS_ORIGINS = [
    "https://joel-ca.github.io",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

PATH_PRESETS = {
    "constant",
    "forward",
    "left_circle",
    "right_circle",
    "s_curve",
    "strafe_left",
}


class InputValidationError(ValueError):
    """Raised when user video, trim range, or steering parameters are invalid."""


class PayloadTooLargeError(ValueError):
    """Raised when an uploaded video exceeds MAX_UPLOAD_BYTES."""


class ReferenceNotFoundError(FileNotFoundError):
    """Raised when a cached reference_id does not exist."""


@dataclass(frozen=True)
class SteeringParams:
    preset: str = "constant"
    vx: float = 0.8
    vy: float = 0.0
    yaw_rate: float = 0.0
    style_weight: float = 4.0
    past_weight: float = 1.0
    seconds: float = DEFAULT_ROLLOUT_SECONDS
    seed: int = 20261103


def clamp_steering(
    preset: str = "constant",
    vx: float = 0.8,
    vy: float = 0.0,
    yaw_rate: float = 0.0,
    style_weight: float = 4.0,
    past_weight: float = 1.0,
    seconds: float = DEFAULT_ROLLOUT_SECONDS,
    seed: int = 20261103,
) -> SteeringParams:
    """Validate and clamp user steering and CFG weights into safe physical bounds."""
    clean_preset = (preset or "constant").strip().lower()
    if clean_preset not in PATH_PRESETS:
        raise InputValidationError(f"Unsupported path preset: {preset!r}")
    vals = (vx, vy, yaw_rate, style_weight, past_weight, seconds)
    if not all(np.isfinite(vals)):
        raise InputValidationError("Steering and CFG parameters must be finite numbers")
    return SteeringParams(
        preset=clean_preset,
        vx=float(np.clip(vx, -1.2, 1.8)),
        vy=float(np.clip(vy, -1.0, 1.0)),
        yaw_rate=float(np.clip(yaw_rate, -2.0, 2.0)),
        style_weight=float(np.clip(style_weight, 0.0, 5.0)),
        past_weight=float(np.clip(past_weight, -2.0, 2.0)),
        seconds=float(np.clip(seconds, 2.0, MAX_ROLLOUT_SECONDS)),
        seed=int(seed) & 0x7FFFFFFF,
    )


def build_command_sequence(params: SteeringParams, fps: int = DEFAULT_FPS) -> torch.Tensor:
    """Construct an (N, 3) heading-local [vx, vy, yaw_rate] command tensor."""
    n = max(1, int(round(params.seconds * fps)))
    t = torch.linspace(0.0, params.seconds, n, dtype=torch.float32)
    cmds = torch.zeros((n, 3), dtype=torch.float32)
    speed = max(0.3, abs(params.vx)) if params.preset != "constant" else params.vx
    if params.preset == "constant":
        cmds[:, 0], cmds[:, 1], cmds[:, 2] = params.vx, params.vy, params.yaw_rate
    elif params.preset == "forward":
        cmds[:, 0] = speed
    elif params.preset == "left_circle":
        cmds[:, 0], cmds[:, 2] = speed, 0.55
    elif params.preset == "right_circle":
        cmds[:, 0], cmds[:, 2] = speed, -0.55
    elif params.preset == "s_curve":
        cmds[:, 0] = speed
        cmds[:, 2] = 0.75 * torch.sin(2.0 * torch.pi * t / max(4.0, params.seconds))
    elif params.preset == "strafe_left":
        cmds[:, 0] = 0.35
        cmds[:, 1] = 0.65 * torch.cos(torch.pi * t / max(2.0, params.seconds * 0.5))
    return cmds


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: float, clock: Callable[[], float] = time.monotonic):
        self.max_requests = int(max_requests)
        self.window_seconds = float(window_seconds)
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        now = self.clock()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry = max(1, int(np.ceil(q[0] + self.window_seconds - now)))
                return False, retry
            q.append(now)
            return True, 0


def validate_mp4_header(prefix: bytes) -> None:
    """Verify uploaded bytes begin with a standard ISO BMFF / MP4 ftyp header."""
    if len(prefix) < 12 or prefix[4:8] != b"ftyp":
        raise InputValidationError("Uploaded file is not a valid MP4/MOV video container (missing ftyp box)")


def probe_video_duration(path: Path, ffprobe_bin: str = "ffprobe") -> float:
    """Return video duration in seconds via ffprobe."""
    res = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if res.returncode != 0:
        raise InputValidationError("Could not inspect uploaded video container")
    try:
        duration = float(res.stdout.strip())
    except ValueError as err:
        raise InputValidationError("Uploaded video reported invalid duration") from err
    if not np.isfinite(duration) or duration <= 0:
        raise InputValidationError("Uploaded video has empty duration")
    return duration


def normalize_video_window(
    src_mp4: Path,
    dst_mp4: Path,
    start_seconds: float = 0.0,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    max_dim: int = 720,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> tuple[float, float]:
    """Trim [start_seconds, start_seconds + window_seconds], normalize to <=720p 30fps SDR MP4."""
    if not np.isfinite(start_seconds) or not np.isfinite(window_seconds):
        raise InputValidationError("Start time and window length must be finite")
    duration = probe_video_duration(src_mp4, ffprobe_bin=ffprobe_bin)
    if duration < MIN_WINDOW_SECONDS:
        raise InputValidationError(
            f"Video is too short ({duration:.2f}s); need at least {MIN_WINDOW_SECONDS:.1f}s"
        )
    window = float(np.clip(window_seconds, MIN_WINDOW_SECONDS, MAX_WINDOW_SECONDS))
    max_start = max(0.0, duration - MIN_WINDOW_SECONDS)
    start = float(np.clip(start_seconds, 0.0, max_start))
    actual_window = min(window, duration - start)
    if actual_window < MIN_WINDOW_SECONDS:
        raise InputValidationError("Selected trim window must cover at least 1.0 second")

    scale_filter = (
        f"fps={DEFAULT_FPS},"
        f"scale='if(gt(iw,ih),min({max_dim},iw),-2)':'if(gt(iw,ih),-2,min({max_dim},ih))',"
        "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{actual_window:.3f}",
        "-i",
        str(src_mp4),
        "-vf",
        scale_filter,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-an",
        "-map_metadata",
        "-1",
        str(dst_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not dst_mp4.is_file() or dst_mp4.stat().st_size == 0:
        raise InputValidationError("Video decoding failed; ensure clip has a valid H.264/HEVC video stream")
    return start, actual_window


def features_to_mm_flat(features: torch.Tensor, layout: MotionLayout) -> list[int]:
    """Serialize world-joint positions (in mm ints) matching docs/assets motion payloads."""
    pos = layout.split(features.detach().cpu())[3].numpy()
    return np.rint(pos * 1000.0).astype(np.int32).reshape(-1).tolist()


def run_gvhmr_and_export(
    normalized_mp4: Path,
    work_dir: Path,
    gvhmr_root: Path,
    pose_python: str,
    repo_root: Path,
    static_camera: bool = False,
) -> Path:
    """Run upstream GVHMR pose estimator + world SMPL-X exporter on normalized 30fps MP4."""
    gvhmr_out = work_dir / "gvhmr"
    gvhmr_out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("WLT_POSE_BATCH_SIZE", "4")
    args = [
        pose_python,
        str(repo_root / "scripts/video_reference/run_gvhmr.py"),
        "--video",
        str(normalized_mp4),
        "--output_root",
        str(gvhmr_out),
    ]
    if static_camera:
        args.append("--static_cam")
    subprocess.run(args, cwd=str(gvhmr_root), env=env, check=True)
    results = list(gvhmr_out.rglob("hmr4d_results.pt"))
    if len(results) != 1:
        raise RuntimeError(f"Expected one GVHMR prediction, found {len(results)}")
    smpl_world = work_dir / "smpl_world.npz"
    subprocess.run(
        [
            pose_python,
            str(repo_root / "scripts/video_reference/export_gvhmr.py"),
            "--prediction",
            str(results[0]),
            "--fps",
            str(DEFAULT_FPS),
            "--output",
            str(smpl_world),
        ],
        cwd=str(gvhmr_root),
        env=env,
        check=True,
    )
    return smpl_world


class MotionInferenceService:
    """Loads epoch_0100.pt + Neutral seed once and serves GVHMR extraction and rollout steering."""

    def __init__(
        self,
        checkpoint_path: Path,
        neutral_seed_path: Path,
        chicken_ref_path: Path,
        cache_dir: Path,
        repo_root: Path,
        gvhmr_root: Path | None = None,
        pose_python: str | None = None,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
        device: str | None = None,
        extractor_fn: Callable[[Path, Path, bool], Path] | None = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.neutral_seed_path = Path(neutral_seed_path)
        self.chicken_ref_path = Path(chicken_ref_path)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.repo_root = Path(repo_root)
        self.gvhmr_root = Path(gvhmr_root) if gvhmr_root else self.repo_root / "external/GVHMR"
        self.pose_python = pose_python or sys.executable
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor_fn = extractor_fn
        self._lock = threading.Lock()
        self._model = None
        self._diffusion = None
        self._saved = None
        self._neutral_seed = None

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            model, diffusion, saved = load_checkpoint(self.checkpoint_path, self.device)
            model.eval()
            seed_obj = torch.load(self.neutral_seed_path, map_location=self.device, weights_only=False)
            seed_tensor = seed_obj["seed"] if isinstance(seed_obj, dict) else seed_obj
            expected_past = model.config.past_frames
            if seed_tensor.ndim != 2 or len(seed_tensor) < expected_past:
                raise ValueError("Invalid neutral seed tensor shape")
            self._neutral_seed = seed_tensor[-expected_past:].to(dtype=torch.float32, device=self.device)
            self._model = model
            self._diffusion = diffusion
            self._saved = saved

    def metadata(self) -> dict:
        self.ensure_loaded()
        return {
            "status": "ok",
            "device": str(self.device),
            "epoch": int(self._saved["epoch"]) + 1,
            "step": int(self._saved["step"]),
            "fps": int(self._saved["config"]["fps"]),
            "joints": int(len(self._saved["parents"])),
            "style_min": int(self._saved["config"]["style_min"]),
            "style_max": int(self._saved["config"]["style_max"]),
            "default_reference_id": CHICKEN_REFERENCE_ID,
        }

    def _resolve_reference_path(self, reference_id: str) -> Path:
        if reference_id == CHICKEN_REFERENCE_ID:
            if not self.chicken_ref_path.is_file():
                raise ReferenceNotFoundError("Default chicken reference is missing on server")
            return self.chicken_ref_path
        if not REF_ID_PATTERN.fullmatch(reference_id or ""):
            raise InputValidationError("Invalid reference_id format")
        path = self.cache_dir / f"{reference_id}.npz"
        if not path.is_file():
            raise ReferenceNotFoundError(f"Reference {reference_id} was not found in server cache")
        return path

    def _build_validated_reference(self, smpl_world_path: Path, dst_ref_npz: Path) -> dict:
        self.ensure_loaded()
        with np.load(smpl_world_path, allow_pickle=False) as d:
            if str(d["format"]) != "smpl_world_v1":
                raise ValueError("Unsupported smpl_world format")
            features, report = retarget(
                d["global_rotations"],
                d["rest_joints"],
                d["root_positions"],
                float(d["fps"]),
                self._saved["joint_names"],
                self._saved["parents"],
                self._saved["offsets"],
                self._saved["config"]["fps"],
            )
        c = self._saved["config"]
        if not c["style_min"] <= len(features) <= c["style_max"]:
            raise InputValidationError(
                f"Extracted clip has {len(features)} frames; need {c['style_min']}-{c['style_max']}"
            )
        tmp_path = dst_ref_npz.with_suffix(".tmp.npz")
        with tmp_path.open("wb") as f:
            np.savez_compressed(
                f,
                format="wlt_reference_v1",
                features=features.numpy(),
                fps=c["fps"],
                joint_names=self._saved["joint_names"],
                parents=self._saved["parents"],
                offsets=self._saved["offsets"],
            )
        load_reference(tmp_path, self._saved)
        os.replace(tmp_path, dst_ref_npz)
        return report

    def extract_and_rollout(
        self,
        video_bytes: bytes,
        start_seconds: float = 0.0,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        static_camera: bool = False,
        steering: SteeringParams | None = None,
    ) -> dict:
        if len(video_bytes) > MAX_UPLOAD_BYTES:
            raise PayloadTooLargeError(f"Uploaded file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
        validate_mp4_header(video_bytes[:16])
        self.ensure_loaded()
        steering = steering or clamp_steering()
        t0 = time.perf_counter()

        with tempfile.TemporaryDirectory(prefix="wlt_vid_") as tmp:
            work_dir = Path(tmp)
            raw_mp4 = work_dir / "upload.mp4"
            raw_mp4.write_bytes(video_bytes)
            norm_mp4 = work_dir / "normalized_30fps.mp4"
            actual_start, actual_window = normalize_video_window(
                raw_mp4,
                norm_mp4,
                start_seconds=start_seconds,
                window_seconds=window_seconds,
                ffmpeg_bin=self.ffmpeg_bin,
                ffprobe_bin=self.ffprobe_bin,
            )
            cam_tag = b":static=1" if static_camera else b":static=0"
            ref_id = hashlib.sha256(norm_mp4.read_bytes() + cam_tag).hexdigest()[:24]
            cached_npz = self.cache_dir / f"{ref_id}.npz"
            cached = cached_npz.is_file()
            report = None
            t_ext0 = time.perf_counter()
            if not cached:
                if self.extractor_fn is not None:
                    smpl_world = Path(self.extractor_fn(norm_mp4, work_dir, static_camera))
                else:
                    smpl_world = run_gvhmr_and_export(
                        norm_mp4,
                        work_dir,
                        gvhmr_root=self.gvhmr_root,
                        pose_python=self.pose_python,
                        repo_root=self.repo_root,
                        static_camera=static_camera,
                    )
                report = self._build_validated_reference(smpl_world, cached_npz)
            extract_ms = int(round((time.perf_counter() - t_ext0) * 1000))

        out = self.steer(ref_id, steering)
        out["cached"] = bool(cached)
        out["window"] = {"start_seconds": round(actual_start, 3), "window_seconds": round(actual_window, 3)}
        if report is not None:
            out["retarget_report"] = {
                "scale": round(float(report["scale"]), 4),
                "floor_shift_m": round(float(report["floor_shift_m"]), 4),
            }
        out["timing_ms"]["extract_ms"] = extract_ms
        out["timing_ms"]["total_ms"] = int(round((time.perf_counter() - t0) * 1000))
        return out

    def steer(self, reference_id: str, steering: SteeringParams | None = None) -> dict:
        self.ensure_loaded()
        steering = steering or clamp_steering()
        ref_path = self._resolve_reference_path(reference_id)
        reference = load_reference(ref_path, self._saved).to(self.device)
        commands = build_command_sequence(steering, fps=int(self._saved["config"]["fps"])).to(self.device)

        t_roll0 = time.perf_counter()
        torch.manual_seed(steering.seed)
        with torch.inference_mode():
            result = rollout(
                self._model,
                self._diffusion,
                self._neutral_seed,
                reference,
                commands,
                style_weight=steering.style_weight,
                past_weight=steering.past_weight,
            )
        rollout_ms = int(round((time.perf_counter() - t_roll0) * 1000))
        layout = self._model.layout
        return {
            "reference_id": reference_id,
            "cached": True,
            "fps": int(self._saved["config"]["fps"]),
            "ref_frames": int(len(reference)),
            "gen_frames": int(len(result["features"])),
            "ref": features_to_mm_flat(reference, layout),
            "epoch100": features_to_mm_flat(result["features"], layout),
            "command_spec": {
                "preset": steering.preset,
                "vx": steering.vx,
                "vy": steering.vy,
                "yaw_rate": steering.yaw_rate,
                "style_weight": steering.style_weight,
                "past_weight": steering.past_weight,
                "seconds": steering.seconds,
            },
            "timing_ms": {
                "extract_ms": 0,
                "rollout_ms": rollout_ms,
                "total_ms": rollout_ms,
            },
        }
