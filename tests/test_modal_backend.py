"""Tests for Modal/FastAPI video-to-style preprocessing, caching, and steering."""
from __future__ import annotations

from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import numpy as np
import pytest

from modal_backend.app_http import create_app
from modal_backend.pipeline import (
    CHICKEN_REFERENCE_ID,
    MAX_UPLOAD_BYTES,
    InputValidationError,
    MotionInferenceService,
    SlidingWindowRateLimiter,
    build_command_sequence,
    clamp_steering,
    normalize_video_window,
    validate_mp4_header,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FFMPEG = str(REPO_ROOT / ".envs/gvhmr/bin/ffmpeg") if (REPO_ROOT / ".envs/gvhmr/bin/ffmpeg").is_file() else (shutil.which("ffmpeg") or "")
FFPROBE = str(REPO_ROOT / ".envs/gvhmr/bin/ffprobe") if (REPO_ROOT / ".envs/gvhmr/bin/ffprobe").is_file() else (shutil.which("ffprobe") or "")

HAS_LOCAL_MODELS = all(
    (REPO_ROOT / p).is_file()
    for p in (
        "checkpoints/epoch_0100.pt",
        "modal_backend/.staged_assets/neutral_seed.pt",
        "modal_backend/.staged_assets/chicken_reference.npz",
        "docs/assets/chicken_dance.mp4",
        "runs/chicken_walk_20261030_v1/smpl_world.npz",
    )
)


def test_clamp_steering_and_command_presets():
    s = clamp_steering(preset="s_curve", vx=9.9, vy=-5.0, yaw_rate=9.0, style_weight=12.0, past_weight=-9.0, seconds=50.0)
    assert s.vx == 1.8 and s.vy == -1.0 and s.yaw_rate == 2.0
    assert s.style_weight == 5.0 and s.past_weight == -2.0 and s.seconds == 12.0
    cmds = build_command_sequence(s, fps=30)
    assert cmds.shape == (360, 3)
    assert np.isfinite(cmds.numpy()).all()
    assert not np.allclose(cmds[:, 2].numpy(), 0.0)

    with pytest.raises(InputValidationError):
        clamp_steering(preset="teleport")
    with pytest.raises(InputValidationError):
        clamp_steering(vx=float("nan"))


def test_rate_limiter_sliding_window():
    now = [100.0]
    rl = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0, clock=lambda: now[0])
    assert rl.allow("1.2.3.4") == (True, 0)
    now[0] = 102.0
    assert rl.allow("1.2.3.4") == (True, 0)
    allowed, retry = rl.allow("1.2.3.4")
    assert not allowed and retry == 8
    now[0] = 110.5
    assert rl.allow("1.2.3.4") == (True, 0)


def test_validate_mp4_header():
    with pytest.raises(InputValidationError):
        validate_mp4_header(b"not an mp4 file!")
    validate_mp4_header(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00")


@pytest.mark.skipif(not FFMPEG or not FFPROBE or not (REPO_ROOT / "docs/assets/chicken_dance.mp4").is_file(), reason="Needs ffmpeg and chicken_dance.mp4")
def test_normalize_video_window(tmp_path):
    dst = tmp_path / "trimmed.mp4"
    start, win = normalize_video_window(
        REPO_ROOT / "docs/assets/chicken_dance.mp4",
        dst,
        start_seconds=0.5,
        window_seconds=2.5,
        ffmpeg_bin=FFMPEG,
        ffprobe_bin=FFPROBE,
    )
    assert start == pytest.approx(0.5, abs=0.05)
    assert win == pytest.approx(2.5, abs=0.05)
    assert dst.is_file() and dst.stat().st_size > 1000


@pytest.mark.skipif(not HAS_LOCAL_MODELS or not FFMPEG or not FFPROBE, reason="Needs local epoch_0100.pt, ffmpeg, and staged assets")
def test_service_and_fastapi_end_to_end(tmp_path):
    calls = {"extract": 0}

    def fake_extractor(norm_mp4: Path, work_dir: Path, static_camera: bool) -> Path:
        calls["extract"] += 1
        with np.load(REPO_ROOT / "runs/chicken_walk_20261030_v1/smpl_world.npz", allow_pickle=False) as d:
            out = work_dir / "smpl_world.npz"
            np.savez(
                out,
                format=d["format"],
                coordinates=d["coordinates"],
                fps=d["fps"],
                rest_joints=d["rest_joints"],
                global_rotations=d["global_rotations"][:90],
                root_positions=d["root_positions"][:90],
            )
            return out

    service = MotionInferenceService(
        checkpoint_path=REPO_ROOT / "checkpoints/epoch_0100.pt",
        neutral_seed_path=REPO_ROOT / "modal_backend/.staged_assets/neutral_seed.pt",
        chicken_ref_path=REPO_ROOT / "modal_backend/.staged_assets/chicken_reference.npz",
        cache_dir=tmp_path / "cache",
        repo_root=REPO_ROOT,
        ffmpeg_bin=FFMPEG,
        ffprobe_bin=FFPROBE,
        device="cpu",
        extractor_fn=fake_extractor,
    )
    app = create_app(
        service,
        extract_limiter=SlidingWindowRateLimiter(max_requests=3, window_seconds=60),
        steer_limiter=SlidingWindowRateLimiter(max_requests=10, window_seconds=60),
    )
    client = TestClient(app)

    # 1. Health endpoint
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["epoch"] == 100
    assert r.json()["default_reference_id"] == CHICKEN_REFERENCE_ID

    # 2. Steer on built-in chicken_default without running GVHMR
    r_steer = client.post(
        "/api/steer",
        json={"reference_id": CHICKEN_REFERENCE_ID, "preset": "left_circle", "seconds": 2.5},
    )
    assert r_steer.status_code == 200
    data_s = r_steer.json()
    assert data_s["gen_frames"] == 75
    assert len(data_s["epoch100"]) == 75 * 23 * 3
    assert calls["extract"] == 0

    # 3. Unknown / traversal reference_id handling
    assert client.post("/api/steer", json={"reference_id": "../secret"}).status_code == 400
    assert client.post("/api/steer", json={"reference_id": "deadbeef" * 3}).status_code == 404

    # 4. Extract & cache hit on identical clip window
    mp4_bytes = (REPO_ROOT / "docs/assets/chicken_dance.mp4").read_bytes()
    form = {"start_seconds": "0.0", "window_seconds": "3.0", "seconds": "2.0", "preset": "forward"}
    r1 = client.post("/api/extract-and-rollout", files={"video": ("clip.mp4", mp4_bytes, "video/mp4")}, data=form)
    assert r1.status_code == 200
    j1 = r1.json()
    assert j1["cached"] is False
    assert j1["gen_frames"] == 60
    assert calls["extract"] == 1

    r2 = client.post("/api/extract-and-rollout", files={"video": ("clip.mp4", mp4_bytes, "video/mp4")}, data=form)
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert r2.json()["reference_id"] == j1["reference_id"]
    assert calls["extract"] == 1

    # 5. Re-steer from freshly cached reference_id skips GVHMR
    r3 = client.post("/api/steer", json={"reference_id": j1["reference_id"], "preset": "s_curve", "seconds": 2.0})
    assert r3.status_code == 200
    assert r3.json()["gen_frames"] == 60
    assert calls["extract"] == 1

    # 6. Invalid header (3rd extract request consumes limit=3), then rate limit check
    r_bad = client.post("/api/extract-and-rollout", files={"video": ("bad.mp4", b"not-an-mp4" * 4, "video/mp4")}, data=form)
    assert r_bad.status_code == 400
    r_rl = client.post("/api/extract-and-rollout", files={"video": ("bad.mp4", b"not-an-mp4" * 4, "video/mp4")}, data=form)
    assert r_rl.status_code == 429

    # Verify MAX_UPLOAD_BYTES constant consistency
    assert MAX_UPLOAD_BYTES == 25 * 1024 * 1024


def test_gateway_enforces_visitor_and_studio_quotas_across_routes_and_restarts(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    pytest.importorskip("modal")
    from modal_backend import modal_app

    slots = {}

    class TestSlots:
        def put(self, key, value, *, skip_if_exists):
            assert skip_if_exists
            if key in slots:
                return False
            slots[key] = value
            return True

    calls = []
    worker = SimpleNamespace(
        extract=SimpleNamespace(remote=lambda **kwargs: calls.append("extract") or {}),
        steer=SimpleNamespace(remote=lambda *args: calls.append("steer") or {}),
    )
    monkeypatch.setattr(modal_app, "daily_slots", TestSlots())
    monkeypatch.setattr(modal_app, "StudioWorker", lambda: worker)
    monkeypatch.setattr(modal_app, "DAILY_GPU_JOBS", 8)
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(modal_app, "datetime", SimpleNamespace(now=lambda tz: now))
    gateway = modal_app.studio_api.local
    client = TestClient(gateway(), client=("192.0.2.1", 50000))
    steer = {"reference_id": CHICKEN_REFERENCE_ID}
    assert client.get("/health").status_code == 200
    assert client.post("/api/steer", json={"reference_id": "../invalid"}).status_code == 400
    assert not slots
    clip = b"\x00\x00\x00\x18ftypisom"
    assert client.post("/api/extract-and-rollout", files={"video": ("clip.mp4", clip)}).status_code == 200

    restarted = gateway()
    client = TestClient(restarted, client=("192.0.2.1", 50001))
    for _ in range(modal_app.DAILY_GPU_JOBS_PER_VISITOR - 1):
        assert client.post("/api/steer", json=steer).status_code == 200
    response = client.post("/api/steer", json=steer, headers={"X-Forwarded-For": "192.0.2.2"})
    assert response.status_code == 429
    assert "Your network" in response.json()["detail"]
    assert client.post("/api/extract-and-rollout", files={"video": ("clip.mp4", clip)}).status_code == 429

    other = TestClient(restarted, client=("192.0.2.2", 50000))
    for _ in range(2):
        assert other.post("/api/steer", json=steer).status_code == 200
    response = other.post("/api/steer", json=steer)
    assert response.status_code == 429
    assert "The studio" in response.json()["detail"]
    assert len(calls) == modal_app.DAILY_GPU_JOBS

    now += timedelta(days=1)
    assert client.post("/api/steer", json=steer).status_code == 200
