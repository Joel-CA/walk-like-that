"""FastAPI application exposing GVHMR extraction and epoch_0100 steering endpoints."""
from __future__ import annotations

from ipaddress import IPv6Address, ip_address, ip_network
import os
from typing import Callable

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .pipeline import (
    ALLOWED_CORS_ORIGINS,
    DEFAULT_ROLLOUT_SECONDS,
    DEFAULT_WINDOW_SECONDS,
    MAX_UPLOAD_BYTES,
    InputValidationError,
    MotionInferenceService,
    PayloadTooLargeError,
    ReferenceNotFoundError,
    SlidingWindowRateLimiter,
    clamp_steering,
    validate_mp4_header,
    CHICKEN_REFERENCE_ID,
    REF_ID_PATTERN,
)


class SteerRequest(BaseModel):
    reference_id: str
    preset: str = "constant"
    vx: float = 0.8
    vy: float = 0.0
    yaw_rate: float = 0.0
    style_weight: float = 4.0
    past_weight: float = 1.0
    seconds: float = DEFAULT_ROLLOUT_SECONDS
    seed: int = 20261103


def _client_ip(request: Request) -> str:
    # Modal supplies the client address in the ASGI scope.
    try:
        address = ip_address(request.client.host) if request.client else None
    except ValueError:
        return "unknown"
    if isinstance(address, IPv6Address):
        if address.ipv4_mapped:
            return str(address.ipv4_mapped)
        return str(ip_network((address, 64), strict=False))
    return str(address) if address else "unknown"


async def _read_limited_upload(upload: UploadFile, limit: int = MAX_UPLOAD_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise PayloadTooLargeError(f"Uploaded file exceeds {limit // (1024 * 1024)} MB limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _cors_origins() -> list[str]:
    extra = [x.strip() for x in os.environ.get("WLT_ALLOWED_ORIGINS", "").split(",") if x.strip()]
    return ALLOWED_CORS_ORIGINS + [x for x in extra if x not in ALLOWED_CORS_ORIGINS]


def create_app(
    service: MotionInferenceService,
    extract_limiter: SlidingWindowRateLimiter | None = None,
    steer_limiter: SlidingWindowRateLimiter | None = None,
    on_cache_write: Callable[[], None] | None = None,
    reserve_job: Callable[[str], None] | None = None,
) -> FastAPI:
    """Create the FastAPI ASGI app around a MotionInferenceService instance."""
    app = FastAPI(title="Walk Like That Studio API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    extract_rl = extract_limiter or SlidingWindowRateLimiter(max_requests=6, window_seconds=300)
    steer_rl = steer_limiter or SlidingWindowRateLimiter(max_requests=30, window_seconds=300)

    def _enforce_rate(limiter: SlidingWindowRateLimiter, request: Request) -> None:
        allowed, retry_after = limiter.allow(_client_ip(request))
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit reached; retry in {retry_after}s",
                headers={"Retry-After": str(retry_after)},
            )

    @app.get("/health")
    def health() -> dict:
        return service.metadata()

    @app.post("/api/extract-and-rollout")
    async def extract_and_rollout_route(
        request: Request,
        video: UploadFile = File(...),
        start_seconds: float = Form(0.0),
        window_seconds: float = Form(DEFAULT_WINDOW_SECONDS),
        static_camera: bool = Form(False),
        preset: str = Form("constant"),
        vx: float = Form(0.8),
        vy: float = Form(0.0),
        yaw_rate: float = Form(0.0),
        style_weight: float = Form(4.0),
        past_weight: float = Form(1.0),
        seconds: float = Form(DEFAULT_ROLLOUT_SECONDS),
        seed: int = Form(20261103),
    ) -> dict:
        _enforce_rate(extract_rl, request)
        try:
            steering = clamp_steering(
                preset=preset,
                vx=vx,
                vy=vy,
                yaw_rate=yaw_rate,
                style_weight=style_weight,
                past_weight=past_weight,
                seconds=seconds,
                seed=seed,
            )
            video_bytes = await _read_limited_upload(video, limit=MAX_UPLOAD_BYTES)
            validate_mp4_header(video_bytes[:16])
            if reserve_job is not None:
                reserve_job(_client_ip(request))
            result = service.extract_and_rollout(
                video_bytes=video_bytes,
                start_seconds=start_seconds,
                window_seconds=window_seconds,
                static_camera=static_camera,
                steering=steering,
            )
            if not result.get("cached", True) and on_cache_write is not None:
                on_cache_write()
            return result
        except PayloadTooLargeError as err:
            raise HTTPException(status_code=413, detail=str(err)) from err
        except InputValidationError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except ReferenceNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err

    @app.post("/api/steer")
    def steer_route(request: Request, body: SteerRequest) -> dict:
        _enforce_rate(steer_rl, request)
        try:
            steering = clamp_steering(
                preset=body.preset,
                vx=body.vx,
                vy=body.vy,
                yaw_rate=body.yaw_rate,
                style_weight=body.style_weight,
                past_weight=body.past_weight,
                seconds=body.seconds,
                seed=body.seed,
            )
            if body.reference_id != CHICKEN_REFERENCE_ID and not REF_ID_PATTERN.fullmatch(body.reference_id):
                raise InputValidationError("Invalid reference_id format")
            if reserve_job is not None:
                reserve_job(_client_ip(request))
            return service.steer(body.reference_id, steering)
        except InputValidationError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except ReferenceNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err

    return app
