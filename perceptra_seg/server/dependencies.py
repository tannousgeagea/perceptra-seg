"""FastAPI dependencies of the segmentation routes: auth, model selection, image decoding."""

import base64
import binascii
import io
import logging
import secrets

from fastapi import HTTPException, Query, Request, status
from PIL import Image
from starlette.concurrency import run_in_threadpool

from perceptra_seg.server.pool import LoadedModel
from perceptra_seg.server.safe_fetch import FetchError, FetchRefused, fetch

logger = logging.getLogger(__name__)


async def verify_api_key(request: Request) -> None:
    """Verify the bearer token. No keys configured: refused, unless anonymous use was switched on."""
    config = request.app.state.config
    if not config.server.api_keys:
        if config.server.allow_anonymous:
            return
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No API keys are configured for this service (SEGMENTOR_SERVER_API_KEYS).",
        )

    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authorization header",
        )

    token = auth_header[7:].encode()
    if not any(secrets.compare_digest(token, key.encode()) for key in config.server.api_keys):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key",
        )


async def get_model(
    request: Request,
    model: str | None = Query(
        None,
        description="Model to use (e.g. 'sam_v2', 'sam_v3'). Omit to use the primary model.",
    ),
) -> LoadedModel:
    """Resolve the requested model."""
    models: dict[str, LoadedModel] = request.app.state.models
    if not models:
        raise HTTPException(status_code=503, detail="No models loaded")

    model_name = model or request.app.state.primary_model
    entry = models.get(model_name)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' is not loaded. Available: {sorted(models.keys())}",
        )
    return entry


async def decode_image(image_str: str, request: Request) -> bytes:
    """Off the event loop: decoding is CPU work and a URL fetch waits on the network."""
    return await run_in_threadpool(_decode_image, image_str, request)


def _decode_image(image_str: str, request: Request) -> bytes:
    """
    The image's bytes: decoded from base64, or fetched from a URL when the
    operator allows that. Always bytes: what a caller sends is never handed
    on as an address or a file path for something else to open.
    """
    server = request.app.state.config.server
    max_bytes = server.max_image_size_mb * 1024 * 1024
    if image_str.lstrip().lower().startswith(("http://", "https://")):
        if not server.allow_image_urls:
            raise HTTPException(
                status_code=400,
                detail="Image URLs are not accepted by this service. Send the image base64-encoded.",
            )
        try:
            data = fetch(
                image_str.strip(),
                max_bytes=max_bytes,
                timeout=min(server.request_timeout, 15),
                allowed_hosts=server.image_url_allowed_hosts,
            )
        except FetchRefused as e:
            logger.warning("image_url_refused reason=%s", e)
            raise HTTPException(status_code=400, detail=f"Image URL refused: {e}")
        except FetchError as e:
            raise HTTPException(status_code=400, detail=f"Image URL could not be fetched: {e}")
    else:
        if "base64," in image_str:
            image_str = image_str.split("base64,", 1)[1]
        if len(image_str) * 3 / 4 > max_bytes:
            raise HTTPException(status_code=413, detail=f"Image exceeds {server.max_image_size_mb} MB")
        try:
            data = base64.b64decode(image_str, validate=True)
        except (binascii.Error, ValueError) as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {e}")

    try:
        width, height = Image.open(io.BytesIO(data)).size  # header only, no full decode
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Unreadable image: {e}")
    if max(width, height) > server.max_image_dimension:
        raise HTTPException(
            status_code=413,
            detail=f"Image {width}x{height} exceeds max dimension {server.max_image_dimension}",
        )
    return data
