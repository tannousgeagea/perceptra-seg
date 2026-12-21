"""/v1/healthz: liveness for the container healthcheck plus per-model queue state."""

from typing import Any

from fastapi import APIRouter, Request

from perceptra_seg.server.pool import LoadedModel

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def health_check(request: Request) -> dict[str, Any]:
    """Status, every loaded model and the build this image was made from. Needs no API key."""
    models: dict[str, LoadedModel] = request.app.state.models
    primary: str | None = request.app.state.primary_model

    try:
        import torch

        gpu_total_mb = round(torch.cuda.memory_allocated() / 1024 / 1024, 1) if torch.cuda.is_available() else None
    except Exception:
        gpu_total_mb = None

    primary_seg = models[primary].segmentor if primary in models else None
    return {
        "status": "ok" if models else "degraded",
        "primary_model": primary,
        "models": {
            name: {
                "loaded": True,
                "device": entry.segmentor.config.runtime.device,
                "precision": entry.segmentor.config.runtime.precision,
                "pending": entry.pending,
                "max_pending": entry.max_pending,
            }
            for name, entry in models.items()
        },
        "gpu_memory_used_mb": gpu_total_mb,
        "build": request.app.state.build_info,
        # Flat fields describing the primary model, kept for clients written before multi-model.
        "model_loaded": bool(models),
        "model_name": primary,
        "device": primary_seg.config.runtime.device if primary_seg else None,
        "precision": primary_seg.config.runtime.precision if primary_seg else None,
    }
