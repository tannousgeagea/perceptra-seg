"""Loaded models and the admission control in front of each one."""

from dataclasses import dataclass
from typing import Any

from starlette.concurrency import run_in_threadpool

from perceptra_seg.config import ServerConfig
from perceptra_seg.server.gate import QUEUE_DEPTH, REJECTED, GpuGate, OverloadedError


@dataclass
class LoadedModel:
    """A loaded Segmentor plus admission control for it.

    The segmentor's backend is wrapped in a ``GpuGate``, so only the model call itself is
    exclusive; image loading and post-processing of concurrent requests overlap. At most
    ``max_pending`` requests are admitted per model (running + waiting); beyond that the
    request is rejected with 429 before it takes a worker thread.
    """

    name: str
    segmentor: Any
    max_pending: int = 16
    pending: int = 0  # only touched on the event loop

    async def run(self, method: str, **kwargs: Any) -> Any:
        if self.pending >= self.max_pending:
            REJECTED.labels(self.name, "queue_full").inc()
            raise OverloadedError(self.name)
        self.pending += 1
        QUEUE_DEPTH.labels(self.name).inc()
        try:
            return await run_in_threadpool(getattr(self.segmentor, method), **kwargs)
        finally:
            self.pending -= 1
            QUEUE_DEPTH.labels(self.name).dec()


def serve(name: str, segmentor: Any, server: ServerConfig) -> LoadedModel:
    """Gate the segmentor's backend and wrap the segmentor with admission control."""
    if segmentor.backend is not None and not isinstance(segmentor.backend, GpuGate):
        segmentor.backend = GpuGate(name, segmentor.backend, server.request_timeout)
    return LoadedModel(name=name, segmentor=segmentor, max_pending=server.max_queue_per_model)
