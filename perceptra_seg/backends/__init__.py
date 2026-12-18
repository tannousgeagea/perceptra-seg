"""SAM backends and the registry that picks one for a config.

Backend modules import torch and the upstream model package, so they are imported only
when a model is actually loaded; ``import perceptra_seg`` stays light.
"""

import importlib
import importlib.util
from dataclasses import dataclass

from perceptra_seg.backends.base import BaseSAMBackend, Box, Point
from perceptra_seg.config import SegmentorConfig
from perceptra_seg.exceptions import BackendError, ModelLoadError

__all__ = ["BACKENDS", "BaseSAMBackend", "Box", "Point", "create_backend"]


@dataclass(frozen=True)
class BackendSpec:
    module: str  # module holding the backend class
    class_name: str
    requires: str  # upstream model package the backend imports
    pip_spec: str  # how to install it


# Keyed by "<runtime.backend>_<model.name>".
BACKENDS: dict[str, BackendSpec] = {
    "torch_sam_v1": BackendSpec(
        "perceptra_seg.backends.torch_sam_v1",
        "TorchSAMv1Backend",
        "segment_anything",
        "git+https://github.com/facebookresearch/segment-anything.git",
    ),
    "torch_sam_v2": BackendSpec(
        "perceptra_seg.backends.torch_sam_v2",
        "TorchSAMv2Backend",
        "sam2",
        "git+https://github.com/facebookresearch/sam2.git",
    ),
    "torch_sam_v3": BackendSpec(
        "perceptra_seg.backends.torch_sam_v3",
        "TorchSAMv3Backend",
        "sam3",
        "git+https://github.com/facebookresearch/sam3.git",
    ),
}


def create_backend(config: SegmentorConfig) -> BaseSAMBackend:
    """Build and load the backend for ``config``; every failure is a ``ModelLoadError``."""
    key = f"{config.runtime.backend}_{config.model.name}"
    try:
        spec = BACKENDS.get(key)
        if spec is None:
            raise BackendError(f"Unknown backend: {key} (available: {', '.join(BACKENDS)})")
        if importlib.util.find_spec(spec.requires) is None:
            raise ModelLoadError(
                f"'{spec.requires}' is not installed. Install it with:\n  pip install \"{spec.pip_spec}\""
            )
        backend: BaseSAMBackend = getattr(importlib.import_module(spec.module), spec.class_name)(config)
        backend.load()
    except Exception as e:
        raise ModelLoadError(f"Failed to load backend {key}: {e}") from e
    return backend
