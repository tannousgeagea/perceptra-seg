"""Configuration shared by the SDK and the server.

Every field here is read somewhere; a setting that nothing honours does not belong in this file.
"""

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

ModelName = Literal["sam_v1", "sam_v2", "sam_v3"]
OutputFormat = Literal["rle", "png", "polygons", "numpy"]

ENV_PREFIX = "SEGMENTOR_"


class ModelConfig(BaseModel):
    name: ModelName = "sam_v1"
    encoder_variant: Literal["vit_h", "vit_l", "vit_b"] = "vit_h"  # SAM v1/v2 checkpoint size
    checkpoint_path: str | None = None  # None = download into the checkpoint cache


class RuntimeConfig(BaseModel):
    backend: Literal["torch"] = "torch"
    device: str = "cuda"
    precision: Literal["fp16", "bf16", "fp32"] = "fp32"
    # torch.compile the image encoder (one-time warm-up at load, ~10-30 s). Applies where it was
    # measured to help without changing masks: sam_v3 (~1.14x) and sam_v1 in fp32 (~1.3x);
    # ignored for sam_v2 (slower) and for sam_v1 in fp16/bf16 (masks drift).
    compile: bool = False


class OutputsConfig(BaseModel):
    default_formats: list[OutputFormat] = ["rle"]
    min_area_ratio: float = 0.001  # components smaller than this fraction of the image are dropped
    smooth_tolerance: float = 3.0  # Shapely buffer radius for polygon corner rounding
    simplify_tolerance: float = 1.0  # Shapely simplify tolerance (vertex reduction)


class ThresholdsConfig(BaseModel):
    concept_confidence_threshold: float = 0.5  # SAM3 text/exemplar detections below this are dropped


class PostprocessConfig(BaseModel):
    remove_small_components: bool = True
    morphological_closing: bool = True
    closing_kernel_size: int = 5


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"  # host, port and workers are used by `perceptra-seg serve`
    port: int = 8080
    workers: int = 1
    cors_origins: list[str] = ["*"]
    api_keys: list[str] = Field(default_factory=list)
    # With no API keys the service answers 503 to every segmentation request,
    # unless the operator says in so many words that anyone may use it.
    allow_anonymous: bool = False
    # An image given as a URL is fetched by the service itself. Off unless the
    # operator turns it on; then only from public addresses (server/safe_fetch.py),
    # plus the internal hosts named here ("minio:9000").
    allow_image_urls: bool = False
    image_url_allowed_hosts: list[str] = Field(default_factory=list)
    max_image_size_mb: int = 20
    max_image_dimension: int = 8000
    request_timeout: float = 30  # seconds a request may wait for its model before a 503
    max_queue_per_model: int = 16  # admitted requests per model (running + waiting); beyond -> 429


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["json", "text"] = "json"
    log_file: str | None = None


class SegmentorConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    outputs: OutputsConfig = Field(default_factory=OutputsConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SegmentorConfig":
        with open(path) as f:
            return cls(**(yaml.safe_load(f) or {}))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SegmentorConfig":
        return cls(**data)

    def apply_env_overrides(self) -> None:
        """Apply ``SEGMENTOR_<SECTION>_<FIELD>=value`` overrides, e.g. ``SEGMENTOR_RUNTIME_DEVICE=cpu``.

        Values are validated/coerced by pydantic; list fields take comma-separated values
        (``SEGMENTOR_SERVER_API_KEYS=key1,key2``). Variables that name no config field are ignored.
        """
        for key, value in os.environ.items():
            if not key.startswith(ENV_PREFIX):
                continue
            section, _, field = key[len(ENV_PREFIX) :].lower().partition("_")
            section_obj = getattr(self, section, None)
            if not isinstance(section_obj, BaseModel) or field not in type(section_obj).model_fields:
                continue

            parsed: Any = value
            if isinstance(getattr(section_obj, field), list):
                parsed = [v.strip() for v in value.split(",") if v.strip()]
            data = section_obj.model_dump()
            data[field] = parsed
            setattr(self, section, type(section_obj).model_validate(data))


def load_config(path: str | Path | None = None) -> SegmentorConfig:
    """Config for a server process: YAML file (``path`` or ``$SEGMENTOR_CONFIG``) plus env overrides."""
    path = path or os.getenv("SEGMENTOR_CONFIG", "").strip()
    cfg = SegmentorConfig.from_yaml(path) if path else SegmentorConfig()
    cfg.apply_env_overrides()
    return cfg
