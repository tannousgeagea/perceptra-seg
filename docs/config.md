# Configuration reference

One `SegmentorConfig` (`perceptra_seg/config.py`) configures the SDK and the server. Every setting below
is read by the code; there are no others.

## Where values come from

| Source | SDK | Server |
|---|---|---|
| Built-in defaults | yes | yes |
| YAML file | `SegmentorConfig.from_yaml(path)` | `SEGMENTOR_CONFIG=/path/config.yaml` or `perceptra-seg serve --config` |
| Environment, `SEGMENTOR_<SECTION>_<FIELD>` | only if you call `config.apply_env_overrides()` | always, on top of the file |
| Keyword arguments | `Segmentor(model=..., device=..., **{"outputs.min_area_ratio": 0.01})` | |

Environment values are validated like any other value; list fields take comma-separated values
(`SEGMENTOR_SERVER_API_KEYS=key1,key2`). Variables that name no setting are ignored, and so are unknown
keys in a YAML file.

[config.yaml](../config.yaml) in the repository root lists every setting.

## `model`

| Field | Default | Description |
|---|---|---|
| `name` | `sam_v1` | `sam_v1`, `sam_v2` or `sam_v3`. SDK only: the server loads the models named in `SEGMENTOR_MODEL_NAMES` (see below). |
| `encoder_variant` | `vit_h` | Checkpoint size for sam_v1 (`vit_h`, `vit_l`, `vit_b`) and sam_v2 (`vit_h`/`vit_l` → hiera large, `vit_b` → hiera base+). Not used by sam_v3. |
| `checkpoint_path` | `null` | Local weights file. `null` downloads on first use: sam_v1/sam_v2 into `$PERCEPTRA_SEG_CACHE_DIR` (default `~/.cache/segmentor/`), sam_v3 from HuggingFace into `$HF_HOME` (needs `HF_TOKEN`). |

sam_v3 also accepts its checkpoint as `SEGMENTOR_SAM3_CHECKPOINT=/path/sam3.pt`.

## `runtime`

| Field | Default | Description |
|---|---|---|
| `backend` | `torch` | The only runtime backend. |
| `device` | `cuda` | `cuda`, `cuda:1`, `cpu`. sam_v1/sam_v2 fall back to CPU when CUDA is unavailable; sam_v3 requires CUDA. |
| `precision` | `fp32` | `fp32`, `fp16` or `bf16` autocast on CUDA (weights stay fp32). sam_v1 runs `bf16` as `fp16`; sam_v3 always runs `bf16`. |
| `compile` | `false` | `torch.compile` the image encoder at load (~10-30 s). Applied to sam_v3 and to sam_v1 in fp32; ignored for sam_v2 and for sam_v1 in fp16/bf16. |

## `outputs`

| Field | Default | Description |
|---|---|---|
| `default_formats` | `["rle"]` | Formats filled in when a call does not pass `output_formats`: `rle`, `png`, `polygons`, `numpy`. |
| `min_area_ratio` | `0.001` | With `postprocess.remove_small_components`: mask components smaller than this fraction of the image are dropped. |
| `smooth_tolerance` | `3.0` | Corner-rounding radius (pixels) for polygons. `0` disables it. |
| `simplify_tolerance` | `1.0` | Vertex-reduction tolerance (pixels) for polygons. |

## `thresholds`

| Field | Default | Description |
|---|---|---|
| `concept_confidence_threshold` | `0.5` | sam_v3 text/exemplar detections scoring below this are dropped by the model. |

## `postprocess`

| Field | Default | Description |
|---|---|---|
| `remove_small_components` | `true` | Drop small disconnected regions (see `outputs.min_area_ratio`). |
| `morphological_closing` | `true` | Close small holes and gaps in the mask. |
| `closing_kernel_size` | `5` | Kernel size (pixels) of that closing. |

The shipped `config.yaml` sets `morphological_closing: false` and `closing_kernel_size: 3`.

## `server`

Used by the REST server only.

| Field | Default | Description |
|---|---|---|
| `host`, `port`, `workers` | `0.0.0.0`, `8080`, `1` | Used by `perceptra-seg serve`. With `uvicorn perceptra_seg.server.main:app` pass `--host`/`--port` to uvicorn. |
| `cors_origins` | `["*"]` | Allowed CORS origins. |
| `api_keys` | `[]` | Bearer tokens accepted on the segmentation endpoints. **Required**: with none configured every segmentation request is answered 503. |
| `allow_anonymous` | `false` | Serve without API keys. Only for a network nobody else can reach. |
| `allow_image_urls` | `false` | Let requests pass an image as an `http(s)://` URL, which the service then fetches: public addresses only, no redirects, size-limited. |
| `image_url_allowed_hosts` | `[]` | Internal hosts that may be fetched from as well, e.g. `["minio:9000"]`. |
| `max_image_size_mb` | `20` | Larger images are answered 413. |
| `max_image_dimension` | `8000` | Images wider or taller than this are answered 413. |
| `request_timeout` | `30` | Seconds a request may wait for its model before a 503 with `Retry-After`. |
| `max_queue_per_model` | `16` | Requests admitted per model (running + waiting); further requests get 429 with `Retry-After`. |

## `logging`

Used by the REST server only; it configures the `perceptra_seg` logger.

| Field | Default | Description |
|---|---|---|
| `level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`. |
| `format` | `json` | `json` (one object per line) or `text`. |
| `log_file` | `null` | Write to this file instead of stderr. |

## Server-only environment variables

These are not config fields:

| Variable | Description |
|---|---|
| `SEGMENTOR_MODEL_NAMES` | Comma-separated models to load, e.g. `sam_v3,sam_v2`. The first one that loads is the default for requests without `?model=`. Defaults to `sam_v2`. |
| `SEGMENTOR_MODEL_NAME` | Legacy singular form, used when `SEGMENTOR_MODEL_NAMES` is unset. |
| `SEGMENTOR_CONFIG` | YAML file to load before the environment overrides. |
| `SEGMENTOR_SAM3_CHECKPOINT` | Local sam_v3 checkpoint. |
| `PERCEPTRA_SEG_CACHE_DIR` | Where sam_v1/sam_v2 checkpoints are downloaded (`/models/perceptra-seg` in the image). |
| `PERCEPTRA_SEG_BUILD_INFO` | JSON file merged into `build` in `/v1/healthz` (default `/app/build-info.json`, written by the Dockerfile). |
| `HF_TOKEN`, `HF_HOME` | HuggingFace access token and cache for the gated sam_v3 weights. |

The Docker Compose file maps shorter names (`SEG_MODELS`, `SEG_API_KEYS`, `SEG_DEVICE`, ...) onto these; see
[.env.example](../.env.example).
