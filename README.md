# Perceptra Seg

Segmentation with Segment Anything Models (SAM v1, v2 and v3).

Use it three ways:

- **Python SDK** (`perceptra_seg.Segmentor`): run models in-process.
- **REST server** (`perceptra_seg.server`, `docker compose up`): a standalone segmentation service for your infrastructure.
- **REST client** (`perceptra_seg.SegmentorClient`): call a deployed server from any Python app (no torch needed).

## Features

- 🚀 **Easy to use**: Simple Python SDK, REST API and API client
- 📦 **Multiple models**: SAM v1, SAM v2 and SAM v3 (latest upstream `facebookresearch/sam3`), several served at once
- 🎯 **Flexible prompts**: Boxes, points, text (concepts), visual exemplars
- 📤 **Multiple outputs**: RLE, PNG, polygons, numpy arrays
- ⚡ **Performance**: GPU acceleration, mixed precision, optional `torch.compile`, one image encoding shared by batched prompts
- 🐳 **Ready for production**: Docker Compose deployment, API keys, per-model admission control, Prometheus metrics, structured logging

## Installation

```bash
# SDK with PyTorch backend
pip install "perceptra-seg[torch]"

# + FastAPI server
pip install "perceptra-seg[server,torch]"

# REST client only (talks to a deployed server; no torch required)
pip install perceptra-seg
```

The SAM model code is not on PyPI; install the models you need from their official repos:

```bash
pip install "git+https://github.com/facebookresearch/segment-anything.git"   # sam_v1
pip install "git+https://github.com/facebookresearch/sam2.git"               # sam_v2
pip install "perceptra-seg[sam3]" "git+https://github.com/facebookresearch/sam3.git"  # sam_v3 (latest)
```

SAM3 notes:

- Requires a CUDA GPU (upstream has no CPU path) and PyTorch ≥ 2.7.
- Weights are gated on HuggingFace: request access to [facebook/sam3](https://huggingface.co/facebook/sam3)
  and set `HF_TOKEN`, or point `checkpoint_path` / `SEGMENTOR_SAM3_CHECKPOINT` at a local `sam3.pt`.
- To pick up upstream changes later: `pip install -U --force-reinstall --no-deps "git+https://github.com/facebookresearch/sam3.git"`.

## Quick Start

### Python SDK

```python
from perceptra_seg import Segmentor
import numpy as np

# Initialize
segmentor = Segmentor(model="sam_v2", device="cuda")

# Load your image
image = np.array(...)  # or PIL.Image, encoded bytes, path, URL

# Segment from bounding box
result = segmentor.segment_from_box(
    image,
    box=(100, 100, 400, 400),
    output_formats=["numpy", "rle", "png", "polygons"]
)

print(f"Score: {result.score}, Area: {result.area} pixels")
print(f"Mask shape: {result.mask.shape}")

# Segment from points
result = segmentor.segment_from_points(
    image,
    points=[(250, 200, 1), (300, 250, 1)],  # (x, y, label)
    output_formats=["numpy"]
)

segmentor.close()
```

SAM3 concept prompts:

```python
seg = Segmentor(model="sam_v3", device="cuda")
trucks = seg.segment_from_text(image, "truck")                        # every truck
similar = seg.segment_from_exemplar_box(image, (120, 80, 300, 260))  # everything like this object
by_label = seg.segment_from_text_batch(image, ["truck", "wheel"])    # one image encoding, many concepts
```

### REST API

Start the server:

```bash
SEGMENTOR_MODEL_NAMES=sam_v3,sam_v2 SEGMENTOR_SERVER_API_KEYS=change-me \
  uvicorn perceptra_seg.server.main:app --host 0.0.0.0 --port 8080
```

Call it with the bundled client:

```python
from perceptra_seg import SegmentorClient

client = SegmentorClient("http://localhost:8080", api_key="change-me")
client.health()
client.segment_box("truck.jpg", (100, 100, 400, 400), output_formats=["rle", "polygons"])
client.segment_text("truck.jpg", "wheel", model="sam_v3")
client.segment_points(image_array, [(250, 200, 1)], model="sam_v2")
```

Or with plain HTTP (`image` is base64; an `http(s)://` URL only when the operator has switched URL fetching on; `?model=` selects a loaded model):

```bash
curl -X POST "http://localhost:8080/v1/segment/text?model=sam_v3" \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d "{\"image\": \"$(base64 -w0 truck.jpg)\", \"text\": \"wheel\"}"
```

Interactive API docs are served at `/docs`.

## Deploying the service (Docker Compose)

Requires Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
cp .env.example .env      # set HF_TOKEN, SEG_API_KEYS, SEG_MODELS, ...
docker compose up -d --build
curl http://localhost:29086/v1/healthz
```

- **Latest SAM3**: the image installs `facebookresearch/sam3` from git at build time (`SAM3_REF`, default `main`).
  Every `docker compose build` checks upstream and rebuilds that layer when a new commit exists.
  For reproducible production deploys, pin a commit: `SAM3_REF=<sha> docker compose build`.
  `/v1/healthz` reports the deployed commit under `build.sam3_commit`.
- **Weights** are not baked into the image. They download on first start into the `models` volume and
  persist across restarts and rebuilds. To warm the cache before a deploy:
  `docker compose run --rm perceptra-seg python scripts/download_sam3.py`.
- **Auth**: set `SEG_API_KEYS=key1,key2`; clients send `Authorization: Bearer <key>`. `/v1/healthz` and `/metrics` stay public. Keys are required: with none, segmentation requests are answered `503`. On a network nobody else can reach, `SEG_ALLOW_ANONYMOUS=true` (`SEGMENTOR_SERVER_ALLOW_ANONYMOUS`) serves without keys.
- **Image URLs**: the service does not fetch URLs unless `SEG_ALLOW_IMAGE_URLS=true` (`SEGMENTOR_SERVER_ALLOW_IMAGE_URLS`); send images base64-encoded. When on, only public addresses are fetched from, the connection goes to the address that was checked, redirects are not followed and the size limit applies (`perceptra_seg/server/safe_fetch.py`). An internal image store is named by the operator: `SEGMENTOR_SERVER_IMAGE_URL_ALLOWED_HOSTS=minio:9000`.
- **Port**: published on `127.0.0.1` by default (`SEG_BIND=0.0.0.0` to serve other machines).
- **Models**: `SEG_MODELS=sam_v3,sam_v2` loads both; the first is the default.
- **Concurrency**: each model runs one inference at a time (models keep per-image state); different models
  run concurrently. Image decoding/fetching, validation and post-processing (RLE, polygons, PNG) run outside
  that lock, so concurrent requests overlap everywhere except the GPU call.
  - Each model admits at most `SEGMENTOR_SERVER_MAX_QUEUE_PER_MODEL` requests (running + waiting, default 16);
    beyond that the service answers **429** with `Retry-After`.
  - A request that waits longer than `SEGMENTOR_SERVER_REQUEST_TIMEOUT` seconds (default 30) for its model
    gets **503** with `Retry-After`.
  - `SegmentorClient` retries 429/503 (`max_retries=2` by default, `0` disables it).
  - `/metrics`: `perceptra_queue_depth`, `perceptra_gpu_wait_seconds`, `perceptra_inference_seconds`,
    `perceptra_rejected_total`, `perceptra_image_repeat_total`; `/v1/healthz` shows `pending`/`max_pending` per model.
- **torch.compile**: `SEG_COMPILE=true` (the compose default) compiles the image encoder at startup (~10-30 s extra).
  It only applies where it was measured to help without changing masks: `sam_v3` (~1.14x encoder) and `sam_v1`
  in fp32 (~1.3x). It is ignored for `sam_v2` (slower than eager under fp16) and for `sam_v1` in fp16/bf16.
  Throughput is bounded by the GPU: on one RTX 4090, `sam_v3` serves ~10 req/s and `sam_v2` (fp16) ~16-21 req/s.
- **Limits**: `SEGMENTOR_SERVER_MAX_IMAGE_SIZE_MB` / `SEGMENTOR_SERVER_MAX_IMAGE_DIMENSION` (413 when exceeded).
- Any config value can be overridden with `SEGMENTOR_<SECTION>_<FIELD>`, or mount a YAML file and set `SEGMENTOR_CONFIG=/path/config.yaml`.

| Endpoint | Models | Purpose |
|---|---|---|
| `POST /v1/segment/box` | all | One mask from a box |
| `POST /v1/segment/points` | all | One mask from positive/negative points |
| `POST /v1/segment` | all | Several boxes and/or points (`strategy`: largest, merge, all) |
| `POST /v1/segment/text` | sam_v3 | All instances of a text concept (optional `box` exemplar) |
| `POST /v1/segment/text/batch` | sam_v3 | Several concepts, one image encoding |
| `POST /v1/segment/exemplar` | sam_v3 | All objects similar to an exemplar box |
| `POST /v1/segment/auto` | sam_v1, sam_v2 | Everything in the image, no prompt |
| `GET /v1/healthz` | | Status, loaded models, build info |
| `GET /metrics` | | Prometheus metrics |

A result is the same JSON object on every endpoint (`rle`, `png_base64` and `polygons` appear when asked for
in `output_formats`):

```json
{
  "rle": {"size": [H, W], "counts": [...]},
  "polygons": [[[x1, y1], [x2, y2], ...]],
  "score": 0.95,
  "area": 12345,
  "bbox": [x1, y1, x2, y2],
  "latency_ms": 123.4,
  "model_info": {"name": "sam_v3", "backend": "torch", "device": "cuda"},
  "request_id": "uuid"
}
```

`rle.counts` is `[start, length, start, length, ...]` over the column-major pixel sequence with 1-based
starts. It is **not** COCO RLE; pycocotools cannot decode it. Ask for `png` when you need the mask itself
(`SegmentorClient.decode_png_mask`).

## Configuration

One `SegmentorConfig` drives both the SDK and the server. Set it in code, in a YAML file
([config.yaml](config.yaml) lists every setting), or per field through the environment:

```python
from perceptra_seg import Segmentor, SegmentorConfig

seg = Segmentor(model="sam_v2", device="cuda:1", precision="fp16")      # shortcuts
seg = Segmentor(**{"outputs.min_area_ratio": 0.01})                      # any field by dotted path
seg = Segmentor(config=SegmentorConfig.from_yaml("config.yaml"))        # a file
```

```bash
export SEGMENTOR_RUNTIME_DEVICE=cuda:1          # SEGMENTOR_<SECTION>_<FIELD>
export SEGMENTOR_SERVER_API_KEYS=key1,key2      # lists are comma-separated
export SEGMENTOR_CONFIG=/path/config.yaml       # server: load a YAML file first
```

Environment variables are read by the server (and by `SegmentorConfig.apply_env_overrides()` in the SDK).
Full reference: [docs/config.md](docs/config.md).

## CLI

```bash
# One mask from a box, written as a PNG
perceptra-seg segment-box --image photo.jpg --box 10 20 200 240 --out mask.png --model sam_v2

# Start the server (models from SEGMENTOR_MODEL_NAMES)
perceptra-seg serve --config config.yaml

# Check an installation
python -m perceptra_seg.quickstart
```

## Python SDK reference

`Segmentor(config=None, **overrides)`; it is also a context manager.

| Method | Models | Returns |
|---|---|---|
| `segment_from_box(image, box)` | all | `SegmentationResult` |
| `segment_from_points(image, points)` | all | `SegmentationResult` |
| `segment_batch(image, boxes=, points=)` | all | one result per box and per point set |
| `segment(image, boxes=, points=, text=, exemplar_box=, strategy=)` | all (`text`/`exemplar_box`: sam_v3) | results combined per `strategy` (`largest`, `merge`, `all`) |
| `segment_auto(image, points_per_side=, pred_iou_thresh=, stability_score_thresh=)` | sam_v1, sam_v2 | every object, no prompt |
| `segment_from_text(image, text)` | sam_v3 | every instance of the concept |
| `segment_from_text_and_box(image, text, box)` | sam_v3 | text refined by a positive exemplar |
| `segment_from_exemplar_box(image, box)` | sam_v3 | everything similar to the object in `box` |
| `segment_from_text_batch(image, texts, min_score=)` | sam_v3 | `{text: [results]}`, one image encoding |
| `segment_from_text_batch_merged(image, texts, iou_threshold=)` | sam_v3 | flat list, overlaps across prompts removed |
| `warmup(image_size=None)`, `set_backend(name)`, `close()` | | |

Every segmentation method takes `output_formats=["rle", "png", "polygons", "numpy"]` (default:
`config.outputs.default_formats`). Boxes are `(x1, y1, x2, y2)` pixels; points are `(x, y, label)` with label
1 = foreground, 0 = background.

`SegmentationResult`: `mask` (HxW uint8), `rle`, `polygons`, `png_bytes` (each only when requested), `score`,
`area`, `bbox`, `latency_ms`, `model_info`, `request_id`, `text_label`, `metadata`; `to_dict()` gives the JSON form.

Errors derive from `SegmentorError`: `ModelLoadError`, `InvalidPromptError`, `ImageLoadError`,
`UnsupportedOperationError` (the model cannot do that prompt type), `BackendError`; `SegmentorAPIError`
(with `status_code` and `detail`) from the client.

Visualisation helpers live in `perceptra_seg.utils.visualization` (`visualize_results`, `overlay_mask`,
`create_side_by_side`, `save_visualization`); see [examples/](examples/).

## Model weights & licenses

This tool uses Meta's Segment Anything Models. **Review Meta's license terms before commercial use.**

- **sam_v1** (`vit_h`, `vit_l`, `vit_b`) and **sam_v2** (`hiera_large` for `vit_h`/`vit_l`, `hiera_base_plus` for
  `vit_b`) checkpoints are downloaded from `dl.fbaipublicfiles.com` on first use into `$PERCEPTRA_SEG_CACHE_DIR`
  (default `~/.cache/segmentor/`; `/models/perceptra-seg` in the Docker image). Set `model.checkpoint_path` to use a local file.
- **sam_v3** weights are gated on HuggingFace (see SAM3 notes above) and cached in `$HF_HOME`.

## Performance tips

1. **Batch prompts on one image**: `segment_batch`, `segment` and `segment_from_text_batch` encode the image once.
2. **Mixed precision**: `precision: "fp16"` for sam_v1/sam_v2 on GPU (sam_v3 always runs bf16).
3. **torch.compile**: `runtime.compile: true` for sam_v3 and for sam_v1 in fp32.
4. **Warm up**: call `warmup()` so the first real request does not pay for it.
5. **Smaller checkpoints**: `encoder_variant: "vit_b"` when memory is tight.

## Troubleshooting

- **`'sam2' is not installed` / `SAM3 package not found`**: the model code comes from GitHub, see
  [INSTALLATION.md](INSTALLATION.md).
- **`SAM3 requires a CUDA GPU`**: upstream sam3 has no CPU path.
- **CUDA out of memory**: use `vit_b`, `precision: "fp16"`, or load fewer models in one server.
- **Every request answers 503 "No API keys are configured"**: set `SEGMENTOR_SERVER_API_KEYS`
  (or `SEGMENTOR_SERVER_ALLOW_ANONYMOUS=true` on a closed network).
- **`does not support infer_from_text`**: text/exemplar prompts need `sam_v3`; `segment_auto` needs `sam_v1`/`sam_v2`.
- **Checkpoint download fails**: download the file yourself and set `model.checkpoint_path`.

## Project structure

```
perceptra_seg/
├── __init__.py          public API: Segmentor, SegmentorConfig, SegmentationResult, SegmentorClient, errors
├── core.py              Segmentor: prompt validation, backend calls, post-processing, output encoding
├── config.py            SegmentorConfig (YAML + SEGMENTOR_* env overrides)
├── models.py            SegmentationResult
├── exceptions.py
├── backends/            one module per model behind a registry
│   ├── base.py          the backend protocol
│   ├── torch_sam_v1.py  torch_sam_v2.py  torch_sam_v3.py
│   └── _common.py       autocast and mask-shape helpers
├── utils/               image_io, mask_utils (RLE, polygons, PNG, clean-up), visualization, checkpoints
├── client.py            SegmentorClient (core dependencies only)
├── cli.py               `perceptra-seg` command
├── quickstart.py        `python -m perceptra_seg.quickstart`
└── server/              FastAPI service (the `server` extra)
    ├── main.py          create_app(), logging, model loading, error -> HTTP status mapping
    ├── routes.py        /v1/segment endpoints      schemas.py   request/response bodies
    ├── health.py        /v1/healthz
    ├── dependencies.py  API-key check, model selection, image decoding and limits
    ├── pool.py          LoadedModel: per-model admission control (429)
    ├── gate.py          GpuGate: one inference at a time per model (503 on timeout), Prometheus metrics
    ├── middleware.py    structured request logging
    └── safe_fetch.py    the only place a caller-supplied URL is fetched
tests/        weight-free suite (fake backends); `pytest -m weights` runs the real-model tests
examples/     SDK and client examples          scripts/   smoke_test.py, download_sam3.py
docs/         quickstart.md, config.md
```

How a request flows through the server: `routes` → `dependencies` (auth, model, image bytes) →
`LoadedModel.run` (admission) → worker thread → `Segmentor` (decode, validate) → `GpuGate` → backend →
`Segmentor` (clean-up, encode). Only the backend call holds the model's lock.

Adding a model: implement the methods of `backends/base.py` that the model supports (raise
`NotImplementedError` or leave out the rest) and register the class in `backends/__init__.py`.

## Development

```bash
git clone https://github.com/tannousgeagea/perceptra-seg.git
cd perceptra-seg
pip install torch torchvision          # or the CPU wheels: --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,server]"
pre-commit install

pytest                 # weight-free suite: fake backends, no downloads, no GPU
pytest -m weights      # real checkpoints (large downloads; some tests need a CUDA GPU)
ruff check .
mypy perceptra_seg/

# Against a running server: every endpoint on every loaded model
python scripts/smoke_test.py --url http://localhost:29086 --api-key KEY
```

Use the `feat:` commit prefix for changes that warrant a minor version bump (see `.github/workflows/versioning.yml`).

## Roadmap

- [ ] HQ-SAM and MobileSAM backend support
- [ ] ONNX Runtime backend
- [ ] Video segmentation support (SAM 2 temporal)
- [ ] Automatic mask quality filtering
- [ ] Tiling for very large images
- [ ] Image-embedding cache across requests
- [ ] Batch API endpoint
- [ ] WebSocket streaming API
- [ ] Triton Inference Server backend
- [ ] Model quantization (INT8)
- [ ] Multi-GPU support

## License

Apache License 2.0 - see LICENSE file.

This project uses SAM models from Meta, which are also licensed under Apache 2.0.

## Citation

If you use this tool in research, please cite the original SAM papers:

```bibtex
@article{kirillov2023segany,
  title={Segment Anything},
  author={Kirillov, Alexander and Mintun, Eric and Ravi, Nikhila and Mao, Hanzi and Rolland, Chloe and Gustafson, Laura and Xiao, Tete and Whitehead, Spencer and Berg, Alexander C. and Lo, Wan-Yen and Doll{\'a}r, Piotr and Girshick, Ross},
  journal={arXiv:2304.02643},
  year={2023}
}

@article{ravi2024sam2,
  title={SAM 2: Segment Anything in Images and Videos},
  author={Ravi, Nikhila and Gabeur, Valentin and Hu, Yuan-Ting and Hu, Ronghang and Ryali, Chaitanya and Ma, Tengyu and Khedr, Haitham and R{\"a}dle, Roman and Rolland, Chloe and Gustafson, Laura and Mintun, Eric and Pan, Junting and Alwala, Kalyan Vasudev and Carion, Nicolas and Wu, Chao-Yuan and Girshick, Ross and Doll{\'a}r, Piotr and Feichtenhofer, Christoph},
  journal={arXiv:2408.00714},
  year={2024}
}
```

## Contact

- Issues: https://github.com/tannousgeagea/perceptra-seg/issues
- Discussions: https://github.com/tannousgeagea/perceptra-seg/discussions
