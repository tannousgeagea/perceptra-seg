# Quick start

## Install

```bash
pip install "perceptra-seg[torch]"                                           # SDK
pip install "git+https://github.com/facebookresearch/sam2.git"               # the model code you need
python -m perceptra_seg.quickstart                                           # check the installation
```

[INSTALLATION.md](../INSTALLATION.md) covers every model, the weights and the server extra.

## Segment with a box

```python
from PIL import Image

from perceptra_seg import Segmentor

seg = Segmentor(model="sam_v2", device="cuda")
image = Image.open("photo.jpg")

result = seg.segment_from_box(
    image,
    box=(100, 150, 400, 500),  # x1, y1, x2, y2
    output_formats=["numpy", "png"],
)
Image.fromarray(result.mask * 255).save("mask.png")
print(f"Confidence: {result.score:.2f}, area: {result.area} pixels")
```

## Segment with clicks

```python
result = seg.segment_from_points(
    image,
    points=[
        (250, 300, 1),  # positive point (x, y, 1)
        (260, 310, 1),
        (100, 100, 0),  # negative point (background)
    ],
    output_formats=["polygons", "rle"],
)
for polygon in result.polygons:
    print(f"Polygon with {len(polygon)} points")
```

## Several objects in one image

```python
results = seg.segment(
    "scene.jpg",
    boxes=[(50, 50, 200, 200), (300, 100, 500, 400), (100, 300, 350, 550)],
    strategy="all",  # "largest" keeps the biggest mask, "merge" unions them
    output_formats=["numpy"],
)
for i, result in enumerate(results):
    print(f"Object {i + 1}: area={result.area}, score={result.score:.3f}")

seg.close()
```

## Concepts (sam_v3)

```python
seg = Segmentor(model="sam_v3", device="cuda")
wheels = seg.segment_from_text("truck.jpg", "wheel")                       # every wheel
similar = seg.segment_from_exemplar_box("truck.jpg", (120, 80, 300, 260))  # everything like this object
by_label = seg.segment_from_text_batch("truck.jpg", ["wheel", "window"], min_score=0.5)
```

## Run the server and call it

```bash
pip install "perceptra-seg[server,torch]"
SEGMENTOR_MODEL_NAMES=sam_v2 SEGMENTOR_SERVER_API_KEYS=change-me \
  uvicorn perceptra_seg.server.main:app --port 8080
curl http://localhost:8080/v1/healthz
```

```python
from perceptra_seg import SegmentorClient

with SegmentorClient("http://localhost:8080", api_key="change-me") as client:
    result = client.segment_box("photo.jpg", (100, 150, 400, 500), output_formats=["rle", "png"])
    mask = client.decode_png_mask(result)  # HxW bool array
    print(result["score"], mask.sum())
```

Or without the client:

```bash
curl -X POST http://localhost:8080/v1/segment/box \
  -H "Authorization: Bearer change-me" -H "Content-Type: application/json" \
  -d "{\"image\": \"$(base64 -w0 photo.jpg)\", \"box\": [100, 150, 400, 500], \"output_formats\": [\"polygons\"]}"
```

For Docker Compose deployment see the README; for every setting see [config.md](config.md); for more
complete programs see [examples/](../examples/).
