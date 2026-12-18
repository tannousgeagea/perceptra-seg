"""The Segmentor's own logic over fake backends (no model weights needed)."""

import logging

import numpy as np
import pytest

import perceptra_seg.backends as backends
import perceptra_seg.core as core
from perceptra_seg import Segmentor, SegmentorConfig
from perceptra_seg.backends import BACKENDS, BackendSpec, create_backend
from perceptra_seg.exceptions import (
    BackendError,
    ImageLoadError,
    InvalidPromptError,
    ModelLoadError,
    UnsupportedOperationError,
)
from tests.fakes import FakeConceptBackend, FakeGeometricBackend, make_segmentor


@pytest.fixture
def image() -> np.ndarray:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = 255
    return img


@pytest.fixture
def fake_backend(monkeypatch: pytest.MonkeyPatch) -> FakeGeometricBackend:
    """Makes ``Segmentor(...)`` load a fake instead of real weights."""
    backend = FakeGeometricBackend()
    monkeypatch.setattr(core, "create_backend", lambda config: backend)
    return backend


class TestConstruction:
    def test_shortcut_kwargs(self, fake_backend) -> None:
        seg = Segmentor(model="sam_v2", backend="torch", device="cpu", precision="fp16", encoder_variant="vit_b")
        assert seg.config.model.name == "sam_v2"
        assert seg.config.model.encoder_variant == "vit_b"
        assert seg.config.runtime.device == "cpu"
        assert seg.config.runtime.precision == "fp16"
        assert seg.backend is fake_backend

    def test_dotted_and_bare_kwargs(self, fake_backend) -> None:
        seg = Segmentor(**{"model.name": "sam_v1", "outputs.min_area_ratio": 0.5}, closing_kernel_size=9)
        assert seg.config.model.name == "sam_v1"
        assert seg.config.outputs.min_area_ratio == 0.5
        assert seg.config.postprocess.closing_kernel_size == 9

    def test_kwargs_override_config(self, fake_backend) -> None:
        config = SegmentorConfig()
        config.model.name = "sam_v1"
        seg = Segmentor(config=config, model="sam_v2", device="cpu")
        assert seg.config is config
        assert seg.config.model.name == "sam_v2"

    def test_unknown_kwargs_are_reported_not_fatal(self, fake_backend, caplog, monkeypatch) -> None:
        # The server's logging setup (other tests) stops propagation to the root logger caplog listens on.
        monkeypatch.setattr(logging.getLogger("perceptra_seg"), "propagate", True)
        with caplog.at_level(logging.WARNING, logger="perceptra_seg.core"):
            Segmentor(no_such_setting=1, **{"nosection.field": 2})
        assert "no_such_setting" in caplog.text

    def test_context_manager_closes(self, fake_backend) -> None:
        with Segmentor() as seg:
            assert seg.backend is not None
        assert seg.backend is None

    def test_warmup_runs_a_box_prompt(self, fake_backend) -> None:
        Segmentor().warmup(image_size=(256, 256))
        assert fake_backend.max_active == 1

    def test_set_backend_reloads(self, fake_backend) -> None:
        seg = Segmentor()
        seg.set_backend("torch")
        assert seg.backend is fake_backend


class TestBackendRegistry:
    def test_every_model_has_a_backend(self) -> None:
        assert set(BACKENDS) == {"torch_sam_v1", "torch_sam_v2", "torch_sam_v3"}

    def test_unknown_backend_is_a_load_error(self) -> None:
        config = SegmentorConfig()
        config.runtime.backend = "onnx"  # type: ignore[assignment]
        with pytest.raises(ModelLoadError, match="Unknown backend: onnx_sam_v1"):
            create_backend(config)

    def test_missing_model_package_gives_install_hint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        spec = BackendSpec("perceptra_seg.backends.torch_sam_v1", "TorchSAMv1Backend", "no_such_pkg", "git+https://x")
        monkeypatch.setitem(backends.BACKENDS, "torch_sam_v1", spec)
        with pytest.raises(ModelLoadError, match='pip install "git\\+https://x"'):
            Segmentor(model="sam_v1")


class TestGeometricPrompts:
    def test_box_fills_requested_formats(self, image: np.ndarray) -> None:
        result = make_segmentor().segment_from_box(
            image, (20, 20, 80, 80), output_formats=["numpy", "rle", "polygons", "png"]
        )
        assert result.mask.shape == (100, 100) and result.area == 3600
        assert result.bbox == (20, 20, 79, 79)
        assert result.rle["size"] == [100, 100]
        assert result.polygons and result.png_bytes.startswith(b"\x89PNG")
        assert result.model_info == {"name": "sam_v3", "backend": "torch", "device": "cpu"}
        assert result.request_id

    def test_default_formats_come_from_config(self, image: np.ndarray) -> None:
        result = make_segmentor().segment_from_box(image, (20, 20, 80, 80))
        assert result.rle is not None and result.mask is None and result.polygons is None

    @pytest.mark.parametrize("box", [(0, 0, 500, 500), (-1, 0, 10, 10), (30, 30, 30, 40)])
    def test_invalid_box(self, image: np.ndarray, box) -> None:
        with pytest.raises(InvalidPromptError):
            make_segmentor().segment_from_box(image, box)

    @pytest.mark.parametrize("point", [(500, 5, 1), (5, -1, 1), (5, 5, 2)])
    def test_invalid_point(self, image: np.ndarray, point) -> None:
        with pytest.raises(InvalidPromptError):
            make_segmentor().segment_from_points(image, [point])

    def test_batch_gives_one_result_per_prompt(self, image: np.ndarray) -> None:
        results = make_segmentor().segment_batch(
            image, boxes=[(0, 0, 10, 10), (5, 5, 40, 40)], points=[[(50, 50, 1)], [(70, 70, 1)]]
        )
        assert [r.area for r in results] == [100, 35 * 35, 400, 400]

    def test_small_components_are_removed(self, image: np.ndarray) -> None:
        seg = make_segmentor()
        seg.config.outputs.min_area_ratio = 0.05  # 500 px of a 100x100 image
        assert seg.segment_from_box(image, (0, 0, 10, 10)).area == 0
        assert seg.segment_from_box(image, (0, 0, 10, 10)).bbox is None
        assert seg.segment_from_box(image, (0, 0, 30, 30)).area == 900

    def test_closed_segmentor_raises(self, image: np.ndarray) -> None:
        seg = make_segmentor()
        seg.close()
        with pytest.raises(BackendError, match="not loaded"):
            seg.segment_from_box(image, (20, 20, 80, 80))

    def test_unreadable_image(self) -> None:
        with pytest.raises(ImageLoadError):
            make_segmentor().segment_from_box("/no/such/file.png", (0, 0, 5, 5))


class TestSegmentStrategies:
    BOXES = [(0, 0, 10, 10), (5, 5, 40, 40)]

    def test_largest(self, image: np.ndarray) -> None:
        results = make_segmentor().segment(image, boxes=self.BOXES, points=[(50, 50, 1)])
        assert [r.area for r in results] == [35 * 35]

    def test_all(self, image: np.ndarray) -> None:
        assert len(make_segmentor().segment(image, boxes=self.BOXES, points=[(50, 50, 1)], strategy="all")) == 3

    def test_merge_is_the_union(self, image: np.ndarray) -> None:
        (merged,) = make_segmentor().segment(image, boxes=self.BOXES, strategy="merge", output_formats=["numpy"])
        assert merged.area == 100 + 35 * 35 - 25
        assert merged.score == pytest.approx(0.9)

    def test_merge_needs_numpy(self, image: np.ndarray) -> None:
        with pytest.raises(BackendError, match="numpy"):
            make_segmentor().segment(image, boxes=self.BOXES, strategy="merge")

    def test_concept_prompts_are_included(self, image: np.ndarray) -> None:
        results = make_segmentor().segment(
            image, boxes=[(0, 0, 10, 10)], text="square", exemplar_box=(20, 20, 80, 80), strategy="all"
        )
        assert [r.area for r in results] == [100, 400, 400, 3600]

    def test_needs_a_prompt(self, image: np.ndarray) -> None:
        with pytest.raises(InvalidPromptError):
            make_segmentor().segment(image)


class TestConceptPrompts:
    def test_text_batch_filters_by_score(self, image: np.ndarray) -> None:
        results = make_segmentor().segment_from_text_batch(image, ["a", "b"], min_score=0.5)
        assert {text: [r.score for r in items] for text, items in results.items()} == {"a": [0.95], "b": [0.95]}

    def test_text_batch_merged_drops_duplicates_across_prompts(self, image: np.ndarray) -> None:
        results = make_segmentor().segment_from_text_batch_merged(image, ["a", "b"])
        assert [(r.text_label, r.score) for r in results] == [("a", 0.95), ("a", 0.4)]

    def test_text_batch_merged_keeps_all_above_threshold(self, image: np.ndarray) -> None:
        results = make_segmentor().segment_from_text_batch_merged(image, ["a", "b"], iou_threshold=1.0)
        assert sorted(r.text_label for r in results) == ["a", "a", "b", "b"]

    @pytest.mark.parametrize(
        "call",
        [
            lambda s, img: s.segment_from_text(img, "x"),
            lambda s, img: s.segment_from_text_batch(img, ["x"]),
            lambda s, img: s.segment_from_exemplar_box(img, (20, 20, 80, 80)),
            lambda s, img: s.segment_from_text_and_box(img, "x", (20, 20, 80, 80)),
        ],
    )
    def test_geometric_models_reject_concept_prompts(self, image: np.ndarray, call) -> None:
        with pytest.raises(UnsupportedOperationError, match="require sam_v3"):
            call(make_segmentor("sam_v2"), image)

    def test_auto_segmentation(self, image: np.ndarray) -> None:
        results = make_segmentor("sam_v2").segment_auto(image)
        assert [r.score for r in results] == [0.9, 0.8]
        with pytest.raises(UnsupportedOperationError):
            make_segmentor("sam_v3", backend=FakeConceptBackend()).segment_auto(image)
