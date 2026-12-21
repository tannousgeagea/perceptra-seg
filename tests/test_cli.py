"""The ``perceptra-seg`` command over a fake backend (no model weights needed)."""

import io
import sys

import numpy as np
import pytest
from PIL import Image

import perceptra_seg.core as core
from perceptra_seg import cli
from tests.fakes import FakeGeometricBackend


@pytest.fixture
def image_path(tmp_path) -> str:
    path = tmp_path / "image.png"
    Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(path)
    return str(path)


def _run(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["perceptra-seg", *argv])
    cli.main()


def test_segment_box_writes_the_mask(monkeypatch: pytest.MonkeyPatch, image_path: str, tmp_path, capsys) -> None:
    seen = {}
    monkeypatch.setattr(core, "create_backend", lambda config: seen.setdefault("config", config) and FakeGeometricBackend())
    out = tmp_path / "mask.png"
    _run(monkeypatch, "segment-box", "--image", image_path, "--box", "20", "20", "80", "80",
         "--out", str(out), "--model", "sam_v2", "--device", "cpu")  # fmt: skip

    assert (seen["config"].model.name, seen["config"].runtime.device) == ("sam_v2", "cpu")
    mask = np.array(Image.open(io.BytesIO(out.read_bytes())))
    assert mask.shape == (100, 100) and (mask > 0).sum() == 3600
    assert "Area: 3600 pixels" in capsys.readouterr().out


def test_serve_uses_the_config_file(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    config_file = tmp_path / "config.yaml"
    config_file.write_text("server:\n  host: 127.0.0.1\n  port: 9100\n  api_keys: [from-file]\n")
    monkeypatch.setenv("SEGMENTOR_SERVER_PORT", "9200")  # the environment wins over the file
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    _run(monkeypatch, "serve", "--config", str(config_file))

    ((app, kwargs),) = calls
    assert kwargs == {"host": "127.0.0.1", "port": 9200, "workers": 1}
    assert app.state.config.server.api_keys == ["from-file"]
    # Read the paths from the schema: newer FastAPI keeps included routers as one entry in app.routes.
    assert set(app.openapi()["paths"]) >= {"/v1/healthz", "/v1/segment/box", "/v1/segment"}


def test_no_command_prints_help_and_fails(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        _run(monkeypatch)
    assert exit_info.value.code == 1
    assert "segment-box" in capsys.readouterr().out
