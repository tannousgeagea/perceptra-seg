"""The one place a caller-supplied URL is fetched (server/safe_fetch.py), and how the service uses it."""

import base64
import io
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from perceptra_seg.config import SegmentorConfig
from perceptra_seg.server import safe_fetch
from perceptra_seg.server.main import create_app
from perceptra_seg.server.safe_fetch import (
    FetchError,
    FetchRefused,
    fetch,
    is_public,
    parse_allowed_hosts,
)
from tests.fakes import make_segmentor


def _png(width: int = 64, height: int = 64) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


class _Origin:
    """A web server on loopback: stands for something inside the network."""

    def __init__(self) -> None:
        origin = self
        self.hits: list[str] = []
        self.png = _png()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                origin.hits.append(self.path)
                if self.path.startswith("/redirect"):
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{origin.port}/image.png")
                    self.end_headers()
                    return
                body = b"x" * 5000 if self.path.startswith("/big") else origin.png
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                if not self.path.startswith("/big"):
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def url(self, path: str = "/image.png") -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def origin():
    server = _Origin()
    yield server
    server.close()


# ── the rule ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1", "10.0.0.5", "172.16.3.4", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0",
        "::1", "fe80::1", "fc00::1", "::ffff:169.254.169.254", "::ffff:10.0.0.1",
        "64:ff9b::a9fe:a9fe", "2002:a9fe:a9fe::1", "::10.0.0.1", "224.0.0.1",
    ],
)
def test_not_public(address: str) -> None:
    assert not is_public(address)


@pytest.mark.parametrize("address", ["1.1.1.1", "8.8.8.8", "2606:4700:4700::1111", "::ffff:8.8.8.8"])
def test_public(address: str) -> None:
    assert is_public(address)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd", "ftp://example.com/a", "gopher://127.0.0.1:6379/_x", "//example.com/a",
        "http://user:pass@example.com/", "http:///nohost", "http://example.com:99999/", "http://exa mple.com/",
        "http://2130706433/", "http://0x7f.0.0.1/", "http://0177.0.0.1/", "http://127.1/",
        "http://127.0.0.1/", "http://localhost/", "http://[::1]/", "http://169.254.169.254/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/", "http://[64:ff9b::a9fe:a9fe]/", "http://10.0.0.1:8080/x",
    ],
)
def test_refused_before_any_connection(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args, **kwargs):
        raise AssertionError("a connection was attempted")

    monkeypatch.setattr(socket, "create_connection", no_connection)
    with pytest.raises(FetchRefused):
        fetch(url, max_bytes=1000)


def test_a_name_must_resolve_to_public_addresses_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """One private address among the answers is enough to refuse (and nothing is connected to)."""

    def answers(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.7", port))]

    monkeypatch.setattr(socket, "getaddrinfo", answers)
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("connected"))
    with pytest.raises(FetchRefused):
        fetch("http://looks-public.example/", max_bytes=1000)


def test_the_connection_goes_to_the_address_that_was_checked(origin: _Origin, monkeypatch: pytest.MonkeyPatch) -> None:
    """The name is resolved once; a second, different answer is never asked for."""
    calls = []

    def answers(host, port, *args, **kwargs):
        calls.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    monkeypatch.setattr(socket, "getaddrinfo", answers)
    data = fetch(f"http://images.internal:{origin.port}/image.png", max_bytes=10_000,
                 allowed_hosts=[f"images.internal:{origin.port}"])
    assert data == origin.png
    # asked for once; the socket is then opened to the address, not to the name
    assert calls == ["images.internal", "127.0.0.1"]


def test_operator_exception_is_that_host_and_port_only(origin: _Origin) -> None:
    assert fetch(origin.url(), max_bytes=10_000, allowed_hosts=[f"127.0.0.1:{origin.port}"]) == origin.png
    with pytest.raises(FetchRefused):
        fetch(origin.url(), max_bytes=10_000, allowed_hosts=[f"127.0.0.1:{origin.port + 1}"])
    with pytest.raises(FetchRefused):
        fetch(origin.url(), max_bytes=10_000, allowed_hosts=["127.0.0.2"])
    assert parse_allowed_hosts("minio:9000, 10.1.2.3,[::1]:80") == {("minio", 9000), ("10.1.2.3", None), ("::1", 80)}


def test_redirects_are_not_followed(origin: _Origin) -> None:
    with pytest.raises(FetchRefused):
        fetch(origin.url("/redirect"), max_bytes=10_000, allowed_hosts=["127.0.0.1"])
    assert origin.hits == ["/redirect"]


def test_size_limit_without_a_declared_length(origin: _Origin) -> None:
    with pytest.raises(FetchError):
        fetch(origin.url("/big"), max_bytes=1000, allowed_hosts=["127.0.0.1"])


def test_errors_do_not_carry_the_response(origin: _Origin) -> None:
    with pytest.raises(FetchError) as error:
        fetch(origin.url(), max_bytes=10, allowed_hosts=["127.0.0.1"])
    assert "PNG" not in str(error.value) and str(origin.port) not in str(error.value)


# ── the service ─────────────────────────────────────────────────────────────


def _client(config: SegmentorConfig) -> TestClient:
    return TestClient(create_app(config, models={"sam_v3": make_segmentor()}))


def test_without_api_keys_the_service_refuses() -> None:
    with _client(SegmentorConfig()) as c:
        payload = {"image": base64.b64encode(_png()).decode(), "box": [1, 1, 5, 5]}
        assert c.post("/v1/segment/box", json=payload).status_code == 503
        assert c.get("/v1/healthz").status_code == 200


def test_anonymous_use_is_an_explicit_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEGMENTOR_SERVER_ALLOW_ANONYMOUS", "true")
    with TestClient(create_app(models={"sam_v3": make_segmentor()})) as c:
        payload = {"image": base64.b64encode(_png()).decode(), "box": [1, 1, 5, 5]}
        assert c.post("/v1/segment/box", json=payload).status_code == 200


ROUTES = [
    ("/v1/segment/box", {"box": [1, 1, 5, 5]}),
    ("/v1/segment/points", {"points": [{"x": 3, "y": 3, "label": 1}]}),
    ("/v1/segment/text", {"text": "thing"}),
    ("/v1/segment/auto", {}),
]


@pytest.mark.parametrize("path,extra", ROUTES)
def test_image_urls_are_not_accepted_by_default(origin: _Origin, path: str, extra: dict) -> None:
    config = SegmentorConfig()
    config.server.api_keys = ["k"]
    with _client(config) as c:
        for url in (origin.url(), "https://example.com/a.png", " HTTP://169.254.169.254/latest/meta-data/"):
            response = c.post(path, json={"image": url, **extra}, headers={"Authorization": "Bearer k"})
            assert response.status_code == 400, (url, response.text)
    assert origin.hits == []


def test_image_urls_when_switched_on(origin: _Origin) -> None:
    config = SegmentorConfig()
    config.server.api_keys = ["k"]
    config.server.allow_image_urls = True
    headers = {"Authorization": "Bearer k"}
    with _client(config) as c:
        for url in (origin.url(), "http://169.254.169.254/latest/meta-data/", "http://localhost:6379/",
                    "http://[::ffff:127.0.0.1]/", "file:///etc/passwd"):
            response = c.post("/v1/segment/box", json={"image": url, "box": [1, 1, 5, 5]}, headers=headers)
            assert response.status_code == 400, (url, response.text)
        assert origin.hits == []

    config.server.image_url_allowed_hosts = [f"127.0.0.1:{origin.port}"]
    with _client(config) as c:
        response = c.post("/v1/segment/box", json={"image": origin.url(), "box": [1, 1, 5, 5]}, headers=headers)
        assert response.status_code == 200, response.text
        response = c.post("/v1/segment/box", json={"image": origin.url("/redirect"), "box": [1, 1, 5, 5]}, headers=headers)
        assert response.status_code == 400


def test_a_file_path_is_never_opened(tmp_path) -> None:
    """A string that is not a URL is base64 or nothing: never a path on the server."""
    secret = tmp_path / "secret.png"
    secret.write_bytes(_png())
    config = SegmentorConfig()
    config.server.allow_anonymous = True
    with _client(config) as c:
        response = c.post("/v1/segment/box", json={"image": str(secret), "box": [1, 1, 5, 5]})
        assert response.status_code == 400


def test_module_is_standard_library_only() -> None:
    source = open(safe_fetch.__file__).read()
    assert "import requests" not in source and "urllib.request" not in source
