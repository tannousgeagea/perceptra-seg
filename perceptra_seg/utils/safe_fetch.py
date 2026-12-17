"""
Fetching a URL that a caller of the service supplied.

A service that fetches whatever address it is handed can be pointed at the
machine it runs on, at the network behind it, or at a cloud metadata
address. This module is the one place such a fetch may happen:

- http and https only, no user:password in the address;
- the host name is resolved here, EVERY address it resolves to must be a
  public one, and the connection is made to the address that was checked
  (a name whose answer changes afterwards changes nothing);
- an IPv6 address that carries an IPv4 one (IPv4-mapped, 6to4, Teredo,
  NAT64, IPv4-compatible) is judged by the IPv4 address inside it;
- redirects are not followed;
- the body is read up to a limit and within a total time.

`allowed_hosts` are the operator's exceptions ("minio:9000", "10.1.2.3"):
internal services the operator, not the caller, has named.

Errors say what was refused, never what was found at the other end.
Standard library only. The same file is used by perceptra-seg,
perceptra-inference and perceptra-detector; keep them identical.
"""

from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
import time
from typing import Iterable
from urllib.parse import urlsplit

__all__ = ["FetchError", "FetchRefused", "fetch", "is_public", "parse_allowed_hosts"]

_NAT64 = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("64:ff9b:1::/48"))
_IPV4_COMPATIBLE = ipaddress.ip_network("::/96")


class FetchError(Exception):
    """The address was acceptable but nothing usable came back."""


class FetchRefused(FetchError):
    """The address is not one this service fetches from."""


def _embedded_ipv4(address):
    if address.version != 6:
        return None
    if address.ipv4_mapped is not None:
        return address.ipv4_mapped
    if address.sixtofour is not None:
        return address.sixtofour
    if address.teredo is not None:
        return address.teredo[1]
    if any(address in network for network in _NAT64) or (
        address in _IPV4_COMPATIBLE and int(address) > 1
    ):
        return ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
    return None


def is_public(address) -> bool:
    """A globally routable unicast address."""
    if isinstance(address, str):
        address = ipaddress.ip_address(address.split("%")[0])
    embedded = _embedded_ipv4(address)
    if embedded is not None:
        address = embedded
    return address.is_global and not address.is_multicast


def parse_allowed_hosts(entries: Iterable[str] | str | None) -> frozenset:
    """["minio:9000", "10.1.2.3"] or "minio:9000,10.1.2.3" -> {("minio", 9000), ("10.1.2.3", None)}."""
    if entries is None:
        return frozenset()
    if isinstance(entries, str):
        entries = entries.split(",")
    found = set()
    for entry in entries:
        entry = entry.strip().lower()
        if not entry:
            continue
        host, port = entry, None
        if entry.startswith("["):  # [v6]:port
            host, _, rest = entry[1:].partition("]")
            port = int(rest[1:]) if rest.startswith(":") else None
        elif entry.count(":") == 1:
            host, _, port_text = entry.partition(":")
            port = int(port_text)
        found.add((host.rstrip("."), port))
    return frozenset(found)


def _resolve(host: str, port: int, allowed: frozenset) -> list:
    """The addresses to connect to, all checked; FetchRefused otherwise."""
    listed = (host, port) in allowed or (host, None) in allowed
    try:
        addresses = [ipaddress.ip_address(host.split("%")[0])]
    except ValueError:
        labels = host.split(".")
        # the forms some resolvers read as numbers: 2130706433, 0x7f.0.0.1, 0177.1
        if all(label and (label.isdigit() or label.startswith("0x")) for label in labels):
            raise FetchRefused("The address is not acceptable.") from None
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except (socket.gaierror, UnicodeError, OSError):
            raise FetchError("The host name could not be resolved.") from None
        addresses = [ipaddress.ip_address(info[4][0].split("%")[0]) for info in infos]
    addresses = list(dict.fromkeys(addresses))
    if not addresses:
        raise FetchError("The host name could not be resolved.")
    if not listed and not all(is_public(address) for address in addresses):
        raise FetchRefused("Only public addresses can be fetched from.")
    return [str(address) for address in addresses]


class _Pinned(http.client.HTTPConnection):
    """Connects to the addresses that were checked, not to whatever the name says now."""

    def __init__(self, host, port, addresses, timeout, tls):
        super().__init__(host, port, timeout=timeout)
        self._addresses, self._tls = addresses, tls

    def connect(self):
        last = None
        for address in self._addresses:
            try:
                sock = socket.create_connection((address, self.port), timeout=self.timeout)
            except OSError as error:
                last = error
                continue
            if self._tls:
                sock = ssl.create_default_context().wrap_socket(sock, server_hostname=self.host)
            self.sock = sock
            return
        raise last or OSError("no address")


def fetch(
    url: str,
    *,
    max_bytes: int,
    timeout: float = 10.0,
    allowed_hosts: Iterable[str] | str | frozenset | None = None,
    content_type_prefix: str | None = None,
) -> bytes:
    """
    The body at `url`, at most `max_bytes` long, read within `timeout` seconds.

    Raises FetchRefused when the address is not acceptable and FetchError
    when the fetch failed; neither message contains the response.
    """
    allowed = allowed_hosts if isinstance(allowed_hosts, frozenset) else parse_allowed_hosts(allowed_hosts)
    if not isinstance(url, str) or len(url) > 8192 or any(ord(c) < 0x21 or ord(c) == 0x7F for c in url):
        raise FetchRefused("The address is not acceptable.")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise FetchRefused("The address is not acceptable.") from None
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise FetchRefused("Only http and https addresses can be fetched from.")
    if parts.username is not None or parts.password is not None or not parts.hostname:
        raise FetchRefused("The address is not acceptable.")
    host = parts.hostname.lower().rstrip(".")
    port = port or (443 if scheme == "https" else 80)

    addresses = _resolve(host, port, allowed)
    deadline = time.monotonic() + timeout
    connection = _Pinned(host, port, addresses, timeout, tls=scheme == "https")
    try:
        target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        default_port = port == (443 if scheme == "https" else 80)
        host_header = f"[{host}]" if ":" in host else host
        connection.request(
            "GET",
            target,
            headers={
                "Host": host_header if default_port else f"{host_header}:{port}",
                "Accept-Encoding": "identity",
                "User-Agent": "perceptra-fetch",
                "Connection": "close",
            },
        )
        response = connection.getresponse()
        if 300 <= response.status < 400:
            raise FetchRefused("The address redirects elsewhere; redirects are not followed.")
        if response.status != 200:
            raise FetchError(f"The server answered {response.status}.")
        if content_type_prefix and not (response.getheader("Content-Type") or "").lower().startswith(
            content_type_prefix
        ):
            raise FetchError("The address does not serve the expected kind of file.")
        declared = response.getheader("Content-Length")
        if declared and declared.isdigit() and int(declared) > max_bytes:
            raise FetchError("The file is larger than this service accepts.")
        chunks, size = [], 0
        while True:
            if time.monotonic() > deadline:
                raise FetchError("The download took too long.")
            chunk = response.read(64 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise FetchError("The file is larger than this service accepts.")
            chunks.append(chunk)
        return b"".join(chunks)
    except FetchError:
        raise
    except ssl.SSLError:
        raise FetchError("The server's certificate could not be verified.") from None
    except (OSError, http.client.HTTPException):
        raise FetchError("The address could not be fetched.") from None
    finally:
        connection.close()
