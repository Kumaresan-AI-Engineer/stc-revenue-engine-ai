"""Which addresses research may read. The vendors do the fetching, so this is an extra layer: a model that is
tricked into asking for an internal address is refused here before any request leaves."""

import ipaddress
import re
import socket
from urllib.parse import urlsplit

_SCHEMES = {"http", "https"}
_LOCAL_SUFFIXES = (".localhost", ".local", ".internal", ".localdomain", ".lan", ".home.arpa")
# Dotted, decimal or hex forms that the resolver would read as an IPv4 address (127.1, 2130706433, 0x7f.1).
_NUMERIC_HOST = re.compile(r"^(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+))*$", re.IGNORECASE)


class UnsafeUrl(ValueError):
    """The address is not a public http(s) page."""


def _blocked(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not ip.is_global or ip.is_multicast


def _host_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    if _NUMERIC_HOST.match(host):
        try:
            return ipaddress.IPv4Address(socket.inet_aton(host))
        except OSError as exc:
            raise UnsafeUrl("That address is not a public web page.") from exc
    return None


def check_public_url(url: str) -> str:
    """The URL when it is a public http(s) address; raises UnsafeUrl otherwise."""
    parts = urlsplit(url.strip())
    if parts.scheme.lower() not in _SCHEMES:
        raise UnsafeUrl("Only http and https pages can be read.")
    if parts.username or parts.password:
        raise UnsafeUrl("An address with a user name or password is not allowed.")
    try:
        host = (parts.hostname or "").rstrip(".").lower()
        parts.port  # noqa: B018 - raises ValueError for a malformed port
    except ValueError as exc:
        raise UnsafeUrl("That address is not valid.") from exc
    if not host:
        raise UnsafeUrl("That address has no host.")
    ip = _host_ip(host)
    if ip is not None:
        if _blocked(ip):
            raise UnsafeUrl("Private and local addresses cannot be read.")
    elif host == "localhost" or host.endswith(_LOCAL_SUFFIXES) or "." not in host:
        raise UnsafeUrl("Private and local addresses cannot be read.")
    return url.strip()


def same_page(url: str) -> str:
    """One form for two spellings of the same page (host case, trailing slash, fragment)."""
    parts = urlsplit(url.strip())
    return f"{parts.scheme.lower()}://{(parts.hostname or '').lower()}{parts.path.rstrip('/')}?{parts.query}"


def domain_of(website: str) -> str:
    """The host of a company website as typed ('www.acme.com/about', 'https://acme.com'), without 'www.'.
    Raises UnsafeUrl when it is not a public address."""
    value = website.strip()
    url = value if "://" in value else f"https://{value}"
    check_public_url(url)
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    return host.removeprefix("www.")
