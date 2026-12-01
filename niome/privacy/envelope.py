"""Sealed model envelopes (binary v2) and hardened download.

The miner encrypts the .dvw once with ChaCha20-Poly1305 under a random content key and wraps that key
for every validator (ephemeral X25519 -> HKDF-SHA256 -> ChaCha20-Poly1305). The associated data binds
the envelope to (hotkey, epoch, model hash), so it cannot be replayed under another hotkey or epoch,
and a validator that is not a recipient learns nothing. The plaintext is chunked (1 MiB, STREAM
construction: nonce = prefix || counter, last-chunk flag in the AAD), so a 100 MB model decrypts to a
private 0600 file without ever holding two copies in memory.

Layout::

    b"SVE2" | u32 header length | header JSON | chunk_0 | chunk_1 | ...
    header = {"v": 2, "hotkey", "epoch", "model", "prefix": hex8, "chunk": 1048576, "size": plaintext bytes,
              "recipients": {validator_ss58: {"epk": hex, "nonce": hex, "key": hex}}}
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import socket
import stat
import struct
import time
from dataclasses import dataclass
from typing import BinaryIO, Optional

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from ..config import KEY_PREFIX, MAX_COMMIT_BYTES

ENVELOPE_VERSION = 2
MAGIC = b"SVE2"
CHUNK = 1 << 20
TAG = 16
MAX_PLAINTEXT = 128 * 1024 * 1024
MAX_HEADER = 256 * 1024
MAX_RECIPIENTS = 256
MAX_ENVELOPE_BYTES = MAX_HEADER + MAX_PLAINTEXT + (MAX_PLAINTEXT // CHUNK + 2) * TAG + 8
INFO = b"niome/envelope/v2"


class EnvelopeError(ValueError):
    pass


def _aad(hotkey: str, epoch: int, model: str, extra: str = "") -> bytes:
    return json.dumps([INFO.decode(), hotkey, int(epoch), model, extra], separators=(",", ":")).encode()


def _raw_pub(pk: X25519PublicKey) -> bytes:
    return pk.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _kek(shared: bytes, epk: bytes, rpk: bytes) -> bytes:
    return HKDF(hashes.SHA256(), 32, salt=epk + rpk, info=INFO).derive(shared)


def _nonce(prefix: bytes, i: int) -> bytes:
    return prefix + struct.pack(">I", i)


# ---------------------------------------------------------------- validator keys

@dataclass
class ValidatorKey:
    sk: X25519PrivateKey

    @property
    def public(self) -> bytes:
        return _raw_pub(self.sk.public_key())

    def advert(self) -> str:
        return encode_key_ad(self.public)

    @classmethod
    def generate(cls) -> "ValidatorKey":
        return cls(X25519PrivateKey.generate())

    @classmethod
    def load_or_create(cls, path: str) -> "ValidatorKey":
        if os.path.exists(path):
            mode = stat.S_IMODE(os.stat(path).st_mode)
            if mode & 0o077:
                raise EnvelopeError(f"{path} must not be group/world readable (mode {oct(mode)})")
            with open(path) as fh:
                raw = bytes.fromhex(fh.read().strip())
            return cls(X25519PrivateKey.from_private_bytes(raw))
        k = cls.generate()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(k.sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                        serialization.NoEncryption()).hex() + "\n")
        return k


def encode_key_ad(pub: bytes) -> str:
    if len(pub) != 32:
        raise EnvelopeError("x25519 public key must be 32 bytes")
    return f"{KEY_PREFIX}|x25519|{pub.hex()}"


def decode_key_ad(s) -> bytes:
    if not isinstance(s, str) or len(s) > MAX_COMMIT_BYTES:
        raise EnvelopeError("bad key advert")
    p = s.strip().split("|")
    if len(p) != 3 or p[0] != KEY_PREFIX or p[1] != "x25519" or len(p[2]) != 64:
        raise EnvelopeError("bad key advert")
    try:
        return bytes.fromhex(p[2])
    except ValueError as e:
        raise EnvelopeError("bad key advert hex") from e


# ---------------------------------------------------------------- seal / open

def seal(bundle: bytes, hotkey: str, epoch: int, model: str, recipients: dict[str, bytes]) -> bytes:
    """recipients: validator hotkey -> raw X25519 public key. ``model`` is the committed model hash."""
    if not recipients:
        raise EnvelopeError("no recipients")
    if len(recipients) > MAX_RECIPIENTS:
        raise EnvelopeError("too many recipients")
    if len(bundle) > MAX_PLAINTEXT:
        raise EnvelopeError("bundle too large")
    cek = ChaCha20Poly1305.generate_key()
    prefix = os.urandom(8)
    rec = {}
    for vk, pub in sorted(recipients.items()):
        rpk = X25519PublicKey.from_public_bytes(pub)
        esk = X25519PrivateKey.generate()
        epk = _raw_pub(esk.public_key())
        kek = _kek(esk.exchange(rpk), epk, pub)
        n2 = os.urandom(12)
        rec[vk] = {"epk": epk.hex(), "nonce": n2.hex(),
                   "key": ChaCha20Poly1305(kek).encrypt(n2, cek, _aad(hotkey, epoch, model, vk)).hex()}
    hdr = json.dumps({"v": ENVELOPE_VERSION, "hotkey": hotkey, "epoch": int(epoch), "model": model,
                      "prefix": prefix.hex(), "chunk": CHUNK, "size": len(bundle), "recipients": rec},
                     sort_keys=True, separators=(",", ":")).encode()
    aead = ChaCha20Poly1305(cek)
    n = max(1, -(-len(bundle) // CHUNK))
    out = [MAGIC, struct.pack(">I", len(hdr)), hdr]
    for i in range(n):
        last = "last" if i == n - 1 else "more"
        out.append(aead.encrypt(_nonce(prefix, i), bundle[i * CHUNK:(i + 1) * CHUNK],
                                _aad(hotkey, epoch, model, f"{i}:{last}:{len(bundle)}")))
    return b"".join(out)


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    b = fh.read(n)
    if len(b) != n:
        raise EnvelopeError("truncated envelope")
    return b


def open_envelope_file(src: str, dst: str, key: ValidatorKey, me: str, hotkey: str, epoch: int,
                       model: str) -> int:
    """Decrypt envelope file ``src`` as validator ``me`` into ``dst`` (mode 0600). Every binding field
    must equal the chain commitment. Returns plaintext size."""
    try:
        return _open(src, dst, key, me, hotkey, epoch, model)
    except EnvelopeError:
        _unlink(dst)
        raise
    except Exception as e:  # noqa: BLE001  (InvalidTag, bad JSON, bad hex, wrong key length, ...)
        _unlink(dst)
        raise EnvelopeError(f"decryption failed ({type(e).__name__})") from None


def _unlink(p):
    try:
        os.remove(p)
    except OSError:
        pass


def _open(src, dst, key, me, hotkey, epoch, model) -> int:
    if os.path.getsize(src) > MAX_ENVELOPE_BYTES:
        raise EnvelopeError("envelope too large")
    with open(src, "rb") as fh:
        if fh.read(4) != MAGIC:
            raise EnvelopeError("not a v2 envelope")
        (hl,) = struct.unpack(">I", _read_exact(fh, 4))
        if hl > MAX_HEADER:
            raise EnvelopeError("envelope header too large")
        env = json.loads(_read_exact(fh, hl))
        if not isinstance(env, dict) or env.get("v") != ENVELOPE_VERSION:
            raise EnvelopeError("unsupported envelope version")
        if (env.get("hotkey"), env.get("epoch"), env.get("model")) != (hotkey, epoch, model):
            raise EnvelopeError("envelope binding does not match the commitment")
        size, chunk = env.get("size"), env.get("chunk")
        if type(size) is not int or not 0 < size <= MAX_PLAINTEXT or chunk != CHUNK:
            raise EnvelopeError("bad envelope size fields")
        rs = env.get("recipients")
        r = rs.get(me) if isinstance(rs, dict) else None
        if not isinstance(r, dict):
            raise EnvelopeError("not a recipient")
        epk = bytes.fromhex(r["epk"])
        kek = _kek(key.sk.exchange(X25519PublicKey.from_public_bytes(epk)), epk, key.public)
        cek = ChaCha20Poly1305(kek).decrypt(bytes.fromhex(r["nonce"]), bytes.fromhex(r["key"]),
                                            _aad(hotkey, epoch, model, me))
        aead, prefix = ChaCha20Poly1305(cek), bytes.fromhex(env["prefix"])
        if len(prefix) != 8:
            raise EnvelopeError("bad nonce prefix")
        n = -(-size // CHUNK)
        _unlink(dst)
        fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as out:
            for i in range(n):
                plen = min(CHUNK, size - i * CHUNK)
                last = "last" if i == n - 1 else "more"
                out.write(aead.decrypt(_nonce(prefix, i), _read_exact(fh, plen + TAG),
                                       _aad(hotkey, epoch, model, f"{i}:{last}:{size}")))
        if fh.read(1):
            raise EnvelopeError("trailing bytes after the last chunk")
    return size


def open_envelope(blob: bytes, key: ValidatorKey, me: str, hotkey: str, epoch: int, model: str) -> bytes:
    """In-memory convenience wrapper (tests, miner self-check)."""
    import tempfile
    d = tempfile.mkdtemp(prefix="svs_env_")
    try:
        src, dst = os.path.join(d, "e"), os.path.join(d, "p")
        with open(src, "wb") as fh:
            fh.write(blob)
        open_envelope_file(src, dst, key, me, hotkey, epoch, model)
        with open(dst, "rb") as fh:
            return fh.read()
    finally:
        for f in os.listdir(d):
            _unlink(os.path.join(d, f))
        os.rmdir(d)


# ---------------------------------------------------------------- transport

NAT64 = ipaddress.ip_network("64:ff9b::/96")
NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
SIX_TO_FOUR = ipaddress.ip_network("2002::/16")


def ip_allowed(ip: str) -> bool:
    a = ipaddress.ip_address(ip.split("%")[0])
    if isinstance(a, ipaddress.IPv6Address):
        if a.ipv4_mapped is not None:
            a = a.ipv4_mapped
        elif a in NAT64 or a in NAT64_LOCAL or a in SIX_TO_FOUR or a.teredo is not None:
            return False
    return bool(a.is_global) and not a.is_multicast


def _resolve(host: str, port: int, allow_private: bool, timeout: float) -> str:
    """Resolve once (bounded), require every address to be public, return the one to pin."""
    import concurrent.futures as cf
    if not host:
        raise EnvelopeError("URL has no host")
    ex = cf.ThreadPoolExecutor(1)
    try:
        infos = ex.submit(socket.getaddrinfo, host, port, 0, socket.SOCK_STREAM).result(timeout=timeout)
    except cf.TimeoutError:
        raise EnvelopeError(f"DNS timeout for {host}") from None
    except OSError as e:
        raise EnvelopeError(f"cannot resolve {host}") from e
    finally:
        ex.shutdown(wait=False)
    ips = [i[4][0] for i in infos]
    if not ips:
        raise EnvelopeError(f"cannot resolve {host}")
    if not allow_private and not all(ip_allowed(ip) for ip in ips):
        raise EnvelopeError(f"{host} resolves to a non-public address")
    return ips[0]


def fetch_to_file(url: str, dst: str, max_bytes: int = MAX_ENVELOPE_BYTES, allow_file: bool = False,
                  timeout: float = 120, allow_private: bool = False, max_redirects: int = 5) -> str:
    """Download to ``dst``: http(s) only (file:// in dev), up to ``max_redirects`` redirects (each hop re-resolved and
    vetted strictly; no HTTPS downgrade), DNS resolved once per hop and the connection pinned to that
    vetted address (no rebinding), size cap while streaming, and a hard
    overall deadline enforced on every socket read (a slow drip cannot outlive it)."""
    import http.client
    import ssl
    import urllib.parse
    if url.startswith("file://"):
        if not allow_file:
            raise EnvelopeError("file:// URLs are only allowed in dev mode")
        path = url[len("file://"):]
        try:
            if os.path.getsize(path) > max_bytes:
                raise EnvelopeError("download too large")
            n = 0
            with open(path, "rb") as fh, open(dst, "wb") as out:
                while True:
                    b = fh.read(CHUNK)
                    if not b:
                        break
                    n += len(b)
                    if n > max_bytes:
                        raise EnvelopeError("download too large")
                    out.write(b)
        except EnvelopeError:
            _unlink(dst)
            raise
        except OSError as e:
            raise EnvelopeError("file unreadable") from e
        return dst
    deadline = time.monotonic() + timeout

    def left():
        r = deadline - time.monotonic()
        if r <= 0:
            raise EnvelopeError("download exceeded the deadline")
        return min(r, 30.0)

    per_recv = max(0.5, min(10.0, timeout / 4))
    def parse_url(value):
        try:
            u = urllib.parse.urlsplit(value)
            if u.scheme not in ("https", "http"):
                raise EnvelopeError("URL must use HTTP or HTTPS")
            if u.username or u.password:
                raise EnvelopeError("URL credentials are not allowed")

            host = u.hostname or ""
            if not host:
                raise EnvelopeError("missing hostname")
            port = u.port or (443 if u.scheme == "https" else 80)
            if not (1 <= port <= 65535):
                raise EnvelopeError("bad port")

            return u, host, port
        except ValueError:
            raise EnvelopeError("invalid URL or port") from None
    redirects = 0

    try:
        while True:
            left()
            u, host, port = parse_url(url)

            # Resolve and validate EVERY destination.
            # _resolve must reject private/loopback/link-local
            # addresses unless allow_private=True.
            # allow_private (dev/tests) only ever applies to the URL the miner committed: a redirect
            # hop is always vetted strictly, so it can never reach loopback/private/metadata addresses.
            try:
                ip = _resolve(host, port, allow_private and redirects == 0, left())
            except EnvelopeError as e:
                if redirects:
                    raise EnvelopeError(f"redirect target rejected: {e}") from None
                raise

            # Connect directly to the vetted IP.
            sock = socket.create_connection((ip, port), timeout=min(left(), per_recv))
            conn = None
            try:
                sock.settimeout(min(left(), per_recv))
                if u.scheme == "https":
                    context = ssl.create_default_context()
                    sock = context.wrap_socket(sock, server_hostname=host)
                conn = http.client.HTTPConnection(host, port, timeout=per_recv)
                conn.sock = sock
                path = u.path or "/"
                if u.query:
                    path += "?" + u.query

                # No Authorization or Cookie headers are forwarded.
                headers = {"Host": u.netloc, "User-Agent": "niome-validator", "Accept-Encoding": "identity", "Connection": "close"}
                conn.request("GET", path, headers=headers)
                sock.settimeout(min(left(), per_recv))
                r = conn.getresponse()

                if r.status in (301, 302, 303, 307, 308):
                    location = r.getheader("Location")
                    if not location:
                        raise EnvelopeError("redirect without Location header")
                    if redirects >= max_redirects:
                        raise EnvelopeError("too many redirects")

                    # Resolve relative redirects.
                    next_url = urllib.parse.urljoin(url, location)
                    next_u, next_host, next_port = parse_url(next_url)

                    # Prevent HTTPS downgrade.
                    if u.scheme == "https" and next_u.scheme != "https":
                        raise EnvelopeError("HTTPS downgrade redirect rejected")

                    redirects += 1
                    r.close()
                    url = next_url
                    continue

                if r.status != 200:
                    raise EnvelopeError(f"HTTP {r.status}")
                cl = r.getheader("Content-Length")
                if cl and cl.isascii() and cl.isdigit() and int(cl) > max_bytes:
                    raise EnvelopeError("download too large")

                n = 0
                with open(dst, "wb") as out:
                    while True:
                        # each read is bounded by the socket's per_recv timeout (set before the request);
                        # don't touch `sock` here: with "Connection: close" http.client has already
                        # closed it (the response keeps its own file object), so settimeout -> EBADF.
                        left()
                        b = r.read1(1 << 16)
                        if not b:
                            break
                        n += len(b)
                        if n > max_bytes:
                            raise EnvelopeError("download too large")
                        out.write(b)
                return dst

            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
                try:
                    sock.close()
                except OSError:
                    pass

    except EnvelopeError:
        _unlink(dst)
        raise
    except Exception as e:
        _unlink(dst)
        raise EnvelopeError(f"fetch failed: {type(e).__name__} {e}") from None


RETRYABLE = ("fetch failed", "deadline", "DNS timeout", "HTTP 5", "HTTP 429")


def fetch_retry(url: str, dst: str, retries: int = 3, backoff: float = 2.0, **kw) -> str:
    """fetch_to_file with retries on transient errors (network, 5xx, 429, deadline)."""
    last: Optional[EnvelopeError] = None
    for i in range(max(1, retries)):
        try:
            return fetch_to_file(url, dst, **kw)
        except EnvelopeError as e:
            last = e
            if not any(s in str(e) for s in RETRYABLE):
                raise
            time.sleep(backoff * (2 ** i))
    raise last


def fetch(url: str, max_bytes: int = MAX_ENVELOPE_BYTES, allow_file: bool = False, timeout: float = 120,
          allow_private: bool = False) -> bytes:
    import tempfile
    fd, p = tempfile.mkstemp(prefix="svs_dl_")
    os.close(fd)
    try:
        fetch_to_file(url, p, max_bytes, allow_file, timeout, allow_private)
        with open(p, "rb") as fh:
            return fh.read()
    finally:
        _unlink(p)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()
