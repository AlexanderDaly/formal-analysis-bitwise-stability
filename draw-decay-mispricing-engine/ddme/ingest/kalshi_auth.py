"""Kalshi API-key request signing (RSA-PSS over timestamp+method+path).

Kalshi authenticates each REST/WS request with three headers:
  KALSHI-ACCESS-KEY        the API key id (uuid)
  KALSHI-ACCESS-TIMESTAMP  unix time in milliseconds, as a string
  KALSHI-ACCESS-SIGNATURE  base64( RSA-PSS-SHA256( timestamp + method + path ) )

The signed message is the concatenation of the millisecond timestamp string, the
upper-case HTTP method, and the request path (no host, no query string). For the
WebSocket the method is "GET" and the path is the ws route.

Requires `cryptography`. This module is pure (no network) and fully testable:
generate a throwaway RSA key, sign, verify.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey


def load_private_key(pem_path: str | Path, password: bytes | None = None) -> RSAPrivateKey:
    data = Path(pem_path).read_bytes()
    key = serialization.load_pem_private_key(data, password=password)
    if not isinstance(key, RSAPrivateKey):
        raise TypeError("Kalshi API key must be an RSA private key")
    return key


def sign_message(private_key: RSAPrivateKey, message: str) -> str:
    """RSA-PSS(SHA-256, salt=digest length) signature, base64-encoded."""
    sig = private_key.sign(
        message.encode("utf-8"),
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )
    return base64.b64encode(sig).decode("ascii")


@dataclass
class KalshiSigner:
    """Builds signed auth headers for REST and WS requests."""

    key_id: str
    private_key: RSAPrivateKey

    @classmethod
    def from_file(cls, key_id: str, pem_path: str | Path, password: bytes | None = None):
        return cls(key_id=key_id, private_key=load_private_key(pem_path, password))

    def headers(self, method: str, path: str, ts_ms: int | None = None) -> dict[str, str]:
        ts = str(ts_ms if ts_ms is not None else int(time.time() * 1000))
        message = ts + method.upper() + path
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": sign_message(self.private_key, message),
        }


def verify_signature(public_key, message: str, signature_b64: str) -> bool:
    """Verify a signature (used in tests; raises on mismatch -> caught here)."""
    from cryptography.exceptions import InvalidSignature

    try:
        public_key.verify(
            base64.b64decode(signature_b64),
            message.encode("utf-8"),
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
        return True
    except InvalidSignature:
        return False
