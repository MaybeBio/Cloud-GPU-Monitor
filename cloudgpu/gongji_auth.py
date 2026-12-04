"""共绩 RSA-SHA256 签名，纯标准库实现。"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Optional

from cloudgpu.errors import AuthRequiredError

try:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding

    _HAS_CRYPTOGRAPHY = True
except ImportError:
    _HAS_CRYPTOGRAPHY = False


def _pem_decode(pem_text: str) -> bytes:
    lines = [
        line
        for line in pem_text.strip().splitlines()
        if line and not line.startswith("-----")
    ]
    return base64.b64decode("".join(lines))


def _read_tlv(data: bytes, offset: int):
    tag = data[offset]
    first = data[offset + 1]
    if first & 0x80 == 0:
        length = first
        pos = offset + 2
    else:
        num_bytes = first & 0x7F
        length = int.from_bytes(
            data[offset + 2 : offset + 2 + num_bytes], "big"
        )
        pos = offset + 2 + num_bytes
    return tag, data[pos : pos + length], pos + length


def _pkcs1_sequence(der: bytes) -> Optional[bytes]:
    oid_marker = bytes.fromhex("06092A864886F70D010101")
    idx = der.find(oid_marker)
    if idx >= 0:
        rest = der[idx + len(oid_marker) :]
        if rest[:2] == b"\x05\x00":
            rest = rest[2:]
        if rest[0:1] == b"\x04":
            _, pkcs1_der, _ = _read_tlv(rest, 0)
            if pkcs1_der[0:1] == b"\x30":
                _, value, _ = _read_tlv(pkcs1_der, 0)
                return value
    if der[0:1] == b"\x30":
        _, value, _ = _read_tlv(der, 0)
        return value
    return None


def _parse_private_der(der: bytes):
    seq = _pkcs1_sequence(der)
    if seq is None:
        raise ValueError("无法解析私钥 DER 结构")
    pos = 0
    _, _version, pos = _read_tlv(seq, pos)
    _, n_bytes, pos = _read_tlv(seq, pos)
    _, e_bytes, pos = _read_tlv(seq, pos)
    _, d_bytes, pos = _read_tlv(seq, pos)
    return (
        int.from_bytes(n_bytes, "big"),
        int.from_bytes(e_bytes, "big"),
        int.from_bytes(d_bytes, "big"),
    )


class _PureRSAPrivateKey:
    def __init__(self, n: int, e: int, d: int) -> None:
        self.n = n
        self.e = e
        self.d = d
        self.key_size_bytes = (n.bit_length() + 7) // 8

    def sign(self, data: bytes, padding_obj, hash_obj) -> bytes:
        digest = hashlib.sha256(data).digest()
        digest_info = (
            bytes.fromhex("3031300d060960864801650304020105000420")
            + digest
        )
        ps_len = self.key_size_bytes - len(digest_info) - 3
        if ps_len < 8:
            raise ValueError("RSA 密钥过短")
        em = b"\x00\x01" + b"\xff" * ps_len + b"\x00" + digest_info
        signature = pow(
            int.from_bytes(em, "big"), self.d, self.n
        )
        return signature.to_bytes(self.key_size_bytes, "big")


def load_private_key(path) -> object:
    path = Path(path).expanduser()
    try:
        key_data = path.read_bytes()
    except OSError as exc:
        raise AuthRequiredError(
            f"读取共绩私钥失败: {path}: {exc}"
        ) from None
    if _HAS_CRYPTOGRAPHY:
        try:
            return serialization.load_pem_private_key(
                key_data, password=None
            )
        except Exception as exc:
            raise AuthRequiredError(
                f"解析共绩私钥失败: {path}: {exc}"
            ) from None
    try:
        pem_text = key_data.decode("utf-8")
        der = _pem_decode(pem_text)
        n, e, d = _parse_private_der(der)
        return _PureRSAPrivateKey(n, e, d)
    except Exception as exc:
        raise AuthRequiredError(
            f"解析共绩私钥失败: {path}: {exc}"
        ) from None


def sign_request(
    path: str,
    version: str,
    timestamp: int,
    token: str,
    body: str,
    private_key,
) -> str:
    sign_str = (
        f"{path}\n{version}\n{timestamp}\n{token}\n{body}"
    )
    if _HAS_CRYPTOGRAPHY and not isinstance(
        private_key, _PureRSAPrivateKey
    ):
        signature = private_key.sign(
            sign_str.encode("utf-8"),
            padding.PKCS1v15(),
            hashes.SHA256(),
        )
    else:
        signature = private_key.sign(
            sign_str.encode("utf-8"), None, None
        )
    return base64.b64encode(signature).decode("utf-8")


def build_headers(
    path: str,
    token: str,
    version: str,
    timestamp: int,
    body: str = "{}",
    private_key=None,
) -> dict:
    headers = {
        "token": token,
        "timestamp": str(timestamp),
        "version": version,
        "Content-Type": "application/json",
    }
    if private_key is not None:
        headers["sign_str"] = sign_request(
            path=path,
            version=version,
            timestamp=timestamp,
            token=token,
            body=body,
            private_key=private_key,
        )
    return headers
