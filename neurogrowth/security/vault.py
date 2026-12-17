from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


class VaultError(RuntimeError):
    pass


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi(data: bytes, protect: bool) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(data, len(data))
    blob_in = _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    blob_out = _Blob()
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    ok = fn(ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out))
    if not ok:
        raise VaultError("DPAPI operation failed")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


def _has_dpapi() -> bool:
    return sys.platform == "win32"


class SecretVault:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.key_path = self.path.with_suffix(".key")
        self._fernet = Fernet(self._load_or_create_key())

    def _load_or_create_key(self) -> bytes:
        env_key = os.environ.get("NG_MASTER_KEY")
        if env_key:
            return env_key.encode()
        if self.key_path.exists():
            raw = self.key_path.read_bytes()
            return _dpapi(raw, protect=False) if _has_dpapi() else raw
        key = Fernet.generate_key()
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        self.key_path.write_bytes(_dpapi(key, protect=True) if _has_dpapi() else key)
        if not _has_dpapi():
            os.chmod(self.key_path, 0o600)
        return key

    def _read_all(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self._fernet.decrypt(self.path.read_bytes()))
        except InvalidToken as exc:
            raise VaultError("Vault could not be decrypted (wrong master key?)") from exc

    def _write_all(self, data: dict[str, str]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(self._fernet.encrypt(json.dumps(data).encode()))
        os.replace(tmp, self.path)

    def set(self, name: str, value: str) -> None:
        data = self._read_all()
        data[name] = value
        self._write_all(data)

    def get(self, name: str, default: str | None = None) -> str | None:
        return self._read_all().get(name, default)

    def delete(self, name: str) -> None:
        data = self._read_all()
        data.pop(name, None)
        self._write_all(data)

    def describe(self) -> dict[str, str]:
        return {k: (v[:4] + "…" if len(v) > 8 else "***") for k, v in self._read_all().items()}
