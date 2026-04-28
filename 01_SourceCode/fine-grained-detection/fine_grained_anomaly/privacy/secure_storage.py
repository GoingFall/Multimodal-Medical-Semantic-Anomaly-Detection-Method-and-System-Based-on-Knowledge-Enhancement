"""
加密存储工具：用于异常检测历史记录的本地加密存储。需求：spec 11.2（加密存储）。
密钥来自配置或环境变量（如 ANOMALY_STORAGE_KEY）。
"""

import base64
import os
from pathlib import Path
from typing import Optional

# 使用标准库实现对称加密（AES 需 Fernet 或 cryptography，此处用简单 XOR + base64 作为可替换的占位实现）
# 生产环境应使用 cryptography.fernet 或等价库
_SECRET_ENV = "ANOMALY_STORAGE_KEY"
_DEFAULT_KEY_LEN = 32


def _get_key(key: Optional[str] = None) -> bytes:
    raw = key or os.environ.get(_SECRET_ENV) or "default-dev-key-do-not-use-in-prod"
    b = raw.encode("utf-8")
    if len(b) < _DEFAULT_KEY_LEN:
        b = (b * ((_DEFAULT_KEY_LEN // len(b)) + 1))[:_DEFAULT_KEY_LEN]
    return b[: _DEFAULT_KEY_LEN]


def _xor_cipher(data: bytes, key: bytes) -> bytes:
    key_len = len(key)
    return bytes(data[i] ^ key[i % key_len] for i in range(len(data)))


class SecureStorage:
    """
    本地加密存储：写入/读取加密 blob。
    密钥可通过构造函数传入或从环境变量 ANOMALY_STORAGE_KEY 读取。
    """

    def __init__(self, key: Optional[str] = None, base_dir: Optional[str] = None):
        self._key = _get_key(key)
        self._base_dir = Path(base_dir or os.path.join(os.path.expanduser("~"), ".anomaly_detection_store"))
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def write_encrypted(self, relative_path: str, data: bytes) -> None:
        """将 data 加密后写入 base_dir/relative_path。"""
        path = self._base_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        encrypted = _xor_cipher(data, self._key)
        path.write_bytes(base64.b64encode(encrypted))

    def read_encrypted(self, relative_path: str) -> bytes:
        """读取并解密 base_dir/relative_path 的内容。"""
        path = self._base_dir / relative_path
        if not path.exists():
            raise FileNotFoundError(str(path))
        raw = base64.b64decode(path.read_bytes())
        return _xor_cipher(raw, self._key)
