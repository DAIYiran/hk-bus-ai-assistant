"""A JSON cache shared by the operator clients."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

from app.config import get_settings


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class JsonTTLCache:
    """Store JSON values in memory and on disk with a wall-clock expiry.

    Keys use a namespace before the first colon. A TTL of zero skips caching.
    """

    def __init__(self, directory: str | Path = "data/cache", ttl: float | None = None):
        self.directory = Path(directory)
        self.ttl = get_settings().cache_ttl_seconds if ttl is None else ttl
        self._check_ttl(self.ttl)
        self._memory: dict[str, dict] = {}

    @staticmethod
    def _check_ttl(ttl: float) -> None:
        if not math.isfinite(ttl) or ttl < 0:
            raise ValueError("TTL must be finite and non-negative")

    def _path(self, key: str) -> Path:
        return self.directory / f"{_digest(key.partition(':')[0])}-{_digest(key)}.json"

    def _read(self, path: Path) -> dict | None:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if (
                isinstance(record["key"], str)
                and math.isfinite(record["expires"])
                and record["expires"] > time.time()
                and "value" in record
                and self._path(record["key"]) == path
            ):
                return record
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            pass
        return None

    def get(self, key: str) -> Any:
        record = self._memory.get(key)
        if record is not None and record["expires"] > time.time():
            return record["value"]
        self._memory.pop(key, None)
        record = self._read(self._path(key))
        if record is not None:
            self._memory[key] = record
            return record["value"]
        return None

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        lifetime = self.ttl if ttl is None else ttl
        self._check_ttl(lifetime)
        path = self._path(key)
        if lifetime == 0:
            self._memory.pop(key, None)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return

        record = {"key": key, "expires": time.time() + lifetime, "value": value}
        payload = json.dumps(record, ensure_ascii=False, allow_nan=False)
        self._memory[key] = json.loads(payload)
        temporary = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.directory, delete=False
            ) as handle:
                temporary = Path(handle.name)
                handle.write(payload)
            temporary.replace(path)
        except OSError:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def items(self, namespace: str) -> Iterator[tuple[str, Any]]:
        """Enumerate live cache entries in one namespace, including prior runs."""
        prefix = f"{namespace}:"
        seen = set()
        for key in list(self._memory):
            if key.startswith(prefix):
                value = self.get(key)
                if value is not None:
                    seen.add(key)
                    yield key, value
        for path in sorted(self.directory.glob(f"{_digest(namespace)}-*.json")):
            record = self._read(path)
            if record is not None and record["key"].startswith(prefix):
                key = record["key"]
                if key not in seen:
                    yield key, record["value"]
