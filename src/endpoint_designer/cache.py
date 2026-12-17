"""The raw-download cache: the only thing the build reads from.

Every fetched payload is stored once under ``cache/<source>/<key>.<ext>`` with
an entry in ``cache/manifest.json`` (URL, SHA-256, fetch time). The build
never touches the network; it reads whatever the cache holds, so a database
can always be rebuilt offline from the same bytes.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

MANIFEST = "manifest.json"


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)


@dataclass(frozen=True)
class CacheEntry:
    source: str
    key: str
    path: Path
    url: str
    sha256: str
    fetched_at: str


class Cache:
    """Safe to share between threads. The manifest is read once (again only
    when another process changed it) and replaced atomically, so a fetch
    stopped mid-write leaves the previous manifest, not half a file."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._lock = threading.Lock()
        self._manifest_cache: tuple[float, dict] | None = None

    def path(self, source: str, key: str, ext: str) -> Path:
        return self.root / source / f"{_safe(key)}.{ext}"

    def _manifest(self) -> dict:
        p = self.root / MANIFEST
        mtime = p.stat().st_mtime_ns if p.exists() else None
        if self._manifest_cache is None or self._manifest_cache[0] != mtime:
            self._manifest_cache = (mtime, json.loads(p.read_text()) if mtime is not None else {})
        return self._manifest_cache[1]

    def has(self, source: str, key: str, ext: str) -> bool:
        return self.path(source, key, ext).exists()

    def put(self, source: str, key: str, ext: str, body: bytes, url: str) -> CacheEntry:
        dest = self.path(source, key, ext)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _replace(dest, body)
        entry = {
            "source": source,
            "key": key,
            "url": url,
            "sha256": hashlib.sha256(body).hexdigest(),
            "bytes": len(body),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with self._lock:
            manifest = dict(self._manifest())
            manifest[str(dest.relative_to(self.root))] = entry
            _replace(self.root / MANIFEST, json.dumps(manifest, indent=2, sort_keys=True).encode())
            self._manifest_cache = None
        return self.entry(source, key, ext)

    def entry(self, source: str, key: str, ext: str) -> CacheEntry:
        dest = self.path(source, key, ext)
        if not dest.exists():
            raise FileNotFoundError(
                f"{source}/{key} is not cached ({dest}). Run `designer fetch` first, "
                "or `designer build` without --offline."
            )
        with self._lock:
            meta = self._manifest().get(str(dest.relative_to(self.root)), {})
        return CacheEntry(
            source=source,
            key=key,
            path=dest,
            url=meta.get("url", ""),
            sha256=meta.get("sha256") or hashlib.sha256(dest.read_bytes()).hexdigest(),
            fetched_at=meta.get("fetched_at", ""),
        )

    def read_json(self, source: str, key: str):
        return json.loads(self.entry(source, key, "json").path.read_text())


def _replace(dest: Path, body: bytes) -> None:
    """Write to a temporary file beside `dest`, then rename it over `dest`."""
    tmp = dest.with_name(f".{dest.name}.{threading.get_ident()}.part")
    tmp.write_bytes(body)
    tmp.replace(dest)
