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
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, source: str, key: str, ext: str) -> Path:
        return self.root / source / f"{_safe(key)}.{ext}"

    def _manifest(self) -> dict:
        p = self.root / MANIFEST
        return json.loads(p.read_text()) if p.exists() else {}

    def has(self, source: str, key: str, ext: str) -> bool:
        return self.path(source, key, ext).exists()

    def put(self, source: str, key: str, ext: str, body: bytes, url: str) -> CacheEntry:
        dest = self.path(source, key, ext)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        entry = {
            "source": source,
            "key": key,
            "url": url,
            "sha256": hashlib.sha256(body).hexdigest(),
            "bytes": len(body),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        manifest = self._manifest()
        manifest[str(dest.relative_to(self.root))] = entry
        (self.root / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True))
        return self.entry(source, key, ext)

    def entry(self, source: str, key: str, ext: str) -> CacheEntry:
        dest = self.path(source, key, ext)
        if not dest.exists():
            raise FileNotFoundError(
                f"{source}/{key} is not cached ({dest}). Run `designer fetch` first, "
                "or `designer build` without --offline."
            )
        meta = self._manifest().get(str(dest.relative_to(self.root)), {})
        body = dest.read_bytes()
        return CacheEntry(
            source=source,
            key=key,
            path=dest,
            url=meta.get("url", ""),
            sha256=meta.get("sha256") or hashlib.sha256(body).hexdigest(),
            fetched_at=meta.get("fetched_at", ""),
        )

    def read_json(self, source: str, key: str):
        return json.loads(self.entry(source, key, "json").path.read_text())
