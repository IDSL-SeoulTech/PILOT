"""Portable provenance records for calibration inputs and checkpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_provenance(path: str | Path, *, method: str | None = None) -> dict[str, Any]:
    """Describe a file without embedding its host-specific absolute path."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    record: dict[str, Any] = {
        "name": source.name,
        "sha256": _sha256_file(source),
        "bytes": int(source.stat().st_size),
    }
    if method is not None:
        record["method"] = str(method)
    return record


def checkpoint_manifest(path: str | Path) -> dict[str, Any]:
    """Return a path-free identity for a model checkpoint file or directory.

    Directory manifests use relative filenames, sizes, and nanosecond mtimes. This
    is inexpensive for sharded checkpoints while invalidating a capture cache when
    the local checkpoint contents are replaced.
    """
    source = Path(path).expanduser().resolve()
    if source.is_file():
        record = file_provenance(source)
        return {
            "kind": "file",
            "name": record["name"],
            "entries": 1,
            "bytes": record["bytes"],
            "manifest_sha256": record["sha256"],
        }
    if not source.is_dir():
        raise FileNotFoundError(source)

    entries = []
    total_bytes = 0
    for child in sorted(p for p in source.rglob("*") if p.is_file()):
        stat = child.stat()
        size = int(stat.st_size)
        total_bytes += size
        entries.append(
            {
                "name": child.relative_to(source).as_posix(),
                "bytes": size,
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "kind": "directory",
        "name": source.name,
        "entries": len(entries),
        "bytes": total_bytes,
        "manifest_sha256": hashlib.sha256(payload).hexdigest(),
    }
