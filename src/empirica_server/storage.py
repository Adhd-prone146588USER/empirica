"""Content-addressed blob storage. Keys are SHA-256 digests, never user-supplied names."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from empirica_server.settings import Settings

_KEY = re.compile(r"[0-9a-f]{64}")
_CHUNK = 1 << 20


class TooLarge(ValueError):
    """The stream exceeded the allowed size."""


class BlobStore(Protocol):
    def put(self, stream: BinaryIO, max_bytes: int) -> tuple[str, int]:
        """Store a stream. Returns its digest and size, or raises :class:`TooLarge`."""
        ...

    def fetch(self, key: str, target: Path) -> None:
        """Copy a blob to a local file."""
        ...

    def read(self, key: str) -> bytes: ...

    def older_than(self, moment: datetime) -> list[str]:
        """Keys last written before ``moment``."""
        ...

    def delete(self, key: str) -> None: ...


def _check(key: str) -> str:
    if not _KEY.fullmatch(key):
        raise ValueError("invalid blob key")
    return key


def _spool(stream: BinaryIO, target: BinaryIO, max_bytes: int) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    while chunk := stream.read(_CHUNK):
        size += len(chunk)
        if size > max_bytes:
            raise TooLarge(f"larger than {max_bytes // (1 << 20)} MB")
        digest.update(chunk)
        target.write(chunk)
    return digest.hexdigest(), size


class LocalStore:
    """Files under one directory, written atomically."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        return self.root / _check(key)[:2] / key

    def put(self, stream: BinaryIO, max_bytes: int) -> tuple[str, int]:
        handle, name = tempfile.mkstemp(dir=self.root)
        temporary = Path(name)
        try:
            with os.fdopen(handle, "wb") as f:
                key, size = _spool(stream, f, max_bytes)
            target = self.path(key)
            target.parent.mkdir(exist_ok=True)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return key, size

    def fetch(self, key: str, target: Path) -> None:
        with self.path(key).open("rb") as source, target.open("wb") as out:
            while chunk := source.read(_CHUNK):
                out.write(chunk)

    def read(self, key: str) -> bytes:
        return self.path(key).read_bytes()

    def older_than(self, moment: datetime) -> list[str]:
        return [f.name for f in self.root.glob("??/*")
                if _KEY.fullmatch(f.name) and f.stat().st_mtime < moment.timestamp()]

    def delete(self, key: str) -> None:
        self.path(key).unlink(missing_ok=True)


class S3Store:
    """Any S3-compatible service. Credentials come from the standard AWS environment."""

    def __init__(self, bucket: str, endpoint: str | None = None) -> None:
        import boto3

        self.bucket = bucket
        self.client: Any = boto3.client("s3", endpoint_url=endpoint)

    def put(self, stream: BinaryIO, max_bytes: int) -> tuple[str, int]:
        with tempfile.TemporaryFile() as spool:
            key, size = _spool(stream, spool, max_bytes)
            spool.seek(0)
            self.client.upload_fileobj(spool, self.bucket, key)
        return key, size

    def fetch(self, key: str, target: Path) -> None:
        self.client.download_file(self.bucket, _check(key), str(target))

    def read(self, key: str) -> bytes:
        body: bytes = self.client.get_object(Bucket=self.bucket, Key=_check(key))["Body"].read()
        return body

    def older_than(self, moment: datetime) -> list[str]:
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket)
        return [o["Key"] for page in pages for o in page.get("Contents", [])
                if _KEY.fullmatch(o["Key"]) and o["LastModified"] < moment]

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=_check(key))


def open_store(settings: Settings) -> BlobStore:
    if settings.storage == "s3":
        return S3Store(settings.s3_bucket, settings.s3_endpoint)
    return LocalStore(settings.storage_path)
