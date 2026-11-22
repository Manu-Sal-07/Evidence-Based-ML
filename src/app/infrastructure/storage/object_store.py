"""S3-compatible object storage (MinIO locally, S3 in production).

The one rule that shapes this whole module: **never hold the whole object in
memory.** A 100 MB upload buffered in RAM is a trivial memory-exhaustion DoS
(ADR-007, threat-model.md §62), so bytes move in fixed-size chunks and the
SHA-256 is computed *during* that same pass rather than by re-reading the
file afterwards.

The size cap is enforced chunk by chunk for the same reason. `Content-Length`
is a claim made by the client; the only number that can be trusted is the one
counted while reading.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import IO, TYPE_CHECKING

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.domain.entities import StoredObject
from app.domain.errors import InvalidInputError, ServiceUnavailableError

if TYPE_CHECKING:
    from app.config import Settings

CHUNK_BYTES = 1024 * 1024


class S3ObjectStore:
    def __init__(self, settings: Settings) -> None:
        self._bucket = settings.s3_bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            region_name=settings.s3_region,
            config=Config(
                signature_version="s3v4",
                # MinIO and S3 both want path-style when addressing a custom
                # endpoint; virtual-host style would try to resolve
                # bucket.localhost.
                s3={"addressing_style": "path"},
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )

    def ensure_bucket(self) -> None:
        """Idempotent. Called at startup so local dev works from an empty
        MinIO volume without a manual `mc mb`."""
        try:
            self._client.head_bucket(Bucket=self._bucket)
        except ClientError:
            try:
                self._client.create_bucket(Bucket=self._bucket)
            except ClientError as exc:  # already created by another process
                if exc.response.get("Error", {}).get("Code") not in {
                    "BucketAlreadyOwnedByYou",
                    "BucketAlreadyExists",
                }:
                    raise ServiceUnavailableError("object storage is not reachable") from exc
        except BotoCoreError as exc:
            raise ServiceUnavailableError("object storage is not reachable") from exc

    def put_stream(self, *, key: str, stream: IO[bytes], max_bytes: int) -> StoredObject:
        """Stream to storage, hashing and counting as we go.

        Reads through a bounded buffer so peak memory is one chunk regardless
        of object size, and aborts the moment the running total exceeds the
        cap — a caller lying in Content-Length gets stopped at the limit, not
        after the disk is full.
        """
        digest = hashlib.sha256()
        buffered = _HashingLimitedReader(stream, digest, max_bytes)

        try:
            # upload_fileobj multiparts large objects automatically and only
            # ever holds its configured part size in memory.
            self._client.upload_fileobj(buffered, self._bucket, key)
        except (BotoCoreError, ClientError) as exc:
            # An upload that failed partway can leave a partial object; the
            # database row is never written, so the orphan is unreachable.
            # ADR-007's reconciliation job would sweep it; that job is not
            # built yet (`01 roadmap.md` §1). The row is the source of truth,
            # not the object.
            raise ServiceUnavailableError("object storage is not reachable") from exc

        size = buffered.bytes_read
        if size == 0:
            raise InvalidInputError("file is empty")

        return StoredObject(
            storage_uri=f"s3://{self._bucket}/{key}",
            checksum_sha256=digest.digest(),
            size_bytes=size,
        )

    def download_to_file(self, *, key: str, destination: Path) -> None:
        """Stream an object to local disk.

        Replaces a `get_bytes()` that read the whole object with
        `Body.read()`. That method violated the rule at the top of this
        module and, had profiling adopted it, would have turned every
        concurrent profiling job into a 100 MB allocation. `download_fileobj`
        writes through in parts, so peak memory is one part regardless of
        object size — the same property `put_stream` has in the other
        direction.

        Local disk rather than memory because profiling needs to hand pandas
        a path anyway, and a temp file is trivially bounded by the caller's
        `TemporaryDirectory`.
        """
        try:
            with destination.open("wb") as handle:
                self._client.download_fileobj(self._bucket, key, handle)
        except (BotoCoreError, ClientError) as exc:
            raise ServiceUnavailableError("object storage is not reachable") from exc

    @staticmethod
    def key_from_uri(storage_uri: str) -> str:
        """`s3://bucket/some/key` -> `some/key`.

        The stored URI carries the bucket so an object stays locatable if the
        configured bucket ever changes; the client call wants the key alone.
        """
        without_scheme = storage_uri.removeprefix("s3://")
        _, _, key = without_scheme.partition("/")
        if not key:
            raise InvalidInputError("storage URI has no object key")
        return key


class _HashingLimitedReader:
    """A read-through wrapper that hashes, counts and enforces the cap.

    Wrapping the stream rather than pre-reading it is what keeps this
    single-pass: boto3 pulls chunks for the upload, and each chunk is hashed
    and counted on its way past. Reading the file twice — once to hash, once
    to upload — would double the I/O and open a TOCTOU gap where the bytes
    hashed are not the bytes stored.
    """

    def __init__(self, stream: IO[bytes], digest: hashlib._Hash, max_bytes: int) -> None:
        self._stream = stream
        self._digest = digest
        self._max_bytes = max_bytes
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._stream.read(size)
        if not chunk:
            return chunk

        self.bytes_read += len(chunk)
        if self.bytes_read > self._max_bytes:
            raise InvalidInputError(
                "file exceeds the maximum upload size",
                details={"max_bytes": self._max_bytes},
            )

        self._digest.update(chunk)
        return chunk
