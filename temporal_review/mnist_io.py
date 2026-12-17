"""Standard-library IDX, download, and serialization helpers for B3.

The helpers in this module perform no implicit downloads and never decode the
author's Moving MNIST test file.  Download is an explicit operation requested
by the caller.  IDX validation checks the magic number, count, dimensions, and
exact payload length.  NumPy writing/reading is limited to the little-endian
float32 sequences produced by this project, so the sealed uint8 author test
file cannot be opened through the sequence reader.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import os
import struct
import tempfile
import time
import urllib.request
import zlib
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Sequence

IMAGE_MAGIC = 2051
LABEL_MAGIC = 2049
ROW_COUNT = 28
COLUMN_COUNT = 28
IMAGE_PIXEL_COUNT = ROW_COUNT * COLUMN_COUNT
MNIST_TRAIN_COUNT = 60000
IMAGE_HEADER_SIZE = 16
LABEL_HEADER_SIZE = 8
DOWNLOAD_CHUNK = 1024 * 1024


class MnistIOError(ValueError):
    """An IDX, download, serialization, or fixture error tied to a field."""

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        self.message = message
        super().__init__(f"field {field}: {message}")


@dataclass(frozen=True)
class IdxImages:
    count: int
    rows: int
    columns: int
    data: bytes

    def image(self, index: int) -> bytes:
        if type(index) is not int or not 0 <= index < self.count:
            raise MnistIOError("image_index", "must be an integer in range")
        start = index * self.rows * self.columns
        return self.data[start : start + self.rows * self.columns]


@dataclass(frozen=True)
class IdxLabels:
    count: int
    data: bytes

    def label(self, index: int) -> int:
        if type(index) is not int or not 0 <= index < self.count:
            raise MnistIOError("label_index", "must be an integer in range")
        return self.data[index]


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(DOWNLOAD_CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def md5_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(DOWNLOAD_CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _verify_file(
    path: Path,
    *,
    expected_md5: str | None,
    expected_sha256: str | None,
    expected_bytes: int | None = None,
) -> tuple[str, str, int]:
    size = path.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        raise MnistIOError(
            "bytes",
            f"{path} has {size} bytes, expected {expected_bytes}; refusing to overwrite",
        )
    md5 = md5_file(path)
    sha256 = sha256_file(path)
    if expected_md5 is not None and md5 != expected_md5:
        raise MnistIOError(
            "md5",
            f"{path} has MD5 {md5}, expected {expected_md5}; refusing to overwrite",
        )
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise MnistIOError(
            "sha256",
            f"{path} has SHA-256 {sha256}, expected {expected_sha256}; refusing to overwrite",
        )
    return md5, sha256, size


def _response_status(response: Any) -> int | None:
    status = getattr(response, "status", None)
    if status is None:
        getcode = getattr(response, "getcode", None)
        if callable(getcode):
            status = getcode()
    return status


def _response_header_int(headers: Any, name: str) -> int | None:
    value = headers.get(name) if headers is not None else None
    if value is None:
        return None
    try:
        parsed = int(str(value).strip())
    except ValueError:
        raise MnistIOError("headers", f"invalid {name} value {value!r}") from None
    if parsed < 0:
        raise MnistIOError("headers", f"negative {name} value {parsed}")
    return parsed


def _parse_content_range(value: Any) -> tuple[int, int, int | None] | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text.startswith("bytes "):
        raise MnistIOError("resume", f"unsupported Content-Range {text!r}")
    spec = text[6:].strip()
    try:
        span, total_text = spec.split("/", 1)
        start_text, end_text = span.split("-", 1)
        start = int(start_text)
        end = int(end_text)
        total = None if total_text == "*" else int(total_text)
    except (TypeError, ValueError):
        raise MnistIOError("resume", f"invalid Content-Range {text!r}") from None
    if start < 0 or end < start:
        raise MnistIOError("resume", f"invalid Content-Range span {text!r}")
    if total is not None and end >= total:
        raise MnistIOError("resume", f"Content-Range end exceeds total in {text!r}")
    return start, end, total


def _new_temp(destination: Path, label: str) -> Path:
    descriptor, name = tempfile.mkstemp(
        prefix=f"{destination.name}.{label}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(descriptor)
    return Path(name)


def download_url(
    url: str,
    destination: str | os.PathLike[str],
    *,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
    timeout: float = 120.0,
    allow_resume: bool = True,
) -> dict[str, Any]:
    """Explicitly stream one URL to a destination without overwriting.

    TLS verification uses ``urllib``'s default context; no bypass is provided.
    A download with a trusted MD5/SHA-256 may reuse/resume ``.part``; a first
    download without a trusted digest ignores old partials, starts from zero in
    an independent temporary file, and requires a complete HTTP 200 response
    with an explicit trusted length.  The final path is never overwritten.
    """

    if expected_bytes is not None and (
        type(expected_bytes) is not int or expected_bytes < 0
    ):
        raise MnistIOError("bytes", "expected_bytes must be a non-negative integer")
    has_trusted_digest = expected_md5 is not None or expected_sha256 is not None
    path = Path(destination)
    if path.exists():
        if not has_trusted_digest:
            raise MnistIOError(
                "unverified",
                f"{path} already exists but no trusted MD5/SHA-256 is available; "
                "refusing to claim a local equal-length file as verified",
            )
        md5, sha256, size = _verify_file(
            path,
            expected_md5=expected_md5,
            expected_sha256=expected_sha256,
            expected_bytes=expected_bytes,
        )
        return {
            "path": str(path),
            "reused": True,
            "md5": md5,
            "sha256": sha256,
            "bytes": size,
            "url": url,
            "download_seconds": 0.0,
            "complete_length_verified": (
                expected_bytes is None or size == expected_bytes
            ),
            "verified_complete_transfer": True,
            "fresh_from_zero": False,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    permanent_partial = path.with_name(path.name + ".part")
    resume_offset = 0
    if (
        has_trusted_digest
        and allow_resume
        and permanent_partial.exists()
    ):
        partial_size = permanent_partial.stat().st_size
        if expected_bytes is not None:
            if partial_size > expected_bytes:
                raise MnistIOError(
                    "resume",
                    f"partial file has {partial_size} bytes, larger than expected "
                    f"{expected_bytes}",
                )
            if partial_size == expected_bytes:
                md5, sha256, size = _verify_file(
                    permanent_partial,
                    expected_md5=expected_md5,
                    expected_sha256=expected_sha256,
                    expected_bytes=expected_bytes,
                )
                if path.exists():
                    raise MnistIOError(
                        "path",
                        "destination appeared while validating a complete partial file; "
                        "refusing overwrite",
                    )
                os.replace(permanent_partial, path)
                return {
                    "path": str(path),
                    "reused": False,
                    "md5": md5,
                    "sha256": sha256,
                    "bytes": size,
                    "url": url,
                    "download_seconds": 0.0,
                    "complete_length_verified": True,
                    "resumed_from": partial_size,
                    "verified_complete_transfer": True,
                    "fresh_from_zero": False,
                }
        resume_offset = partial_size
    headers = {"User-Agent": "B3-v3-Moving-MNIST/1.0"}
    if has_trusted_digest and resume_offset:
        headers["Range"] = f"bytes={resume_offset}-"
    request = urllib.request.Request(url, headers=headers)
    started = time.monotonic()
    write_path: Path | None = None
    write_mode = "wb"
    write_offset = 0
    keep_partial = False
    installed = False
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = _response_status(response)
            response_headers = getattr(response, "headers", None)
            content_length = _response_header_int(
                response_headers,
                "Content-Length",
            )
            content_range = _parse_content_range(
                response_headers.get("Content-Range")
                if response_headers is not None
                else None
            )
            span: int | None = None
            if not has_trusted_digest:
                if status != 200:
                    raise MnistIOError(
                        "response",
                        "a first download without a trusted digest requires a "
                        f"complete HTTP 200 response, got {status!r}",
                    )
                if content_length is None:
                    raise MnistIOError(
                        "headers",
                        "a first download without a trusted digest requires a "
                        "trusted Content-Length",
                    )
                if (
                    expected_bytes is not None
                    and content_length != expected_bytes
                ):
                    raise MnistIOError(
                        "remote_bytes",
                        f"response Content-Length {content_length} conflicts with "
                        f"expected {expected_bytes}",
                    )
                expected_total = (
                    expected_bytes if expected_bytes is not None else content_length
                )
                if expected_total != content_length:
                    raise MnistIOError(
                        "remote_bytes",
                        f"trusted length {content_length} differs from expected "
                        f"{expected_total}",
                    )
                write_path = _new_temp(path, "fresh")
                write_mode = "wb"
            elif status == 200:
                if (
                    expected_bytes is not None
                    and content_length is not None
                    and content_length != expected_bytes
                ):
                    raise MnistIOError(
                        "remote_bytes",
                        f"response Content-Length {content_length} conflicts with "
                        f"expected {expected_bytes}",
                    )
                expected_total = (
                    content_length if content_length is not None else expected_bytes
                )
                # A 200 response is a complete full transfer; do not truncate an
                # existing trusted partial before the new object validates.
                write_path = _new_temp(path, "full")
                write_mode = "wb"
            elif status == 206:
                if content_range is None:
                    raise MnistIOError(
                        "resume",
                        "partial response has no usable Content-Range",
                    )
                start, end, total = content_range
                if start != resume_offset:
                    raise MnistIOError(
                        "resume",
                        f"response starts at {start}, but local partial offset is "
                        f"{resume_offset}",
                    )
                if (
                    expected_bytes is not None
                    and total is not None
                    and total != expected_bytes
                ):
                    raise MnistIOError(
                        "remote_bytes",
                        f"Content-Range total {total} conflicts with expected "
                        f"{expected_bytes}",
                    )
                span = end - start + 1
                if content_length is not None and content_length != span:
                    raise MnistIOError(
                        "headers",
                        "Content-Length does not match Content-Range span",
                    )
                if total is None and expected_bytes is None:
                    raise MnistIOError(
                        "resume",
                        "partial response has no total length; refusing to guess "
                        "completion",
                    )
                expected_total = total if total is not None else expected_bytes
                if resume_offset > 0:
                    write_path = permanent_partial
                    write_mode = "ab"
                    write_offset = resume_offset
                else:
                    write_path = _new_temp(path, "segment")
                    write_mode = "wb"
            else:
                raise MnistIOError(
                    "response",
                    f"unsupported HTTP response status {status!r}",
                )
            received = 0
            with write_path.open(write_mode) as handle:
                while True:
                    block = response.read(DOWNLOAD_CHUNK)
                    if not block:
                        break
                    handle.write(block)
                    received += len(block)
            if span is not None and received != span:
                raise MnistIOError(
                    "download",
                    f"response body has {received} bytes, but Content-Range span is "
                    f"{span}",
                )
            if content_length is not None and received != content_length:
                raise MnistIOError(
                    "download",
                    f"response body has {received} bytes, but Content-Length is "
                    f"{content_length}",
                )
            if status == 200:
                if expected_total is not None and received != expected_total:
                    raise MnistIOError(
                        "download",
                        f"downloaded {received} bytes, expected {expected_total}",
                    )
                if expected_bytes is not None and received != expected_bytes:
                    raise MnistIOError(
                        "download",
                        f"downloaded {received} bytes, expected {expected_bytes}",
                    )
                md5, sha256, size = _verify_file(
                    write_path,
                    expected_md5=expected_md5,
                    expected_sha256=expected_sha256,
                    expected_bytes=expected_bytes,
                )
                if path.exists():
                    raise MnistIOError(
                        "path",
                        "destination appeared during download; refusing overwrite",
                    )
                os.replace(write_path, path)
                installed = True
                if permanent_partial.exists():
                    permanent_partial.unlink()
                return {
                    "path": str(path),
                    "reused": False,
                    "md5": md5,
                    "sha256": sha256,
                    "bytes": size,
                    "url": url,
                    "download_seconds": time.monotonic() - started,
                    "complete_length_verified": expected_total is not None,
                    "verified_complete_transfer": True,
                    "fresh_from_zero": True,
                    "response_status": status,
                    "resumed_from": 0,
                }
            combined_size = write_path.stat().st_size
            if expected_total is not None and combined_size > expected_total:
                raise MnistIOError(
                    "download",
                    f"combined {combined_size} bytes exceeds expected "
                    f"{expected_total}",
                )
            if expected_total is not None and combined_size < expected_total:
                if write_path != permanent_partial:
                    os.replace(write_path, permanent_partial)
                    write_path = permanent_partial
                keep_partial = True
                raise MnistIOError(
                    "download",
                    f"partial response produced {combined_size} of "
                    f"{expected_total} bytes; file remains incomplete",
                )
            md5, sha256, size = _verify_file(
                write_path,
                expected_md5=expected_md5,
                expected_sha256=expected_sha256,
                expected_bytes=expected_bytes,
            )
            if path.exists():
                raise MnistIOError(
                    "path",
                    "destination appeared during download; refusing overwrite",
                )
            os.replace(write_path, path)
            installed = True
            if write_path != permanent_partial and permanent_partial.exists():
                permanent_partial.unlink()
            return {
                "path": str(path),
                "reused": False,
                "md5": md5,
                "sha256": sha256,
                "bytes": size,
                "url": url,
                "download_seconds": time.monotonic() - started,
                "complete_length_verified": expected_total is not None,
                "verified_complete_transfer": True,
                "fresh_from_zero": resume_offset == 0,
                "response_status": status,
                "resumed_from": resume_offset,
            }
    except (MnistIOError, OSError):
        if not installed and write_path is not None:
            if (
                write_path == permanent_partial
                and write_mode == "ab"
                and not keep_partial
            ):
                try:
                    os.truncate(permanent_partial, write_offset)
                except OSError:
                    pass
            elif write_path != permanent_partial and write_path.exists():
                try:
                    write_path.unlink()
                except OSError:
                    pass
        raise


def _open_idx(path: Path) -> tuple[BinaryIO, bool]:
    if path.suffix == ".gz":
        return gzip.open(path, "rb"), True
    return path.open("rb"), False


def _read_exact(handle: BinaryIO, size: int, *, field: str) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise MnistIOError(field, f"expected {size} bytes, found {len(data)}")
    return data


def load_idx_images(
    path: str | os.PathLike[str],
    *,
    expected_count: int | None = MNIST_TRAIN_COUNT,
    expected_rows: int = ROW_COUNT,
    expected_columns: int = COLUMN_COUNT,
) -> IdxImages:
    path = Path(path)
    try:
        handle, compressed = _open_idx(path)
    except OSError as error:
        raise MnistIOError("path", f"cannot open {path}: {error}") from None
    try:
        with handle:
            header = _read_exact(handle, IMAGE_HEADER_SIZE, field="idx_header")
            magic, count, rows, columns = struct.unpack(">IIII", header)
            if magic != IMAGE_MAGIC:
                raise MnistIOError("idx_header", "image magic number must be 2051")
            if expected_count is not None and count != expected_count:
                raise MnistIOError(
                    "idx_header",
                    f"image count must be {expected_count}, got {count}",
                )
            if rows != expected_rows or columns != expected_columns:
                raise MnistIOError(
                    "idx_header",
                    f"image dimensions must be {expected_rows}x{expected_columns}, "
                    f"got {rows}x{columns}",
                )
            expected_length = count * rows * columns
            data = _read_exact(handle, expected_length, field="idx_payload")
            trailing = handle.read(1)
            if trailing:
                raise MnistIOError("idx_size", "unexpected trailing bytes")
            if compressed:
                try:
                    handle.read(1)
                except (EOFError, OSError, gzip.BadGzipFile):
                    raise MnistIOError("gzip", "compressed image stream is corrupt") from None
            return IdxImages(count=count, rows=rows, columns=columns, data=data)
    except (EOFError, OSError, zlib.error, gzip.BadGzipFile) as error:
        raise MnistIOError("idx", f"cannot read image IDX file: {error}") from None


def load_idx_labels(
    path: str | os.PathLike[str],
    *,
    expected_count: int | None = MNIST_TRAIN_COUNT,
) -> IdxLabels:
    path = Path(path)
    try:
        handle, compressed = _open_idx(path)
    except OSError as error:
        raise MnistIOError("path", f"cannot open {path}: {error}") from None
    try:
        with handle:
            header = _read_exact(handle, LABEL_HEADER_SIZE, field="idx_header")
            magic, count = struct.unpack(">II", header)
            if magic != LABEL_MAGIC:
                raise MnistIOError("idx_header", "label magic number must be 2049")
            if expected_count is not None and count != expected_count:
                raise MnistIOError(
                    "idx_header",
                    f"label count must be {expected_count}, got {count}",
                )
            data = _read_exact(handle, count, field="idx_payload")
            trailing = handle.read(1)
            if trailing:
                raise MnistIOError("idx_size", "unexpected trailing bytes")
            if compressed:
                try:
                    handle.read(1)
                except (EOFError, OSError, gzip.BadGzipFile):
                    raise MnistIOError("gzip", "compressed label stream is corrupt") from None
            if any(value > 9 for value in data):
                raise MnistIOError("label", "labels must be in 0..9")
            return IdxLabels(count=count, data=data)
    except (EOFError, OSError, zlib.error, gzip.BadGzipFile) as error:
        raise MnistIOError("idx", f"cannot read label IDX file: {error}") from None


def load_mnist_train(
    images_path: str | os.PathLike[str],
    labels_path: str | os.PathLike[str],
    *,
    expected_count: int = MNIST_TRAIN_COUNT,
) -> tuple[IdxImages, IdxLabels]:
    images = load_idx_images(images_path, expected_count=expected_count)
    labels = load_idx_labels(labels_path, expected_count=expected_count)
    if images.count != labels.count:
        raise MnistIOError("count", "image and label counts differ")
    return images, labels


def _npy_header(shape: Sequence[int]) -> bytes:
    shape_text = repr(tuple(int(value) for value in shape))
    header_text = (
        "{'descr': '<f4', 'fortran_order': False, 'shape': "
        + shape_text
        + ", }"
    )
    prefix = b"\x93NUMPY\x01\x00"
    raw = header_text.encode("latin1")
    # Pad with spaces and a final newline so the complete header area is a
    # multiple of 64 bytes, as NumPy's version 1.0 writer does.
    padding = 64 - ((len(prefix) + 2 + len(raw) + 1) % 64)
    if padding == 64:
        padding = 0
    header = raw + b" " * padding + b"\n"
    if len(header) > 65535:
        raise MnistIOError("npy", "header is too large for version 1.0")
    return prefix + struct.pack("<H", len(header)) + header


def write_npy_float32(
    path: str | os.PathLike[str],
    values: Iterable[float] | array,
    *,
    shape: Sequence[int],
) -> int:
    path = Path(path)
    if isinstance(values, array) and values.typecode == "f":
        work = values
    else:
        work = array("f", values)
    expected = 1
    for value in shape:
        if type(value) is not int or value < 0:
            raise MnistIOError("shape", "shape dimensions must be non-negative integers")
        expected *= value
    if len(work) != expected:
        raise MnistIOError(
            "shape",
            f"shape requests {expected} values, got {len(work)}",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(_npy_header(shape))
        handle.write(work.tobytes())
    return path.stat().st_size


def read_npy_float32(
    path: str | os.PathLike[str],
) -> tuple[array, tuple[int, ...]]:
    path = Path(path)
    with path.open("rb") as handle:
        prefix = handle.read(10)
        if len(prefix) != 10 or prefix[:6] != b"\x93NUMPY":
            raise MnistIOError("npy", "bad NPY magic")
        if prefix[6:8] != b"\x01\x00":
            raise MnistIOError("npy", "only NPY version 1.0 is supported")
        header_length = struct.unpack("<H", prefix[8:10])[0]
        header = handle.read(header_length)
        if len(header) != header_length:
            raise MnistIOError("npy", "truncated NPY header")
        try:
            descriptor = ast.literal_eval(header.decode("latin1").strip())
        except (ValueError, SyntaxError):
            raise MnistIOError("npy", "invalid NPY header") from None
        if not isinstance(descriptor, dict):
            raise MnistIOError("npy", "invalid NPY header")
        if descriptor.get("descr") != "<f4":
            raise MnistIOError(
                "npy",
                "only little-endian float32 sequences are readable; "
                f"found {descriptor.get('descr')!r}",
            )
        if descriptor.get("fortran_order") is not False:
            raise MnistIOError("npy", "must be C-contiguous")
        shape = descriptor.get("shape")
        if not isinstance(shape, tuple) or not all(
            type(value) is int and value >= 0 for value in shape
        ):
            raise MnistIOError("npy", "invalid shape")
        payload = handle.read()
        expected = 1
        for value in shape:
            expected *= value
        if len(payload) != expected * 4:
            raise MnistIOError("npy", "payload length does not match shape")
    values = array("f")
    values.frombytes(payload)
    return values, shape


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return (
        struct.pack(">I", len(payload))
        + body
        + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    )


def write_png_gray(
    path: str | os.PathLike[str],
    pixels: bytes,
    *,
    width: int,
    height: int,
) -> int:
    if len(pixels) != width * height:
        raise MnistIOError("pixels", "pixel length does not match width*height")
    raw = bytearray()
    for row in range(height):
        raw.append(0)
        raw.extend(pixels[row * width : (row + 1) * width])
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(
            b"IHDR",
            struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0),
        )
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + _png_chunk(b"IEND", b"")
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)
    return len(data)


def adapt_author_test_fixture(
    frame_first: Sequence[Sequence[Sequence[Sequence[int]]]],
) -> tuple[array, ...]:
    """Adapt an artificial frame-first [20,N,64,64] uint8 fixture.

    The real author test file is intentionally not read here.  This pure
    sequence function validates the expected axis order and normalizes uint8
    samples to float32 [N,20,1,64,64] sequences.  It is the only axis-order
    adapter for the author format exercised before E4.
    """

    if len(frame_first) != 20:
        raise MnistIOError("shape", "frame-first fixture must contain 20 frames")
    try:
        sample_count = len(frame_first[0])
    except TypeError:
        raise MnistIOError("shape", "fixture must be nested [20,N,64,64]") from None
    if sample_count == 0:
        raise MnistIOError("shape", "fixture must contain at least one sample")
    sequences = [array("f") for _ in range(sample_count)]
    for frame_index, frame in enumerate(frame_first):
        if len(frame) != sample_count:
            raise MnistIOError("shape", "all frame-first slices must have N samples")
        for sample_index, sample in enumerate(frame):
            if len(sample) != 64:
                raise MnistIOError("shape", "each sample must have 64 rows")
            for row in sample:
                if len(row) != 64:
                    raise MnistIOError("shape", "each sample row must have 64 columns")
                for value in row:
                    if type(value) is not int or not 0 <= value <= 255:
                        raise MnistIOError("pixel", "fixture pixels must be uint8 integers")
                    sequences[sample_index].append(value / 255.0)
    return tuple(sequences)
