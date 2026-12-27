"""Bounded FITS range reads and celestial WCS shared with the TESS archive worker."""
from __future__ import annotations

import math
from pathlib import Path
from threading import Lock
import time
from typing import Callable

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

_FITS_BLOCK = 2880


def _round_fits(nbytes: int) -> int:
    return ((nbytes + _FITS_BLOCK - 1) // _FITS_BLOCK) * _FITS_BLOCK


def _find_header_end(buf: bytes, start: int = 0) -> int | None:
    """Return byte offset immediately after the 2880-byte block containing END."""
    pos = start
    n = len(buf)
    while pos + 80 <= n:
        block_end = min(pos + _FITS_BLOCK, n)
        for card_pos in range(pos, block_end - 79, 80):
            if buf[card_pos:card_pos + 8] == b"END     ":
                return _round_fits(card_pos + 80 - start) + start
        pos += _FITS_BLOCK
    return None


def _parse_header(raw: bytes) -> fits.Header:
    return fits.Header.fromstring(raw.decode("ascii", errors="replace"))


class ArchiveResponseError(ValueError):
    def __init__(self, status):
        self.status = status
        super().__init__(f"Cube archive returned HTTP {status}")


class ArchiveRangeError(ValueError):
    pass


class _ByteRangeReader:
    """Uniform byte-range reader over HTTPS S3 cubes or local FITS files."""

    def __init__(self, source: str | Path, *, session=None, before_write: Callable | None = None):
        self.source = str(source)
        self.is_http = self.source.startswith(("https://", "http://"))
        self._session = session
        self._before_write = before_write
        self._reserved = 0
        self._budget_lock = Lock()
        self._etag = None
        self._throttle = None

    def read_range(self, start: int, length: int) -> bytes:
        if length <= 0:
            return b""
        if self._before_write is not None:
            # Concurrent tile rows must count in-flight ranges against the same
            # batch limit. Keep the network reads themselves parallel.
            with self._budget_lock:
                self._before_write(self._reserved, length)
                self._reserved += length
        if not self.is_http:
            with open(self.source, "rb") as fh:
                fh.seek(start)
                data = fh.read(length)
            if len(data) != length:
                raise ValueError(f"Short read from local cube ({len(data)} < {length})")
            return data
        import requests
        sess = self._session or requests
        end = start + length - 1
        # Fetch a fresh header for each cube. Never reuse ranges across versions.
        options = getattr(sess, "__dict__", {})
        cache = options.get("archive_cache")
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        def key(tag):
            return f"{self.source}\n{tag}\n{start}:{length}"
        tag = self._etag
        if tag:
            headers["If-Match"] = tag
            if cache:
                data = cache.read_bytes(key(tag), length)
                if data is not None:
                    return data
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                if self._throttle:
                    raise self._throttle
                # A full FFI cube can exceed 400 GB. Check the response before
                # reading any bytes, including when a proxy ignores Range.
                with sess.get(
                    self.source,
                    headers=headers,
                    timeout=(15, 90), allow_redirects=False, stream=True,
                ) as resp:
                    if resp.status_code == 206:
                        if not resp.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                            raise ArchiveRangeError("Unexpected byte range in TESS response")
                        data = resp.raw.read(length + 1)
                        if len(data) != length:
                            if len(data) < length and attempt < 3:
                                time.sleep(0.5 * (2 ** attempt))
                                continue
                            raise ArchiveRangeError(f"Unexpected range length ({len(data)} != {length})")
                        etag = resp.headers.get("ETag", "")
                        with self._budget_lock:
                            if self._etag and etag != self._etag:
                                raise ArchiveRangeError("TESS cube version changed")
                            if isinstance(etag, str) and len(etag) > 2 and etag.startswith('"') and etag.endswith('"'):
                                self._etag = etag
                        if cache and self._etag:
                            cache.put_bytes(key(self._etag), data)
                        return data
                    error = ArchiveResponseError(resp.status_code)
                    parse = options.get("retry_seconds")
                    error.retry_after = parse(resp.headers.get("Retry-After")) if parse else 0
                    if resp.status_code in (408, 429, 500, 502, 503, 504):
                        if error.retry_after or resp.status_code == 429:
                            # Stop queued parallel rows as soon as the provider throttles us.
                            self._throttle = error
                        elif attempt < 3:
                            time.sleep(0.5 * (2 ** attempt))
                            continue
                    raise error
            except Exception as exc:
                last_exc = exc
                if attempt < 3 and not isinstance(exc, (ValueError, InterruptedError, MemoryError)):
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                raise
        raise RuntimeError(f"Range fetch failed: {last_exc}")


def _read_header_at(reader: _ByteRangeReader, offset: int, initial_bytes: int = 11520) -> tuple[fits.Header, int, bytes]:
    buf = reader.read_range(offset, initial_bytes)
    end = _find_header_end(buf, 0)
    while end is None:
        if len(buf) > 576_000:
            raise ValueError("Oversize FITS header in TESS cube")
        extra = reader.read_range(offset + len(buf), 11520)
        buf += extra
        end = _find_header_end(buf, 0)
    raw = buf[:end]
    return _parse_header(raw), offset + end, raw


def _wcs_from_row_or_header(row, names: set[str], hdu1_hdr: fits.Header) -> WCS:
    """Build celestial 2D WCS from cadence metadata table row or HDU1 header."""
    hdr = fits.Header()
    wcs_keys = (
        "CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
        "CD1_1", "CD1_2", "CD2_1", "CD2_2", "PC1_1", "PC1_2", "PC2_1", "PC2_2",
        "CDELT1", "CDELT2", "WCSAXES", "RADESYS", "EQUINOX",
    )
    use_row = all(k in names for k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2"))
    if use_row:
        for k in wcs_keys:
            if k in names:
                val = row[k]
                if isinstance(val, (bytes, np.bytes_)):
                    val = val.decode("ascii", errors="ignore").strip()
                elif isinstance(val, np.generic):
                    val = val.item()
                if isinstance(val, str):
                    val = val.strip()
                if val is not None and (not isinstance(val, float) or math.isfinite(val)):
                    hdr[k] = val
        # Optional SIP forward & inverse distortion coefficients if stored in table
        for prefix in ("A", "B", "AP", "BP"):
            order_key = f"{prefix}_ORDER"
            if order_key in names:
                order = int(row[order_key])
                # Early TESS cubes (including sector 1) use ninth-order
                # distortion. Dropping the polynomial misplaces whole cutouts.
                if order > 9:
                    raise ValueError(f"Unsupported TESS {prefix} SIP order {order}")
                if 1 <= order <= 9:
                    hdr[order_key] = order
                    for p in range(order + 1):
                        for q in range(order + 1 - p):
                            ck = f"{prefix}_{p}_{q}"
                            if ck in names:
                                cv = float(row[ck])
                                if math.isfinite(cv):
                                    hdr[ck] = cv
        if "CTYPE1" not in hdr:
            hdr["CTYPE1"] = "RA---TAN"
            hdr["CTYPE2"] = "DEC--TAN"
    else:
        for k in wcs_keys:
            if k in hdu1_hdr:
                hdr[k] = hdu1_hdr[k]
    w = WCS(hdr).celestial
    if not w.is_celestial or w.pixel_n_dim != 2:
        raise ValueError("Invalid celestial WCS in TESS FFI cube")
    return w
