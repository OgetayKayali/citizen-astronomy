"""Validated image downloads and atomic evidence writes."""
from __future__ import annotations

from contextlib import suppress
from email.utils import parsedate_to_datetime
import hashlib
import random
from photometry_app.core.research_cache import ArchiveCache
import json
import re
import time
from urllib.parse import urlsplit
import warnings
from astropy.io import fits

from photometry_app.core.research_storage import is_disk_full


def write_json(path, value, *, storage=None):
    data = json.dumps(value, allow_nan=False, indent=2).encode("utf8")
    if storage:
        storage.check_free(path.parent, len(data))
    temp = path.with_suffix(".part")
    try:
        temp.write_bytes(data)
        temp.replace(path)
    except OSError:
        with suppress(OSError):
            temp.unlink(missing_ok=True)
        raise


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class ImageArchiveError(ValueError):
    def __init__(self, status, retry_after=None):
        self.status = status
        self.retry_after = retry_seconds(retry_after)
        super().__init__(f"Archive returned HTTP {status}")


def retry_seconds(value):
    if not isinstance(value, str):
        return 0
    value = value.strip()
    if re.fullmatch("[0-9]{1,10}", value):
        return min(int(value), 86400)
    try:
        when = parsedate_to_datetime(value)
        if when.tzinfo:
            return min(86400, max(0, int(when.timestamp() - time.time()) + 1))
    except (ValueError, TypeError, OverflowError, OSError):
        pass
    return 0


def check_length(response, size):
    headers = getattr(response, "headers", {})
    value = headers.get("Content-Length")
    if (isinstance(value, str) and not headers.get("Content-Encoding")
            and (not value.isdecimal() or int(value) != size)):
        raise InvalidArchiveImage("Incomplete archive response")


class InvalidArchiveImage(ValueError):
    """The archive response could not be read as a science image."""


def _image_shape(path, *, require_obsjd):
    # Read the pixels too. A complete header can precede a truncated image.
    # Avoid an mmap retaining the file across retry/cleanup on Windows.
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=fits.verify.VerifyWarning)
            with fits.open(path, memmap=False) as hdus:
                for hdu in hdus:
                    if hdu.is_image and hdu.data is not None and hdu.data.ndim == 2:
                        if hdu.data.size >= 10000 and (not require_obsjd or "OBSJD" in hdu.header):
                            return hdu.data.shape
                        break
    except (ValueError, EOFError, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno is not None:
            raise
        raise InvalidArchiveImage("Unreadable FITS file") from exc
    raise InvalidArchiveImage("Invalid science image")


def download(url, path, session, *, before_write=None, on_retry=None, on_shape=None):
    url_parts = urlsplit(url)
    irsa = url_parts.netloc == "irsa.ipac.caltech.edu" and url_parts.path.startswith("/ibe/data/ztf/products/sci/")
    atlas = (url_parts.netloc == "sbnsurveys.astro.umd.edu"
             and url_parts.path.startswith("/api/images/urn:nasa:pds:gbo.ast.atlas.survey."))
    # Only the primary header plus one requested detector from an NEA manifest.
    decam = re.fullmatch(
        r"https://astroarchive\.noirlab\.edu/api/retrieve/[0-9a-f]{32}/\?hdus=0,(?:[1-9]|[1-6][0-9]|70)",
        url,
    )
    solar = any(
        re.fullmatch(pat, url)
        for pat in (
            r"https://lasco-www\.nrl\.navy\.mil/lz/level_05/[0-9]{6}/c[23]/[0-9]{7,9}\.fts",
            r"https://noaa-nesdis-swfo-ccor-1-pds\.s3\.amazonaws\.com/SWFO/GOES-19/CCOR-1/ccor1-l[23]/[0-9]{4}/[0-9]{2}/[0-9]{2}/CCOR1_[23]_[0-9]{8}T[0-9]{6}_V[0-9]{2}_[A-Z0-9]{1,8}\.fits",
            r"https://umbra\.nascom\.nasa\.gov/punch/[23]/(CNN|CTM|CAM)/[0-9]{4}/[0-9]{2}/[0-9]{2}/PUNCH_L[23]_(CNN|CTM|CAM)_[0-9]{14}_v[0-9a-z]{1,6}\.fits",
            r"https://stereo-ssc\.nascom\.nasa\.gov/pub/ins_data/secchi/L0/[ab]/img/(cor2|hi_1|hi_2)/[0-9]{8}/[0-9]{8}_[0-9]{6}_[a-z0-9]{4}[AB]\.fts",
            r"https://wispr\.nrl\.navy\.mil/data/rel/fits/L3/orbit[0-9]{2}/[0-9]{8}/psp_L3_wispr_[0-9]{8}T[0-9]{6}_V[0-9]{1,2}_[0-9]{4}\.fits",
            r"https://soar\.esac\.esa\.int/soar-sl-tap/data\?product_type=SCIENCE&RETRIEVAL_TYPE=PRODUCT&data_item_id=solo_L2_solohi-[1-4][a-z]{2}_[0-9]{8}T[0-9]{6}",
        )
    )
    if url_parts.scheme != "https" or not (irsa or atlas or decam or solar):
        raise ValueError(url)
    require_obsjd = not atlas and not solar and path.name.endswith("sciimg.fits")
    cache = getattr(session, "archive_cache", None)
    if not isinstance(cache, ArchiveCache):
        cache = None
    if cache and cache.restore(url, path, 80_000_000, before_write):
        try:
            shape = _image_shape(path, require_obsjd=require_obsjd)
        except InvalidArchiveImage:
            path.unlink()
        else:
            if on_shape:
                on_shape(shape)
            return digest(path)
    backoffs = (4, 8, 15, 25)
    for retry in range(len(backoffs) + 1):
        if path.exists():
            raise FileExistsError(path)
        created = False
        try:
            # SSC can take longer than 15 s to establish a connection. Keep
            # the fast first attempt, then allow slow handshakes on retries.
            connect = 35 if retry and url_parts.hostname == "stereo-ssc.nascom.nasa.gov" else 15
            with session.get(url, stream=True, timeout=(connect, 90)) as response:
                response.raise_for_status()
                with path.open("xb") as handle:
                    created = True
                    for chunk in response.iter_content(1024 * 256):
                        if before_write:
                            before_write(handle.tell(), len(chunk))
                        handle.write(chunk)
                        if handle.tell() > 80_000_000:
                            raise ValueError("Oversize product")
                    check_length(response, handle.tell())
            shape = _image_shape(path, require_obsjd=require_obsjd)
            fingerprint = digest(path)
        except Exception as exc:
            if created:
                path.unlink()
            if isinstance(exc, (InterruptedError, PermissionError, FileExistsError, MemoryError)) or is_disk_full(exc):
                raise
            if isinstance(exc, ImageArchiveError) and exc.status not in (408, 429) and exc.status < 500:
                raise
            transient = (
                type(exc).__name__ in (
                    "ConnectionError", "Timeout", "ReadTimeout", "ConnectTimeout",
                    "ChunkedEncodingError", "ProtocolError", "ProxyError",
                )
                or isinstance(exc, (OSError, ImageArchiveError))
            )
            max_retries = len(backoffs) if transient else 2
            minimum = getattr(exc, "retry_after", 0)
            if retry >= max_retries or minimum > 60:
                raise
            if hasattr(session, "close"):
                with suppress(Exception):
                    session.close()
            print("Retrying", type(exc).__name__, flush=True)
            if on_retry:
                on_retry(retry + 2, max_retries + 1)
            delay = max(minimum, backoffs[retry])
            if isinstance(exc, ImageArchiveError) and exc.status in (429, 503):
                delay += random.uniform(0, delay / 4)
            time.sleep(delay)
        else:
            if cache:
                cache.put_file(url, path)
            # Batch compatibility is independent of transfer integrity. Do not
            # repeatedly download a valid image that cannot join this stack.
            if on_shape:
                on_shape(shape)
            return fingerprint
