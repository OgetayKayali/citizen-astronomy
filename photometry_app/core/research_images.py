"""Validated image downloads and atomic evidence writes."""
from __future__ import annotations

from contextlib import suppress
import hashlib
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


def download(url, path, session, *, before_write=None):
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
    backoffs = (4, 8, 15, 25)
    for retry in range(len(backoffs) + 1):
        if path.exists():
            raise FileExistsError(path)
        created = False
        try:
            with session.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with path.open("xb") as handle:
                    created = True
                    for chunk in response.iter_content(1024 * 256):
                        if before_write:
                            before_write(handle.tell(), len(chunk))
                        handle.write(chunk)
                        if handle.tell() > 80_000_000:
                            raise ValueError("Oversize product")
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=fits.verify.VerifyWarning)
                with fits.open(path) as hdus:
                    image = next(hdu for hdu in hdus if hdu.is_image and hdu.data is not None and hdu.data.ndim == 2)
                    if image.data.size < 10000 or (not atlas and not solar and path.name.endswith("sciimg.fits") and "OBSJD" not in image.header):
                        raise ValueError("Invalid science image")
            return digest(path)
        except Exception as exc:
            if created:
                path.unlink()
            msg = str(exc)
            transient = (
                type(exc).__name__ in (
                    "ConnectionError", "Timeout", "ReadTimeout", "ConnectTimeout",
                    "ChunkedEncodingError", "ProtocolError", "ProxyError",
                )
                or (isinstance(exc, OSError) and not is_disk_full(exc))
                or (isinstance(exc, ValueError) and (
                    msg.startswith("Archive returned HTTP 5") or msg.startswith("Archive returned HTTP 429")
                ))
            )
            max_retries = len(backoffs) if transient else 2
            if retry >= max_retries or isinstance(exc, InterruptedError) or is_disk_full(exc):
                raise
            if hasattr(session, "close"):
                with suppress(Exception):
                    session.close()
            print("Retrying", str(exc), flush=True)
            time.sleep(backoffs[min(retry, len(backoffs) - 1)])
