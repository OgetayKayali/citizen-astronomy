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
    if url_parts.scheme != "https" or not (irsa or atlas or decam):
        raise ValueError(url)
    for retry in range(3):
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
                    if image.data.size < 10000 or (not atlas and path.name.endswith("sciimg.fits") and "OBSJD" not in image.header):
                        raise ValueError("Invalid science image")
            return digest(path)
        except Exception as exc:
            if created:
                path.unlink()
            if retry == 2 or isinstance(exc, InterruptedError) or is_disk_full(exc):
                raise
            print("Retrying", str(exc), flush=True)
            time.sleep(5 * (retry+1))
