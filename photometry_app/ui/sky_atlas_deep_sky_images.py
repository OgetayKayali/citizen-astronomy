"""Registered texture footprints, clockwise from the top-left image edge (ICRS)."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import threading
import zipfile

from photometry_app.core import sky_atlas_m42_texture as orion


DESI_NGC_ARCHIVE_FILENAME = "sky_atlas_desi_ngc.zip"
DESI_NGC_MANIFEST_MEMBER = "manifest.json"


@dataclass(frozen=True)
class DeepSkyImageCredit:
    """Attribution / copyright metadata displayed for a Sky Atlas photographic image."""

    label: str
    url: str
    prefix: str = ""
    suffix: str = ""
    license_label: str = ""
    license_url: str = ""


@dataclass(frozen=True)
class DeepSkyImage:
    filename: str
    corners: tuple[tuple[float, float], ...]
    # A packed texture has a logical sky frame and pairs of destination/source rects.
    frame_size: tuple[int, int] | None = None
    patches: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = ()
    credit: DeepSkyImageCredit | None = None
    archive: str | None = None


KAY_OGETAY_CREDIT = DeepSkyImageCredit(
    label="Kay Ogetay",
    url="https://app.astrobin.com/u/OgetayKayali",
    prefix="© ",
)

DESI_LEGACY_SURVEYS_CREDIT = DeepSkyImageCredit(
    label="DESI Legacy Imaging Surveys",
    url="https://www.legacysurvey.org/acknowledgment/",
    suffix=" · Legacy Surveys / D. Lang (Perimeter Institute)",
    license_label="CC BY 4.0",
    license_url="https://creativecommons.org/licenses/by/4.0/",
)


_HORSEHEAD = DeepSkyImage(
    "horsehead.jpg",
    (
        # Cropped field edges from the TAN fit to 523 Tycho-2 stars (1.03 arcsec median residual).
        (84.113261, -1.270747),
        (84.378515, -4.060786),
        (86.208120, -3.886029),
        (85.939050, -1.096200),
    ),
    credit=KAY_OGETAY_CREDIT,
)

_LAGOON = DeepSkyImage(
    "m8_lagoon.jpg",
    (
        # Cropped TAN field fitted to 1,641 Tycho-2 matches (2.19 arcsec median residual).
        (272.359107, -25.069695),
        (272.132903, -22.413504),
        (270.023595, -22.549190),
        (270.205455, -25.208676),
    ),
    credit=KAY_OGETAY_CREDIT,
)

_M21 = DeepSkyImage(
    "m21_cluster.jpg",
    (
        # Native 512-pixel crop of the stars-only layer on the Lagoon plate solution.
        (271.310525, -22.691598),
        (271.276560, -22.250093),
        (270.799453, -22.280706),
        (270.831781, -22.722331),
    ),
    credit=KAY_OGETAY_CREDIT,
)

_M31 = DeepSkyImage(
    "m31_andromeda.jpg",
    (
        # TAN fit to 395 Tycho-2 stars, 1.16 arcsec median residual. Corners include
        # the rotation and crop used by prepare_m31_atlas_texture.py.
        (9.755614, 39.336318),
        (13.007075, 42.375882),
        (11.409535, 43.342443),
        (8.185729, 40.258661),
    ),
    credit=KAY_OGETAY_CREDIT,
)

_M33 = DeepSkyImage(
    "m33_triangulum.jpg",
    (
        # Cropped TAN field fitted to 132 Tycho-2 stars, 0.44 arcsec median residual.
        (22.801746, 31.358012),
        (22.953204, 29.900097),
        (24.152779, 29.986713),
        (24.019438, 31.445937),
    ),
    credit=KAY_OGETAY_CREDIT,
)

_M42 = DeepSkyImage(
    "m42_nebula.jpg",
    (
        # TAN fit to 353 Tycho-2 stars, 0.85 arcsec median residual.
        (85.152469, -7.380929),
        (84.918633, -3.765747),
        (82.376735, -3.923142),
        (82.595420, -7.539054),
    ),
    orion.FRAME_SIZE,
    (
        ((0, 0, *orion.FRAME_SIZE), (0, 0, *orion.DUST_SIZE)),
        (orion.CORE_RECT, (0, orion.CORE_STRIP_Y, *orion.CORE_RECT[2:])),
    ),
    credit=KAY_OGETAY_CREDIT,
)

_CURATED_DEEP_SKY_IMAGES: dict[tuple[str, str], DeepSkyImage] = {
    ("Messier", "M8"): _LAGOON,
    ("Messier", "M20"): _LAGOON,
    ("NGC", "NGC 6523"): _LAGOON,
    ("NGC", "NGC 6514"): _LAGOON,
    ("Messier", "M21"): _M21,
    ("NGC", "NGC 6531"): _M21,
    ("Barnard", "Barnard 33"): _HORSEHEAD,
    ("NGC", "NGC 2024"): _HORSEHEAD,
    ("Messier", "M31"): _M31,
    ("Messier", "M32"): _M31,
    ("Messier", "M110"): _M31,
    ("NGC", "NGC 224"): _M31,
    ("NGC", "NGC 221"): _M31,
    ("NGC", "NGC 205"): _M31,
    ("Messier", "M33"): _M33,
    ("NGC", "NGC 598"): _M33,
    ("Messier", "M42"): _M42,
    ("Messier", "M43"): _M42,
    ("NGC", "NGC 1976"): _M42,
    ("NGC", "NGC 1982"): _M42,
}

_ARCHIVE_LOCK = threading.Lock()
_OPEN_ARCHIVES: dict[Path, zipfile.ZipFile] = {}


def _data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data"


def load_desi_ngc_images(data_dir: Path | None = None) -> dict[tuple[str, str], DeepSkyImage]:
    """Load registered DESI Legacy Imaging Surveys NGC galaxy textures from the packaged archive."""
    root = data_dir or _data_dir()
    archive_path = root / DESI_NGC_ARCHIVE_FILENAME
    if not archive_path.is_file():
        return {}
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            payload = json.loads(zf.read(DESI_NGC_MANIFEST_MEMBER).decode("utf-8"))
    except (OSError, KeyError, zipfile.BadZipFile, json.JSONDecodeError):
        return {}

    mapping: dict[tuple[str, str], DeepSkyImage] = {}
    for entry in payload.get("objects", ()):
        filename = str(entry.get("filename") or "").strip()
        raw_corners = entry.get("corners")
        raw_keys = entry.get("keys")
        if not filename or not raw_corners or len(raw_corners) != 4 or not raw_keys:
            continue
        corners = tuple((float(ra), float(dec)) for ra, dec in raw_corners)
        asset = DeepSkyImage(
            filename=filename,
            corners=corners,
            credit=DESI_LEGACY_SURVEYS_CREDIT,
            archive=DESI_NGC_ARCHIVE_FILENAME,
        )
        for pair in raw_keys:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            catalog, name = str(pair[0]).strip(), str(pair[1]).strip()
            if catalog and name:
                mapping[(catalog, name)] = asset
    return mapping


def _build_deep_sky_images(data_dir: Path | None = None) -> dict[tuple[str, str], DeepSkyImage]:
    # Curated photographic textures always take precedence over survey cutouts.
    combined = load_desi_ngc_images(data_dir)
    combined.update(_CURATED_DEEP_SKY_IMAGES)
    return combined


DEEP_SKY_IMAGES: dict[tuple[str, str], DeepSkyImage] = _build_deep_sky_images()
IMAGE_CATALOGS: frozenset[str] = frozenset(catalog for catalog, _ in DEEP_SKY_IMAGES)


def reload_deep_sky_images(data_dir: Path | None = None) -> None:
    """Refresh DEEP_SKY_IMAGES from disk (used after generating or updating archives in-process)."""
    global IMAGE_CATALOGS
    with _ARCHIVE_LOCK:
        for zf in _OPEN_ARCHIVES.values():
            try:
                zf.close()
            except Exception:
                pass
        _OPEN_ARCHIVES.clear()
    DEEP_SKY_IMAGES.clear()
    DEEP_SKY_IMAGES.update(_build_deep_sky_images(data_dir))
    IMAGE_CATALOGS = frozenset(catalog for catalog, _ in DEEP_SKY_IMAGES)


def deep_sky_image_for_object(sky_object: object | None) -> DeepSkyImage | None:
    """Return the registered DeepSkyImage covering sky_object, if any."""
    if sky_object is None:
        return None
    catalog = getattr(sky_object, "catalog", None)
    if catalog not in IMAGE_CATALOGS:
        return None
    name = getattr(sky_object, "name", "")
    aliases = getattr(sky_object, "aliases", ())
    for candidate in (name, *aliases):
        asset = DEEP_SKY_IMAGES.get((catalog, candidate))
        if asset is not None:
            return asset
    return None


def load_deep_sky_image_bytes(asset: DeepSkyImage, data_dir: Path | None = None) -> bytes | None:
    """Read raw encoded image bytes for a loose or archive-backed DeepSkyImage."""
    root = data_dir or _data_dir()
    if asset.archive:
        archive_path = (root / asset.archive).resolve()
        if not archive_path.is_file():
            return None
        with _ARCHIVE_LOCK:
            zf = _OPEN_ARCHIVES.get(archive_path)
            if zf is None:
                try:
                    zf = zipfile.ZipFile(archive_path, "r")
                except (OSError, zipfile.BadZipFile):
                    return None
                _OPEN_ARCHIVES[archive_path] = zf
            try:
                return zf.read(asset.filename)
            except (OSError, KeyError, zipfile.BadZipFile):
                return None
    path = root / asset.filename
    try:
        return path.read_bytes() if path.is_file() else None
    except OSError:
        return None


def format_deep_sky_image_credit_html(asset: DeepSkyImage | None) -> str:
    """Format rich-text HTML attribution for the Sky Atlas selected-object card."""
    credit = asset.credit if asset is not None else None
    if credit is None:
        return ""
    link = (
        f'<a style="color:#91dbe8" href="{escape(credit.url, quote=True)}">'
        f"{escape(credit.label)}</a>"
    )
    parts = [f"Image credit: {escape(credit.prefix)}{link}{escape(credit.suffix)}"]
    if credit.license_label:
        if credit.license_url:
            parts.append(
                f' (<a style="color:#91dbe8" href="{escape(credit.license_url, quote=True)}">'
                f"{escape(credit.license_label)}</a>)"
            )
        else:
            parts.append(f" ({escape(credit.license_label)})")
    return "".join(parts)
