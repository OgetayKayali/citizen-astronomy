"""Shared mirror failover and archive fallback helpers for external astronomy services.

Centralizes mirror selection for CDS-hosted services (SIMBAD, VizieR, HiPS2FITS)
plus independent archive fallbacks (ESA Gaia DR3 TAP) so every CAst mode stays
functional when primary Strasbourg endpoints are unavailable.
"""
from __future__ import annotations

import csv
from io import StringIO
import math
import threading
import time
from typing import Any, Callable, Sequence
from urllib.parse import parse_qs, quote_plus, urlsplit, urlunsplit

import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.exceptions import TableParseError
from astroquery.simbad import Simbad, conf as simbad_conf
from astroquery.vizier import Vizier, conf as vizier_conf
import requests

from photometry_app.core.models import CatalogStar

try:
    from pyvo.dal.exceptions import DALError, DALFormatError, DALServiceError
except Exception:  # pragma: no cover - pyvo is installed with astroquery
    DALError = ()  # type: ignore[assignment]
    DALFormatError = ()  # type: ignore[assignment]
    DALServiceError = ()  # type: ignore[assignment]


SIMBAD_PRIMARY_SERVER = "simbad.cds.unistra.fr"
SIMBAD_MIRROR_SERVERS: tuple[str, ...] = (
    "simbad.harvard.edu",
    "simbad.idia.ac.za",
)

VIZIER_PRIMARY_SERVER = "vizier.cds.unistra.fr"
VIZIER_MIRROR_SERVERS: tuple[str, ...] = (
    "vizier.cfa.harvard.edu",
    "vizier.idia.ac.za",
)

HIPS2FITS_PRIMARY_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
HIPS2FITS_MIRROR_URLS: tuple[str, ...] = (
    "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits",
)

ESA_GAIA_DR3_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
MAST_PANSTARRS_DR2_URL = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.json"
SKYMAPPER_DR4_TAP_URL = "https://api.skymapper.nci.org.au/public/tap/sync"
NOIRLAB_DES_TAP_URL = "https://datalab.noirlab.edu/tap/sync"

FAILOVER_HTTP_STATUSES = frozenset({403, 404, 408, 429, 500, 502, 503, 504})

_DEFAULT_MIRROR_COOLDOWN_SECONDS = 300.0
_DEFAULT_PREFERENCE_TTL_SECONDS = 900.0
_SIMBAD_REGISTER_LOCK = threading.Lock()
_HTTP_USER_AGENT = "CitizenAstronomy/service-mirrors"


class MirrorPool:
    """Thread-safe mirror ordering with failure cooldown and sticky working host."""

    def __init__(
        self,
        default_primary: str,
        mirrors: Sequence[str],
        *,
        cooldown_seconds: float = _DEFAULT_MIRROR_COOLDOWN_SECONDS,
        preference_ttl_seconds: float = _DEFAULT_PREFERENCE_TTL_SECONDS,
    ) -> None:
        self._default_primary = str(default_primary).strip()
        self._mirrors = tuple(str(item).strip() for item in mirrors if str(item).strip())
        self._cooldown_seconds = float(cooldown_seconds)
        self._preference_ttl_seconds = float(preference_ttl_seconds)
        self._lock = threading.Lock()
        self._preferred: str | None = None
        self._preferred_at: float = 0.0
        self._failed_until: dict[str, float] = {}

    def reset(self) -> None:
        with self._lock:
            self._preferred = None
            self._preferred_at = 0.0
            self._failed_until.clear()

    def _active_preferred_unlocked(self, now: float) -> str | None:
        if self._preferred is None:
            return None
        if now - self._preferred_at > self._preference_ttl_seconds:
            self._preferred = None
            return None
        if self._failed_until.get(self._preferred, 0.0) > now:
            return None
        return self._preferred

    def preferred(self, primary: str | None = None) -> str:
        now = time.monotonic()
        with self._lock:
            sticky = self._active_preferred_unlocked(now)
            if sticky is not None:
                return sticky
        return str(primary or self._default_primary).strip() or self._default_primary

    def has_active_preference(self) -> bool:
        now = time.monotonic()
        with self._lock:
            return self._active_preferred_unlocked(now) is not None

    def candidates(
        self,
        primary: str | None = None,
        *,
        preferred: str | None = None,
        include_sticky: bool = True,
    ) -> tuple[str, ...]:
        now = time.monotonic()
        resolved_primary = str(primary or self._default_primary).strip() or self._default_primary
        with self._lock:
            sticky = self._active_preferred_unlocked(now) if include_sticky else None
            failed = {
                host for host, until in self._failed_until.items() if until > now
            }

        raw_order: list[str] = []
        for item in (preferred, sticky, resolved_primary, *self._mirrors, self._default_primary):
            value = str(item or "").strip()
            if value and value not in raw_order:
                raw_order.append(value)

        healthy = [host for host in raw_order if host not in failed]
        demoted = [host for host in raw_order if host in failed]
        return tuple(healthy + demoted)

    def record_success(self, server: str) -> None:
        value = str(server or "").strip()
        if not value:
            return
        now = time.monotonic()
        with self._lock:
            self._preferred = value
            self._preferred_at = now
            self._failed_until.pop(value, None)

    def record_failure(self, server: str) -> None:
        value = str(server or "").strip()
        if not value:
            return
        now = time.monotonic()
        with self._lock:
            self._failed_until[value] = now + self._cooldown_seconds
            if self._preferred == value:
                self._preferred = None
                self._preferred_at = 0.0


SIMBAD_MIRRORS = MirrorPool(SIMBAD_PRIMARY_SERVER, SIMBAD_MIRROR_SERVERS)
VIZIER_MIRRORS = MirrorPool(VIZIER_PRIMARY_SERVER, VIZIER_MIRROR_SERVERS)
HIPS2FITS_MIRRORS = MirrorPool(HIPS2FITS_PRIMARY_URL, HIPS2FITS_MIRROR_URLS)


def reset_service_mirrors() -> None:
    """Reset sticky mirror state (intended for tests and diagnostics)."""
    SIMBAD_MIRRORS.reset()
    VIZIER_MIRRORS.reset()
    HIPS2FITS_MIRRORS.reset()


def simbad_server_candidates(
    primary: str | None = None,
    *,
    preferred: str | None = None,
    include_sticky: bool = True,
) -> tuple[str, ...]:
    resolved_primary = primary or getattr(simbad_conf, "server", SIMBAD_PRIMARY_SERVER)
    return SIMBAD_MIRRORS.candidates(resolved_primary, preferred=preferred, include_sticky=include_sticky)


def vizier_server_candidates(
    primary: str | None = None,
    *,
    preferred: str | None = None,
    include_sticky: bool = True,
) -> tuple[str, ...]:
    resolved_primary = primary or getattr(vizier_conf, "server", VIZIER_PRIMARY_SERVER)
    return VIZIER_MIRRORS.candidates(resolved_primary, preferred=preferred, include_sticky=include_sticky)


def hips2fits_url_candidates(
    primary: str | None = None,
    *,
    preferred: str | None = None,
    include_sticky: bool = True,
) -> tuple[str, ...]:
    return HIPS2FITS_MIRRORS.candidates(
        primary or HIPS2FITS_PRIMARY_URL,
        preferred=preferred,
        include_sticky=include_sticky,
    )


def simbad_web_host() -> str:
    """Return the active SIMBAD hostname for browser links."""
    return SIMBAD_MIRRORS.preferred(getattr(simbad_conf, "server", SIMBAD_PRIMARY_SERVER))


def vizier_web_host() -> str:
    """Return the active VizieR hostname for browser links."""
    return VIZIER_MIRRORS.preferred(getattr(vizier_conf, "server", VIZIER_PRIMARY_SERVER))


def register_simbad_mirror(server: str) -> None:
    """Ensure astroquery.simbad.conf.servers_list accepts official mirrors like IDIA."""
    host = str(server or "").strip()
    if not host:
        return
    with _SIMBAD_REGISTER_LOCK:
        servers_list = getattr(simbad_conf, "servers_list", None)
        if isinstance(servers_list, list) and host not in servers_list:
            servers_list.append(host)


def _apply_session_default_timeout(session: object, timeout_seconds: float) -> None:
    """Ensure pyvo/astroquery TAP requests cannot hang without an HTTP timeout."""
    if not isinstance(session, requests.Session):
        return
    read_timeout = max(1.0, float(timeout_seconds))
    connect_timeout = min(8.0, read_timeout)
    default_timeout = (connect_timeout, read_timeout)
    if getattr(session, "_cast_default_timeout", None) == default_timeout:
        return
    original_request = getattr(session, "_cast_original_request", session.request)

    def _request_with_timeout(method: str, url: str, *args: Any, **kwargs: Any) -> requests.Response:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = default_timeout
        return original_request(method, url, *args, **kwargs)

    session._cast_original_request = original_request  # type: ignore[attr-defined]
    session._cast_default_timeout = default_timeout  # type: ignore[attr-defined]
    session.request = _request_with_timeout  # type: ignore[method-assign]


def configure_simbad_client(
    simbad: Any,
    *,
    server: str,
    timeout_seconds: float = 20.0,
    row_limit: int | None = None,
) -> Any:
    """Configure server, session timeout, and limits BEFORE add_votable_fields."""
    register_simbad_mirror(server)
    try:
        simbad.server = server
    except ValueError:
        register_simbad_mirror(server)
        try:
            simbad.server = server
        except Exception:
            if hasattr(simbad, "_server"):
                simbad._server = server
    except Exception:
        pass

    _apply_session_default_timeout(getattr(simbad, "_session", None), timeout_seconds)
    try:
        simbad.TIMEOUT = max(1, int(round(float(timeout_seconds))))
    except Exception:
        pass
    if row_limit is not None:
        try:
            simbad.ROW_LIMIT = int(row_limit)
        except Exception:
            pass
    return simbad


def is_vizier_empty_parse_error(error: str | BaseException) -> bool:
    text = " ".join(str(error).split()).casefold()
    return (
        "failed to parse vizier" in text
        or "table_parse_error" in text
        or ("expecting value" in text and "column 1" in text)
    )


def is_vizier_failover_error(error: BaseException) -> bool:
    if isinstance(error, (requests.ConnectionError, requests.Timeout, TableParseError, TimeoutError, OSError)):
        return True
    if isinstance(error, requests.HTTPError):
        response = getattr(error, "response", None)
        if response is None:
            return True
        return int(response.status_code) in FAILOVER_HTTP_STATUSES
    if isinstance(error, requests.RequestException):
        return True
    if isinstance(error, ValueError) and is_vizier_empty_parse_error(error):
        return True
    return False


def is_simbad_failover_error(error: BaseException) -> bool:
    if DALServiceError and isinstance(error, (DALServiceError, DALFormatError)):
        return True
    if DALError and isinstance(error, DALError):
        text = str(error).casefold()
        if any(token in text for token in ("404", "500", "502", "503", "504", "403", "429", "capabilities", "unavailable", "timeout", "connection")):
            return True
    if isinstance(error, (requests.ConnectionError, requests.Timeout, TableParseError, TimeoutError, OSError)):
        return True
    if isinstance(error, requests.HTTPError):
        response = getattr(error, "response", None)
        if response is None:
            return True
        return int(response.status_code) in FAILOVER_HTTP_STATUSES
    if isinstance(error, requests.RequestException):
        return True
    text = str(error).casefold()
    if any(
        token in text
        for token in (
            "capabilities endpoint",
            "404 not found",
            "502 bad gateway",
            "503 service unavailable",
            "504 gateway",
            "connection refused",
            "timed out",
            "failed to resolve",
            "name resolution",
            "parse votable",
            "not well-formed",
            "syntax error",
        )
    ):
        return True
    return False


def query_simbad_with_fallback(
    query_fn: Callable[[Any], Any],
    *,
    simbad_cls: Any = None,
    votable_fields: Sequence[str] = (),
    row_limit: int | None = None,
    timeout_seconds: float = 20.0,
    primary_server: str | None = None,
    preferred_server: str | None = None,
    include_sticky: bool = True,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[Any, str]:
    """Run a SIMBAD query across Strasbourg, Harvard, and IDIA mirrors.

    Configures ``simbad.server`` before ``add_votable_fields`` because modern
    astroquery SIMBAD queries ``/sim-tap/capabilities`` during field setup.
    """
    factory = Simbad if simbad_cls is None else simbad_cls
    servers = simbad_server_candidates(
        primary_server,
        preferred=preferred_server,
        include_sticky=include_sticky,
    )
    last_error: BaseException | None = None
    for index, server in enumerate(servers):
        if cancel_check is not None:
            cancel_check()
        try:
            simbad = factory()
            configure_simbad_client(
                simbad,
                server=server,
                timeout_seconds=timeout_seconds,
                row_limit=row_limit,
            )
            if votable_fields:
                simbad.add_votable_fields(*votable_fields)
            result = query_fn(simbad)
        except Exception as exc:
            last_error = exc
            is_last = index == len(servers) - 1
            if not is_simbad_failover_error(exc) or is_last:
                if is_simbad_failover_error(exc):
                    SIMBAD_MIRRORS.record_failure(server)
                raise
            SIMBAD_MIRRORS.record_failure(server)
            continue
        SIMBAD_MIRRORS.record_success(server)
        return result, server
    assert last_error is not None
    raise last_error


def query_simbad_tap_json(
    adql_query: str,
    *,
    maxrec: int,
    timeout: tuple[float, float] | float = (5, 20),
    headers: dict[str, str] | None = None,
    http_get: Callable[..., requests.Response] | None = None,
    primary_server: str | None = None,
    include_sticky: bool = True,
) -> tuple[dict[str, Any], str]:
    """Query SIMBAD TAP sync JSON endpoint with automatic mirror failover."""
    getter = requests.get if http_get is None else http_get
    servers = simbad_server_candidates(primary_server, include_sticky=include_sticky)
    request_headers = dict(headers) if headers is not None else {"User-Agent": _HTTP_USER_AGENT}
    params = {
        "request": "doQuery",
        "lang": "adql",
        "format": "json",
        "query": adql_query,
        "MAXREC": int(maxrec),
    }
    last_error: BaseException | None = None
    for index, server in enumerate(servers):
        endpoint = f"https://{server}/simbad/sim-tap/sync"
        try:
            response = getter(endpoint, params=params, headers=request_headers, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or "metadata" not in payload or "data" not in payload:
                raise ValueError(f"Unexpected SIMBAD TAP JSON payload from {server}")
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            last_error = exc
            is_last = index == len(servers) - 1
            failover = (
                isinstance(exc, (requests.RequestException, ValueError, KeyError, TypeError))
                and (
                    not isinstance(exc, requests.HTTPError)
                    or getattr(exc, "response", None) is None
                    or int(exc.response.status_code) in FAILOVER_HTTP_STATUSES
                )
            )
            if failover:
                SIMBAD_MIRRORS.record_failure(server)
            if not failover or is_last:
                raise
            continue
        SIMBAD_MIRRORS.record_success(server)
        return payload, server
    assert last_error is not None
    raise last_error


def _build_vizier_client(
    vizier_cls: Any,
    *,
    server: str,
    columns: list[str],
    row_limit: int,
    column_filters: dict[str, str] | None = None,
    timeout_seconds: float | None = None,
    pass_timeout_kwarg: bool = False,
) -> Any:
    kwargs: dict[str, Any] = {
        "vizier_server": server,
        "columns": columns,
        "row_limit": row_limit,
    }
    if column_filters is not None:
        kwargs["column_filters"] = column_filters
    if pass_timeout_kwarg and timeout_seconds is not None:
        kwargs["timeout"] = timeout_seconds
    vizier = vizier_cls(**kwargs)
    if row_limit == -1:
        try:
            vizier.ROW_LIMIT = -1
        except Exception:
            pass
    if timeout_seconds is not None and not pass_timeout_kwarg:
        try:
            vizier.TIMEOUT = max(1, int(round(float(timeout_seconds))))
        except Exception:
            pass
    return vizier


def query_vizier_region_with_fallback(
    center: SkyCoord,
    radius: u.Quantity,
    catalog: str,
    *,
    columns: Sequence[str],
    row_limit: int = -1,
    column_filters: dict[str, str] | None = None,
    timeout_seconds: float | None = None,
    vizier_cls: Any = None,
    primary_server: str | None = None,
    preferred_server: str | None = None,
    include_sticky: bool = True,
    pass_timeout_kwarg: bool = False,
    pass_column_filters_kwarg: bool = True,
) -> tuple[Any, str]:
    """Query VizieR query_region across Strasbourg, Harvard, and IDIA mirrors."""
    factory = Vizier if vizier_cls is None else vizier_cls
    servers = vizier_server_candidates(
        primary_server,
        preferred=preferred_server,
        include_sticky=include_sticky,
    )
    filters_arg = (column_filters or {}) if pass_column_filters_kwarg else column_filters
    last_error: BaseException | None = None
    for index, server in enumerate(servers):
        vizier = _build_vizier_client(
            factory,
            server=server,
            columns=list(columns),
            row_limit=row_limit,
            column_filters=filters_arg,
            timeout_seconds=timeout_seconds,
            pass_timeout_kwarg=pass_timeout_kwarg,
        )
        try:
            tables = vizier.query_region(center, radius=radius, catalog=catalog)
            # Astroquery returns None for HTML (e.g. an outage notice) and an empty TableList for no matches.
            if tables is None:
                raise TableParseError(f"{server} returned no VizieR table response for {catalog}.")
        except Exception as exc:
            last_error = exc
            is_last = index == len(servers) - 1
            failover = is_vizier_failover_error(exc)
            if failover:
                VIZIER_MIRRORS.record_failure(server)
            if not failover or is_last:
                raise
            continue
        VIZIER_MIRRORS.record_success(server)
        return tables, server
    assert last_error is not None
    raise last_error


def query_vizier_constraints_with_fallback(
    catalog: str,
    *,
    columns: Sequence[str],
    row_limit: int = -1,
    timeout_seconds: float | None = None,
    require_non_empty: bool = False,
    vizier_cls: Any = None,
    primary_server: str | None = None,
    preferred_server: str | None = None,
    include_sticky: bool = True,
    pass_timeout_kwarg: bool = True,
    **constraints: str,
) -> tuple[Any, str, list[str]]:
    """Query VizieR query_constraints across all mirrors; returns (tables, server, failures)."""
    factory = Vizier if vizier_cls is None else vizier_cls
    servers = vizier_server_candidates(
        primary_server,
        preferred=preferred_server,
        include_sticky=include_sticky,
    )
    failures: list[str] = []
    last_error: BaseException | None = None
    for index, server in enumerate(servers):
        vizier = _build_vizier_client(
            factory,
            server=server,
            columns=list(columns),
            row_limit=row_limit,
            column_filters=None,
            timeout_seconds=timeout_seconds,
            pass_timeout_kwarg=pass_timeout_kwarg,
        )
        try:
            result = vizier.query_constraints(catalog=catalog, **constraints)
            if result is None:
                raise TableParseError(f"{server} returned no VizieR table response for {catalog}.")
            if require_non_empty and (not result or len(result[0]) == 0):
                failures.append(f"{server}: empty response")
                VIZIER_MIRRORS.record_failure(server)
                if index == len(servers) - 1:
                    raise TableParseError("; ".join(failures))
                continue
        except Exception as exc:
            last_error = exc
            failures.append(f"{server}: {exc}")
            is_last = index == len(servers) - 1
            failover = is_vizier_failover_error(exc)
            if failover:
                VIZIER_MIRRORS.record_failure(server)
            if not failover or is_last:
                if require_non_empty and failures:
                    raise TableParseError("; ".join(failures)) from exc
                raise
            continue
        VIZIER_MIRRORS.record_success(server)
        return result, server, failures
    assert last_error is not None
    raise last_error


def get_vizier_catalogs_with_fallback(
    catalog: str,
    *,
    columns: Sequence[str],
    row_limit: int = -1,
    timeout_seconds: float | None = None,
    require_non_empty: bool = False,
    vizier_cls: Any = None,
    primary_server: str | None = None,
    preferred_server: str | None = None,
    include_sticky: bool = True,
    pass_timeout_kwarg: bool = True,
) -> tuple[Any, str]:
    """Download a full VizieR catalog across Strasbourg, Harvard, and IDIA mirrors."""
    factory = Vizier if vizier_cls is None else vizier_cls
    servers = vizier_server_candidates(
        primary_server,
        preferred=preferred_server,
        include_sticky=include_sticky,
    )
    last_error: BaseException | None = None
    for index, server in enumerate(servers):
        vizier = _build_vizier_client(
            factory,
            server=server,
            columns=list(columns),
            row_limit=row_limit,
            column_filters=None,
            timeout_seconds=timeout_seconds,
            pass_timeout_kwarg=pass_timeout_kwarg,
        )
        try:
            result = vizier.get_catalogs(catalog)
            if result is None or (require_non_empty and len(result) == 0):
                raise TableParseError(f"{server} returned no VizieR catalog response for {catalog}.")
        except Exception as exc:
            last_error = exc
            is_last = index == len(servers) - 1
            failover = is_vizier_failover_error(exc)
            if failover:
                VIZIER_MIRRORS.record_failure(server)
            if not failover or is_last:
                raise
            continue
        VIZIER_MIRRORS.record_success(server)
        return result, server
    assert last_error is not None
    raise last_error


def query_vizier_votable_http(
    params: dict[str, Any],
    *,
    timeout: tuple[float, float] | float = (5, 20),
    http_get: Callable[..., requests.Response] | None = None,
    primary_server: str | None = None,
    preferred_server: str | None = None,
    include_sticky: bool = True,
) -> tuple[bytes, str]:
    """Fetch raw VizieR VOTable XML via /viz-bin/votable with mirror failover."""
    getter = requests.get if http_get is None else http_get
    servers = vizier_server_candidates(
        primary_server,
        preferred=preferred_server,
        include_sticky=include_sticky,
    )
    last_error: BaseException | None = None
    for index, host in enumerate(servers):
        try:
            response = getter(f"https://{host}/viz-bin/votable", params=params, timeout=timeout)
            response.raise_for_status()
            content = response.content
            if not content or b"<VOTABLE" not in content[:2048].upper():
                raise ValueError(f"{host} did not return a VOTABLE payload.")
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            VIZIER_MIRRORS.record_failure(host)
            if index == len(servers) - 1:
                raise
            continue
        VIZIER_MIRRORS.record_success(host)
        return content, host
    assert last_error is not None
    raise last_error


def _optional_finite_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def query_esa_gaia_dr3_cone(
    center: SkyCoord,
    radius: u.Quantity,
    *,
    maximum_magnitude: float | None = None,
    row_limit: int | None = None,
    timeout: tuple[float, float] = (8.0, 35.0),
    http_get: Callable[..., requests.Response] | None = None,
) -> list[CatalogStar]:
    """Fallback Gaia DR3 cone search directly against ESA Gaia Archive TAP."""
    getter = requests.get if http_get is None else http_get
    ra_deg = float(center.icrs.ra.deg)
    dec_deg = float(center.icrs.dec.deg)
    radius_deg = max(1.0e-5, float(radius.to_value(u.deg)))

    select_prefix = f"SELECT TOP {max(1, int(row_limit))}" if row_limit is not None else "SELECT"
    where_clauses = [
        f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.10f}, {dec_deg:.10f}, {radius_deg:.10f}))"
    ]
    if maximum_magnitude is not None and math.isfinite(float(maximum_magnitude)):
        where_clauses.append(f"phot_g_mean_mag < {float(maximum_magnitude):.3f}")
    order_clause = " ORDER BY phot_g_mean_mag ASC" if row_limit is not None else ""
    adql = (
        f"{select_prefix} source_id, ra, dec, phot_g_mean_mag, bp_rp, "
        f"parallax, parallax_error, pmra, pmdec "
        f"FROM gaiadr3.gaia_source WHERE {' AND '.join(where_clauses)}{order_clause}"
    )

    params: dict[str, Any] = {
        "REQUEST": "doQuery",
        "LANG": "ADQL",
        "FORMAT": "json",
        "QUERY": adql,
    }
    if row_limit is not None:
        params["MAXREC"] = max(1, int(row_limit))

    response = getter(
        ESA_GAIA_DR3_TAP_URL,
        params=params,
        headers={"User-Agent": _HTTP_USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or "metadata" not in payload or "data" not in payload:
        raise ValueError("Unexpected ESA Gaia Archive TAP response.")
    col_names = [str(col["name"]).lower() for col in payload["metadata"]]
    col_index = {name: idx for idx, name in enumerate(col_names)}
    required = ("source_id", "ra", "dec")
    if not all(name in col_index for name in required):
        raise ValueError("ESA Gaia Archive TAP response missing required coordinate columns.")

    def _cell(row: Sequence[Any], key: str) -> Any:
        idx = col_index.get(key)
        return row[idx] if idx is not None and idx < len(row) else None

    stars: list[CatalogStar] = []
    for row in payload["data"]:
        raw_id = _cell(row, "source_id")
        row_ra = _optional_finite_float(_cell(row, "ra"))
        row_dec = _optional_finite_float(_cell(row, "dec"))
        if raw_id is None or row_ra is None or row_dec is None:
            continue
        source_id = str(raw_id).strip()
        if not source_id:
            continue
        magnitude = _optional_finite_float(_cell(row, "phot_g_mean_mag"))
        stars.append(
            CatalogStar(
                catalog="gaia-dr3",
                source_id=source_id,
                name=source_id,
                ra_deg=row_ra,
                dec_deg=row_dec,
                magnitude=magnitude,
                is_variable=False,
                metadata={
                    "bp_rp": _optional_finite_float(_cell(row, "bp_rp")),
                    "parallax_mas": _optional_finite_float(_cell(row, "parallax")),
                    "parallax_error_mas": _optional_finite_float(_cell(row, "parallax_error")),
                    "pm_ra": _optional_finite_float(_cell(row, "pmra")),
                    "pm_dec": _optional_finite_float(_cell(row, "pmdec")),
                    "preferred_display_name": f"Gaia DR3 {source_id}",
                    "magnitude_band": "G",
                    "magnitude_system": "Gaia",
                    "archive_source": "ESA Gaia Archive",
                },
            )
        )
    return stars


def _mast_mag(value: object) -> float | None:
    numeric = _optional_finite_float(value)
    if numeric is None or numeric <= -900.0:
        return None
    return numeric


def query_mast_panstarrs_cone(
    center: SkyCoord,
    radius: u.Quantity,
    *,
    min_magnitude: float | None = None,
    max_magnitude: float | None = None,
    band: str = "r",
    page_size: int = 5000,
    timeout: tuple[float, float] = (6.0, 25.0),
    http_get: Callable[..., requests.Response] | None = None,
) -> list[dict[str, Any]]:
    """Fallback Pan-STARRS cone search via STScI MAST PS1 DR2 when VizieR II/349/ps1 is absent."""
    getter = requests.get if http_get is None else http_get
    ra_deg = float(center.icrs.ra.deg)
    dec_deg = float(center.icrs.dec.deg)
    radius_deg = max(1.0e-5, min(0.5, float(radius.to_value(u.deg))))
    band_key = str(band or "r").strip().lower()
    if band_key not in {"g", "r", "i", "z"}:
        band_key = "r"
    mag_col = f"{band_key}MeanPSFMag"

    columns = (
        "objID",
        "raMean",
        "decMean",
        "gMeanPSFMag",
        "rMeanPSFMag",
        "iMeanPSFMag",
        "zMeanPSFMag",
        "rMeanKronMag",
        "gMeanPSFMagErr",
        "rMeanPSFMagErr",
        "iMeanPSFMagErr",
        "zMeanPSFMagErr",
    )
    params: dict[str, Any] = {
        "ra": f"{ra_deg:.8f}",
        "dec": f"{dec_deg:.8f}",
        "radius": f"{radius_deg:.6f}",
        "pagesize": max(1, int(page_size)),
        "columns": f"[{','.join(columns)}]",
    }
    if min_magnitude is not None and math.isfinite(float(min_magnitude)):
        params[f"{mag_col}.gte"] = f"{float(min_magnitude):.3f}"
    elif max_magnitude is not None and math.isfinite(float(max_magnitude)):
        # Exclude MAST's -999 missing-value sentinel from upper-bounded queries.
        params[f"{mag_col}.gte"] = "-100.000"
    if max_magnitude is not None and math.isfinite(float(max_magnitude)):
        params[f"{mag_col}.lte"] = f"{float(max_magnitude):.3f}"

    response = getter(
        MAST_PANSTARRS_DR2_URL,
        params=params,
        headers={"User-Agent": _HTTP_USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("Unexpected MAST Pan-STARRS response.")

    rows: list[dict[str, Any]] = []
    for raw in payload["data"]:
        if not isinstance(raw, (list, tuple)) or len(raw) < len(columns):
            continue
        obj_id = str(raw[0] or "").strip()
        row_ra = _optional_finite_float(raw[1])
        row_dec = _optional_finite_float(raw[2])
        if not obj_id or row_ra is None or row_dec is None:
            continue
        rows.append(
            {
                "objID": obj_id,
                "RAJ2000": row_ra,
                "DEJ2000": row_dec,
                "gmag": _mast_mag(raw[3]),
                "rmag": _mast_mag(raw[4]),
                "imag": _mast_mag(raw[5]),
                "zmag": _mast_mag(raw[6]),
                "rKmag": _mast_mag(raw[7]),
                "e_gmag": _mast_mag(raw[8]),
                "e_rmag": _mast_mag(raw[9]),
                "e_imag": _mast_mag(raw[10]),
                "e_zmag": _mast_mag(raw[11]),
            }
        )
    return rows


def query_skymapper_dr4_cone(
    center: SkyCoord,
    radius: u.Quantity,
    *,
    min_magnitude: float | None = None,
    max_magnitude: float | None = None,
    row_limit: int = 10000,
    timeout: tuple[float, float] = (6.0, 25.0),
    http_get: Callable[..., requests.Response] | None = None,
) -> list[dict[str, Any]]:
    """Fallback SkyMapper DR4 cone search via ANU/NCI TAP when VizieR II/379/smssdr4 is absent."""
    getter = requests.get if http_get is None else http_get
    ra_deg = float(center.icrs.ra.deg)
    dec_deg = float(center.icrs.dec.deg)
    radius_deg = max(1.0e-5, float(radius.to_value(u.deg)))

    where = [
        f"1=CONTAINS(POINT('ICRS', raj2000, dej2000), CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius_deg:.6f}))"
    ]
    if min_magnitude is not None and math.isfinite(float(min_magnitude)):
        where.append(f"r_psf >= {float(min_magnitude):.3f}")
    if max_magnitude is not None and math.isfinite(float(max_magnitude)):
        where.append(f"r_psf <= {float(max_magnitude):.3f}")
    adql = (
        f"SELECT TOP {max(1, int(row_limit))} object_id, raj2000, dej2000, g_psf, r_psf, i_psf, class_star "
        f"FROM dr4.master WHERE {' AND '.join(where)}"
    )
    response = getter(
        SKYMAPPER_DR4_TAP_URL,
        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
        headers={"User-Agent": _HTTP_USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    text = response.text.lstrip()
    if text.startswith("<"):
        raise ValueError("SkyMapper DR4 TAP returned an XML error instead of CSV.")

    rows: list[dict[str, Any]] = []
    for raw in csv.DictReader(StringIO(text)):
        obj_id = str(raw.get("object_id") or "").strip()
        row_ra = _optional_finite_float(raw.get("raj2000"))
        row_dec = _optional_finite_float(raw.get("dej2000"))
        if not obj_id or row_ra is None or row_dec is None:
            continue
        rows.append(
            {
                "ObjectId": obj_id,
                "RAICRS": row_ra,
                "DEICRS": row_dec,
                "gPSF": _optional_finite_float(raw.get("g_psf")),
                "rPSF": _optional_finite_float(raw.get("r_psf")),
                "iPSF": _optional_finite_float(raw.get("i_psf")),
                "ClassStar": _optional_finite_float(raw.get("class_star")),
            }
        )
    return rows


def query_noirlab_des_dr1_cone(
    center: SkyCoord,
    radius: u.Quantity,
    *,
    min_magnitude: float | None = None,
    max_magnitude: float | None = None,
    max_star_class: float | None = None,
    row_limit: int = 10000,
    timeout: tuple[float, float] = (6.0, 25.0),
    http_get: Callable[..., requests.Response] | None = None,
) -> list[dict[str, Any]]:
    """Fallback DES DR1 cone search via NOIRLab Astro Data Lab TAP when VizieR II/357/des_dr1 is absent."""
    getter = requests.get if http_get is None else http_get
    ra_deg = float(center.icrs.ra.deg) % 360.0
    dec_deg = float(center.icrs.dec.deg)
    radius_deg = max(1.0e-5, float(radius.to_value(u.deg)))

    dec_min = max(-90.0, dec_deg - radius_deg)
    dec_max = min(90.0, dec_deg + radius_deg)
    where = [f"dec BETWEEN {dec_min:.8f} AND {dec_max:.8f}"]
    cos_dec = math.cos(math.radians(min(abs(dec_min), abs(dec_max)) if dec_min * dec_max > 0 else 0.0))
    if abs(dec_deg) + radius_deg < 89.0 and cos_dec > 0.02:
        ra_half = min(180.0, radius_deg / cos_dec)
        ra_low = ra_deg - ra_half
        ra_high = ra_deg + ra_half
        if ra_low >= 0.0 and ra_high <= 360.0:
            where.append(f"ra BETWEEN {ra_low:.8f} AND {ra_high:.8f}")
        else:
            where.append(f"(ra >= {(ra_low % 360.0):.8f} OR ra <= {(ra_high % 360.0):.8f})")
    if min_magnitude is not None and math.isfinite(float(min_magnitude)):
        where.append(f"mag_auto_r >= {float(min_magnitude):.3f}")
    if max_magnitude is not None and math.isfinite(float(max_magnitude)):
        where.append(f"mag_auto_r <= {float(max_magnitude):.3f}")
    if max_star_class is not None and math.isfinite(float(max_star_class)):
        where.append(f"class_star_r < {float(max_star_class):.3f}")

    adql = (
        f"SELECT TOP {max(1, int(row_limit))} coadd_object_id, ra, dec, mag_auto_g, mag_auto_r, mag_auto_i, class_star_r "
        f"FROM des_dr1.main WHERE {' AND '.join(where)}"
    )
    response = getter(
        NOIRLAB_DES_TAP_URL,
        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
        headers={"User-Agent": _HTTP_USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    text = response.text.lstrip()
    if text.startswith("<"):
        raise ValueError("NOIRLab DES DR1 TAP returned an XML error instead of CSV.")

    rows: list[dict[str, Any]] = []
    for raw in csv.DictReader(StringIO(text)):
        coadd_id = str(raw.get("coadd_object_id") or "").strip()
        row_ra = _optional_finite_float(raw.get("ra"))
        row_dec = _optional_finite_float(raw.get("dec"))
        if not coadd_id or row_ra is None or row_dec is None:
            continue
        sep_deg = float(center.separation(SkyCoord(row_ra * u.deg, row_dec * u.deg, frame="icrs")).deg)
        if sep_deg > radius_deg:
            continue
        rows.append(
            {
                "DES": coadd_id,
                "CoadID": coadd_id,
                "RAJ2000": row_ra,
                "DEJ2000": row_dec,
                "gmag": _optional_finite_float(raw.get("mag_auto_g")),
                "rmag": _optional_finite_float(raw.get("mag_auto_r")),
                "imag": _optional_finite_float(raw.get("mag_auto_i")),
                "S/Gr": _optional_finite_float(raw.get("class_star_r")),
            }
        )
    return rows


def _probe_host_ok(
    url: str,
    *,
    http_get: Callable[..., requests.Response] | None = None,
    timeout: tuple[float, float] = (1.5, 2.5),
) -> bool:
    getter = requests.get if http_get is None else http_get
    try:
        response = getter(
            url,
            timeout=timeout,
            allow_redirects=True,
            headers={"User-Agent": _HTTP_USER_AGENT},
        )
        return 200 <= int(response.status_code) < 400
    except requests.RequestException:
        return False


def resolve_external_service_url(
    url: str,
    *,
    probe: bool = True,
    http_get: Callable[..., requests.Response] | None = None,
) -> str:
    """Rewrite a CDS SIMBAD/VizieR/Portal URL to a working mirror when primary is down."""
    text = str(url or "").strip()
    if not text:
        return text
    parsed = urlsplit(text)
    host = (parsed.hostname or "").casefold()
    if not host:
        return text

    if host == SIMBAD_PRIMARY_SERVER:
        target_host = _resolve_web_host(
            SIMBAD_MIRRORS,
            primary=SIMBAD_PRIMARY_SERVER,
            probe_path="/simbad/",
            probe=probe,
            http_get=http_get,
        )
        if target_host != host:
            return urlunsplit((parsed.scheme, target_host, parsed.path, parsed.query, parsed.fragment))
        return text

    if host == VIZIER_PRIMARY_SERVER:
        target_host = _resolve_web_host(
            VIZIER_MIRRORS,
            primary=VIZIER_PRIMARY_SERVER,
            probe_path="/viz-bin/VizieR",
            probe=probe,
            http_get=http_get,
        )
        if target_host != host:
            return urlunsplit((parsed.scheme, target_host, parsed.path, parsed.query, parsed.fragment))
        return text

    if host == "portal.cds.unistra.fr" and probe:
        if _probe_host_ok("https://portal.cds.unistra.fr/", http_get=http_get):
            return text
        target_values = parse_qs(parsed.query).get("target") or []
        target = target_values[0].strip() if target_values else ""
        simbad_host = _resolve_web_host(
            SIMBAD_MIRRORS,
            primary=SIMBAD_PRIMARY_SERVER,
            probe_path="/simbad/",
            probe=True,
            http_get=http_get,
        )
        if target:
            return (
                f"https://{simbad_host}/simbad/sim-coo?Coord={quote_plus(target)}"
                "&CooFrame=FK5&CooEpoch=2000&CooEqui=2000&Radius=2&Radius.unit=arcsec"
            )
        return f"https://{simbad_host}/simbad/"

    return text


def _resolve_web_host(
    pool: MirrorPool,
    *,
    primary: str,
    probe_path: str,
    probe: bool,
    http_get: Callable[..., requests.Response] | None = None,
) -> str:
    if pool.has_active_preference():
        return pool.preferred(primary)
    if not probe:
        return pool.preferred(primary)
    for candidate in pool.candidates(primary):
        if _probe_host_ok(f"https://{candidate}{probe_path}", http_get=http_get):
            pool.record_success(candidate)
            return candidate
        pool.record_failure(candidate)
    return pool.preferred(primary)
